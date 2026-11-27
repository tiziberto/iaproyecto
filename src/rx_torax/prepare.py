"""CLI: rx-preparar --config configs/chexpert.json, o rx-preparar --desde <carpeta> --tamaño 384 --salida <carpeta>,
o rx-preparar --ampliar configs/nih_modelo_b_ap14.json [--salida <carpeta>].

Con --desde no se vuelve a auditar ni a separar: se toman las mismas imágenes, pacientes y etiquetas de una
preparación existente, en el mismo orden, y se vuelven a leer los originales a otra resolución.

Con --ampliar se conservan val y test de una preparación de NIH y se suman a train imágenes de otras vistas, con
los hallazgos de cada imagen (ver rx_torax/data/extend.py).
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rx_torax import __version__
from rx_torax.data.metadata import audit, read_metadata
from rx_torax.data.splits import NAMES, check_composition, follow_up_bin, make_splits
from rx_torax.preprocessing.images import transform


DEFAULTS = {'image_size': 224, 'seed': 42, 'ratios': [0.7, 0.15, 0.15],
            'normalization': 'unit', 'frontal_only': False, 'views': None, 'selection': None, 'split_attempts': 1000,
            'exclude_official_test': False}


def load_config(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        given = json.load(stream)
    required = {'dataset', 'target', 'metadata', 'image_root', 'output'}
    allowed = required | set(DEFAULTS)
    if not required <= given.keys() or given.keys() - allowed:
        raise ValueError(f"Configuración: faltan {sorted(required-given.keys())}; "
                         f"claves desconocidas {sorted(given.keys()-allowed)}")
    config = DEFAULTS | given
    if config['dataset'] not in {'generic', 'nih', 'chexpert'}:
        raise ValueError('dataset debe ser generic, nih o chexpert')
    if not isinstance(config['target'], str) or not config['target'].strip():
        raise ValueError('target debe ser un nombre no vacío')
    for name in ['image_size', 'split_attempts', 'seed']:
        if type(config[name]) is not int or config[name] < (0 if name == 'seed' else 1):
            raise ValueError(f'{name} debe ser un entero válido')
    if not 8 <= config['image_size'] <= 2048:
        raise ValueError('image_size debe estar entre 8 y 2048')
    ratios = np.asarray(config['ratios'], dtype=float)
    if ratios.shape != (3,) or not np.isfinite(ratios).all() or np.any(ratios <= 0) or not np.isclose(ratios.sum(), 1):
        raise ValueError('ratios debe contener tres proporciones positivas que sumen 1')
    if type(config['frontal_only']) is not bool:
        raise ValueError('frontal_only debe ser true o false')
    if type(config['exclude_official_test']) is not bool:
        raise ValueError('exclude_official_test debe ser true o false')
    if config['exclude_official_test'] and config['dataset'] != 'nih':
        raise ValueError('exclude_official_test solo se admite para nih')
    views = config['views']
    if views is not None:
        if config['dataset'] == 'chexpert':
            raise ValueError('views solo se admite para nih y generic')
        if not isinstance(views, list) or not views or not all(isinstance(v, str) and v.strip() for v in views):
            raise ValueError('views debe ser una lista no vacía de vistas, por ejemplo ["PA"]')
        config['views'] = sorted({v.strip().upper() for v in views})
    selection = config['selection']
    if selection is not None:
        keys = {'positive_fraction', 'no_finding_share', 'max_negatives_per_patient'}
        if config['dataset'] != 'nih':
            raise ValueError('selection solo se admite para nih')
        optional = {'train_positive_repeat', 'composition'}
        if not isinstance(selection, dict) or selection.keys() - optional != keys:
            raise ValueError(f'selection debe contener {sorted(keys)} y, opcionalmente, {sorted(optional)}')
        if type(selection.get('train_positive_repeat', 1)) is not int or selection.get('train_positive_repeat', 1) < 1:
            raise ValueError('train_positive_repeat debe ser un entero positivo')
        if not 0 < selection['positive_fraction'] < 1 or not 0 <= selection['no_finding_share'] <= 1:
            raise ValueError('positive_fraction debe estar entre 0 y 1, y no_finding_share entre 0 y 1 inclusive')
        if type(selection['max_negatives_per_patient']) is not int or selection['max_negatives_per_patient'] < 1:
            raise ValueError('max_negatives_per_patient debe ser un entero positivo')
        if 'composition' in selection:
            check_composition(selection['composition'], selection['no_finding_share'])
    if config['normalization'] not in {'unit', 'zscore'}:
        raise ValueError('normalization debe ser unit o zscore')
    for key in ['metadata', 'image_root', 'output']:
        config[key] = str(Path(config[key]).resolve())
    if not Path(config['metadata']).is_file() or not Path(config['image_root']).is_dir():
        raise ValueError('Faltan el CSV o la carpeta de imágenes; revisar metadata e image_root')
    output = Path(config['output'])
    inputs = [Path(config['image_root']), Path(config['metadata']).parent]
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in inputs):
        raise ValueError('output debe estar separado de las carpetas de entrada')
    if output.exists():
        raise ValueError(f'La salida ya existe: {output}. Usar otra ruta para conservar el experimento')
    return config


def write_csv(path, records, fields=None):
    fields = fields or sorted({key for row in records for key in row}) or ['source_row', 'reason']
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def train_statistics(rows, size):
    """Media y desvío de los píxeles de train, después de redimensionar. Nunca usa val ni test."""
    total, squared, count = 0.0, 0.0, 0
    for row in rows:
        image = transform(Path(row['image_path']), size, row['pixel_hash']).astype(np.float64)
        total += float(image.sum())
        squared += float(np.square(image).sum())
        count += image.size
    mean = total / count
    return mean, float(np.sqrt(max(0.0, squared / count - mean * mean)))


def export_images(path, rows, size, normalization, mean, std, label=''):
    array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(rows), size, size))
    try:
        for i, row in enumerate(rows):
            image = transform(Path(row['image_path']), size, row['pixel_hash'])
            if normalization == 'zscore':
                image = (image - mean) / std
            array[i] = image
            if label and (i + 1) % 2000 == 0:
                print(f'{label}: {i + 1} de {len(rows)}', flush=True)
        array.flush()
    finally:
        # Cerrar el mapping también en Windows antes de renombrar/eliminar.
        array._mmap.close()
        del array


def preprocessing_stats(normalization, mean, std, size):
    return {'normalization': normalization, 'train_mean': mean, 'train_std': std,
            'statistics_source': 'train_only_after_resize_and_padding', 'image_size': size,
            'grayscale': True, 'resize': 'bilinear_preserve_aspect_black_padding',
            'unit_scale': 'uint8/255 or uint16/65535', 'shape': 'N,H,W', 'dtype': 'float32'}


def staged(output):
    """Carpeta temporal junto a la salida; se renombra al final, así nunca queda una preparación a medias."""
    output.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=output.name + '.preparing-', dir=output.parent)).resolve()


def discard(stage, output):
    if stage.exists():
        if stage.parent != output.parent.resolve() or not stage.name.startswith(output.name + '.preparing-'):
            raise RuntimeError('Ruta temporal inesperada; no se elimina')
        shutil.rmtree(stage)


def check_space(stage, images, size):
    needed = images * size * size * 4
    if shutil.disk_usage(stage).free < needed * 1.1:
        raise ValueError(f'Espacio insuficiente; arrays necesitan aproximadamente {needed/2**30:.2f} GiB')


def resize_prepared(source, size, output):
    """Las mismas imágenes, pacientes y etiquetas que `source`, en el mismo orden, a otra resolución.

    Cada original se vuelve a leer y se verifica con el hash de píxeles de la auditoría. Los CSV, las etiquetas
    y las exclusiones se copian sin cambios; la media y el desvío se recalculan con train a la nueva resolución.
    """
    source, output = Path(source), Path(output)
    if not 8 <= size <= 2048:
        raise ValueError('El tamaño debe estar entre 8 y 2048')
    if output.exists():
        raise ValueError(f'La salida ya existe: {output}')
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
    splits = {}
    for name in NAMES:
        with (source / f'{name}.csv').open(newline='', encoding='utf-8-sig') as stream:
            splits[name] = list(csv.DictReader(stream))
        if [int(r['array_index']) for r in splits[name]] != list(range(len(splits[name]))):
            raise ValueError(f'{source / name}.csv no está en el orden de los arrays')
    stage = staged(output)
    try:
        check_space(stage, sum(len(rows) for rows in splits.values()), size)
        print(f'Calculando estadísticas solo sobre train a {size}x{size}...', flush=True)
        mean, std = train_statistics(splits['train'], size)
        for name in NAMES:
            export_images(stage / f'X_{name}.npy', splits[name], size, config['normalization'], mean, std, name)
            for file in (f'y_{name}.npy', f'{name}.csv'):
                shutil.copy2(source / file, stage / file)
            print(f'{name}: {len(splits[name])} imágenes exportadas', flush=True)
        for file in ('exclusiones.csv', 'labels.json'):
            shutil.copy2(source / file, stage / file)
        origin = {'folder': str(source), 'image_size': config['image_size']}
        write_json(stage / 'config.json', config | {'image_size': size, 'output': str(output), 'derived_from': origin})
        write_json(stage / 'preprocessing.json', preprocessing_stats(config['normalization'], mean, std, size))
        write_json(stage / 'report.json', report | {'created_at_utc': datetime.now(timezone.utc).isoformat(),
                                                    'project_version': __version__, 'python': sys.version,
                                                    'derived_from': origin, 'image_size': size})
        stage.rename(output)
    finally:
        discard(stage, output)
    print(f'Preparación terminada: {output}', flush=True)
    return output


def prepare(config_path):
    config = load_config(config_path)
    records, exclusions, source_count = read_metadata(config)
    print(f'Metadatos: {source_count} filas. Auditando {len(records)} imágenes...', flush=True)
    records = audit(records, exclusions)
    output = Path(config['output'])
    try:
        splits, method = make_splits(records, config)
    except ValueError:
        # Un diagnóstico separado permite revisar exclusiones aun si no hay un split viable.
        diagnostic = output.with_name(output.name + '.audit.csv')
        diagnostic.parent.mkdir(parents=True, exist_ok=True)
        if not diagnostic.exists():
            write_csv(diagnostic, exclusions)
        print(f'No se exportaron conjuntos. Diagnóstico de auditoría: {diagnostic}', file=sys.stderr)
        raise
    stage = staged(output)
    try:
        size = config['image_size']
        check_space(stage, sum(len(rows) for rows in splits.values()), size)
        print('Calculando estadísticas solo sobre train...', flush=True)
        mean, std = train_statistics(splits['train'], size)
        if config['normalization'] == 'zscore' and std < 1e-8:
            raise ValueError('Train tiene varianza nula; no se puede estandarizar')
        stats = preprocessing_stats(config['normalization'], mean, std, size)
        report = {'created_at_utc': datetime.now(timezone.utc).isoformat(),
                  'project_version': __version__, 'python': sys.version,
                  'dependencies': {p: importlib.metadata.version(p) for p in ['numpy', 'Pillow']},
                  'metadata_sha256': hashlib.sha256(Path(config['metadata']).read_bytes()).hexdigest(),
                  'source_rows': source_count, 'accepted_images': len(records),
                  'excluded_rows': len(exclusions), 'exclusion_reasons': dict(Counter(r['reason'] for r in exclusions)),
                  'split_method': method, 'seed': config['seed'], 'selection': config['selection'], 'splits': {},
                  'checks': {'patients_disjoint': True, 'exact_pixels_disjoint': True,
                             'both_classes_each_split': True},
                  'limitations': ['Exact duplicate detection only; near duplicates require further review.',
                                 'No automatic clinical quality or label correctness verification.',
                                 'No repetition, augmentation, outlier deletion or label imputation.']}
        for name in NAMES:
            rows = splits[name]
            export_images(stage / f'X_{name}.npy', rows, size, config['normalization'], mean, std)
            np.save(stage / f'y_{name}.npy', np.array([r['target'] for r in rows], dtype=np.int64), allow_pickle=False)
            exported = [dict(r, array_index=i) for i, r in enumerate(rows)]
            write_csv(stage / f'{name}.csv', exported)
            report['splits'][name] = {'images': len(rows), 'patients': len({r['patient_id'] for r in rows}),
                                     'class_0': sum(r['target'] == 0 for r in rows),
                                     'class_1': sum(r['target'] == 1 for r in rows),
                                     'image_fraction': len(rows) / sum(len(v) for v in splits.values())}
            if rows and 'follow_up' in rows[0]:
                report['splits'][name]['follow_up_bins'] = {
                    label: dict(sorted(Counter(follow_up_bin(r['follow_up']) for r in rows if r['target'] == target)
                                       .items()))
                    for label, target in (('positives', 1), ('negatives', 0))}
            print(f'{name}: {len(rows)} imágenes exportadas', flush=True)
        assert len(records) + len(exclusions) == source_count
        write_csv(stage / 'exclusiones.csv', exclusions)
        write_json(stage / 'config.json', config)
        write_json(stage / 'preprocessing.json', stats)
        write_json(stage / 'report.json', report)
        write_json(stage / 'labels.json', {'target': config['target'], '0': 'negative_annotation',
                                         '1': 'positive_annotation',
                                         'note': 'Negativo para el hallazgo no significa radiografía normal.'})
        stage.rename(output)
    finally:
        discard(stage, output)
    print(f'Preparación terminada: {output}', flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description='Preparar radiografías para clasificación binaria, sin entrenar.')
    parser.add_argument('--config', help='JSON; rutas relativas al directorio de ejecución')
    parser.add_argument('--desde', type=Path, help='Preparación existente cuyas imágenes y partición se reutilizan')
    parser.add_argument('--tamaño', type=int, help='Lado en píxeles de la nueva preparación (con --desde)')
    parser.add_argument('--salida', type=Path, help='Carpeta nueva (con --desde o --ampliar)')
    parser.add_argument('--ampliar', type=Path,
                        help='JSON que suma a train otras vistas de NIH y los hallazgos de cada imagen')
    args = parser.parse_args()
    if (sum(map(bool, (args.config, args.desde, args.ampliar))) != 1 or (args.desde and not (args.tamaño and args.salida))
            or (args.config and args.salida)):
        parser.error('usar --config, --desde con --tamaño y --salida, o --ampliar')
    try:
        if args.desde:
            resize_prepared(args.desde, args.tamaño, args.salida)
        elif args.ampliar:
            # Se importa acá porque extend usa funciones de este módulo.
            from rx_torax.data.extend import extend
            extend(args.ampliar, args.salida)
        else:
            prepare(args.config)
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as error:
        parser.exit(2, f'ERROR: {error}\n')


if __name__ == '__main__':
    main()
