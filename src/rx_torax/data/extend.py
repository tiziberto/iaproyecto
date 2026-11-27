"""Amplía train de una preparación de NIH con otras vistas y guarda los hallazgos de cada imagen de train.

rx-preparar --ampliar configs/nih_modelo_b_ap14.json [--salida <carpeta>]

Val y test se copian sin cambios: la variante se evalúa sobre las mismas imágenes, pacientes y etiquetas que la
base. Train conserva todas las imágenes de la base, en el mismo orden, y suma imágenes de las vistas nuevas que:
- están en train_val oficial y cuyo paciente no está en val ni en test de la base;
- tienen etiquetas válidas y no repiten los píxeles de ninguna imagen de la base.
Entran todas las positivas nuevas. Las negativas nuevas siguen la regla de selección de la base: la misma fracción
de positivas con la misma repetición, la misma parte sin hallazgos y un tope de negativas por paciente que cuenta
las que ese paciente ya tiene en train. El tope es el de la base, salvo que max_negatives_per_patient pida otro.

Además de y_train.npy (el hallazgo de la base), deja y_train_hallazgos.npy: una columna por cada hallazgo de NIH,
en el orden de labels.json, con 1 si figura en Finding Labels. La media y el desvío se recalculan con el nuevo train.
"""

import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rx_torax import __version__
from rx_torax.data.splits import NAMES, NEGATIVE_KINDS, negative_kind
from rx_torax.prepare import check_space, discard, staged, write_csv, write_json
from rx_torax.preprocessing.images import read_image, transform

REQUIRED = {'base', 'metadata', 'image_root', 'output', 'extra_views'}
OPTIONAL = {'seed': 42, 'max_negatives_per_patient': None}
NO_FINDING = 'No Finding'
FINDINGS_FILE = 'y_train_hallazgos.npy'


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def labels_of(text):
    return {label.strip() for label in text.split('|')}


def load_extension(path, output=None):
    """Lee el JSON de la ampliación y la configuración de la base; output reemplaza la salida del JSON."""
    given = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if output is not None:
        given['output'] = str(output)
    unknown, missing = given.keys() - REQUIRED - set(OPTIONAL), REQUIRED - given.keys()
    if unknown or missing:
        raise ValueError(f'Ampliación: faltan {sorted(missing)}; claves desconocidas {sorted(unknown)}')
    config = OPTIONAL | given
    views = config['extra_views']
    if not isinstance(views, list) or not views or not all(isinstance(v, str) and v.strip() for v in views):
        raise ValueError('extra_views debe ser una lista no vacía de vistas, por ejemplo ["AP"]')
    config['extra_views'] = sorted({v.strip().upper() for v in views})
    if type(config['seed']) is not int or config['seed'] < 0:
        raise ValueError('seed debe ser un entero no negativo')
    cap = config['max_negatives_per_patient']
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError('max_negatives_per_patient debe ser un entero positivo')
    for key in ('base', 'metadata', 'image_root', 'output'):
        config[key] = str(Path(config[key]).resolve())
    base_config = json.loads((Path(config['base']) / 'config.json').read_text(encoding='utf-8'))
    selection = base_config.get('selection')
    if base_config.get('dataset') != 'nih' or not selection or 'composition' in selection:
        raise ValueError('La base tiene que ser una preparación de NIH con selection y sin composition')
    if base_config.get('normalization') != 'unit':
        raise ValueError('La ampliación copia los arrays de la base: solo admite normalization unit')
    if not base_config.get('views') or set(config['extra_views']) & set(base_config['views']):
        raise ValueError('La base tiene que limitar las vistas y extra_views tiene que nombrar otras')
    if Path(config['output']).exists():
        raise ValueError(f'La salida ya existe: {config["output"]}. Usar otra ruta para conservar el experimento')
    return config, base_config


def candidates(config, base_config, base_rows, raw):
    """Imágenes de las vistas nuevas que pueden entrar en train, sin leer píxeles, y las que quedan afuera."""
    folder = Path(config['metadata']).parent
    official = {name: set((folder / f'{name}_list.txt').read_text(encoding='utf-8-sig').split())
                for name in ('train_val', 'test')}
    if not all(official.values()):
        raise ValueError('Faltan las listas oficiales de NIH (train_val_list.txt y test_list.txt)')
    blocked = {r['patient_id'] for name in ('val', 'test') for r in base_rows[name]}
    index = defaultdict(list)
    for path in Path(config['image_root']).rglob('*'):
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff'} and path.is_file():
            index[path.name].append(path.resolve())
    rows, exclusions = [], []
    for number, row in enumerate(raw, start=2):
        view = row.get('View Position', '').strip().upper()
        if view not in config['extra_views']:
            continue
        name = row['Image Index'].strip()
        labels = labels_of(row['Finding Labels'])
        item = {'source_row': number, 'image_path': name, 'patient_id': row['Patient ID'].strip(),
                'target_original': row['Finding Labels'], 'target': int(base_config['target'] in labels),
                'follow_up': int(row['Follow-up #']), 'view': view, 'split': 'train'}
        matches = index.get(name, [])
        if name not in official['train_val']:
            reason = 'official_test' if name in official['test'] else 'missing_official_split'
        elif item['patient_id'] in blocked:
            reason = 'patient_in_base_val_or_test'
        elif '' in labels or (NO_FINDING in labels and len(labels) > 1):
            reason = 'invalid_label'
        elif len(matches) != 1:
            reason = 'missing_file' if not matches else 'ambiguous_filename'
        else:
            reason = None
            item['image_path'] = str(matches[0])
        if reason:
            exclusions.append(dict(item, reason=reason))
        else:
            rows.append(item)
    return sorted(rows, key=lambda r: (r['patient_id'], r['image_path'])), exclusions


def select_extra(rows, base_train, selection, seed, cap):
    """Todas las positivas nuevas y las negativas que pide la regla de la base, con cap negativas por paciente."""
    positives = [r for r in rows if r['target'] == 1]
    fraction, share = selection['positive_fraction'], selection['no_finding_share']
    wanted = round(len(positives) * selection.get('train_positive_repeat', 1) * (1 - fraction) / fraction)
    no_finding = round(wanted * share)
    counts = dict(zip(NEGATIVE_KINDS, (no_finding, wanted - no_finding)))
    # El tope por paciente cuenta también las negativas que ya tiene en train.
    per_patient = Counter(r['patient_id'] for r in base_train if int(r['target']) == 0)
    # Otro generador que los de la base, que usan [seed, 0], [seed, 1] y [seed, 2].
    rng = np.random.default_rng([seed, len(NAMES)])
    negatives = []
    for kind in NEGATIVE_KINDS:
        pool = [r for r in rows if r['target'] == 0 and negative_kind(r) == kind]
        chosen = []
        for index in rng.permutation(len(pool)):
            if len(chosen) == counts[kind]:
                break
            row = pool[int(index)]
            if per_patient[row['patient_id']] < cap:
                per_patient[row['patient_id']] += 1
                chosen.append(row)
        if len(chosen) < counts[kind]:
            raise ValueError(f"No alcanzan las negativas nuevas de '{kind}' ({len(chosen)} de {counts[kind]}) "
                             f'con {cap} por paciente; subir max_negatives_per_patient')
        negatives.extend(chosen)
    return sorted(positives + negatives, key=lambda r: (r['patient_id'], r['image_path']))


def plan(config, base_config):
    """Filas de la base, cantidad de candidatas, imágenes nuevas elegidas, exclusiones y lista de hallazgos,
    sin leer píxeles."""
    base = Path(config['base'])
    base_rows = {name: read_csv(base / f'{name}.csv') for name in NAMES}
    for name, rows in base_rows.items():
        if [int(r['array_index']) for r in rows] != list(range(len(rows))):
            raise ValueError(f'{base / name}.csv no está en el orden de los arrays')
    raw = read_csv(config['metadata'])
    findings = sorted({label for r in raw for label in labels_of(r['Finding Labels'])} - {NO_FINDING, ''})
    if base_config['target'] not in findings:
        raise ValueError(f'{base_config["target"]} no figura entre los hallazgos de NIH')
    rows, exclusions = candidates(config, base_config, base_rows, raw)
    selection = base_config['selection']
    cap = config['max_negatives_per_patient'] or selection['max_negatives_per_patient']
    selected = select_extra(rows, base_rows['train'], selection, config['seed'], cap)
    return base_rows, len(rows), selected, exclusions, findings


def audit_extra(rows, base_hashes):
    """Lee cada imagen nueva; deja afuera las ilegibles y las que repiten píxeles de la base o entre sí."""
    kept, exclusions, seen = [], [], set()
    for row in rows:
        try:
            _, info = read_image(Path(row['image_path']))
        except (OSError, ValueError, Warning) as error:
            exclusions.append(dict(row, reason='unreadable_image', detail=str(error)))
            continue
        reason = ('duplicate_of_base_image' if info['pixel_hash'] in base_hashes else
                  'duplicate_image' if info['pixel_hash'] in seen else None)
        if reason:
            exclusions.append(dict(row, **info, reason=reason))
        else:
            seen.add(info['pixel_hash'])
            kept.append(dict(row, **info))
    return kept, exclusions


def moments(array, chunk=512):
    """Media y desvío de todos los píxeles, como train_statistics pero sobre el array ya exportado."""
    total, squared, count = 0.0, 0.0, 0
    for start in range(0, len(array), chunk):
        block = np.asarray(array[start:start + chunk], dtype=np.float64)
        total += float(block.sum())
        squared += float(np.square(block).sum())
        count += block.size
    mean = total / count
    return mean, float(np.sqrt(max(0.0, squared / count - mean * mean)))


def extend(config_path, output=None):
    config, base_config = load_extension(config_path, output)
    base, output = Path(config['base']), Path(config['output'])
    base_rows, eligible, selected, exclusions, findings = plan(config, base_config)
    print(f'Elegidas {len(selected)} imágenes nuevas ({sum(r["target"] for r in selected)} positivas). '
          'Leyéndolas...', flush=True)
    added, rejected = audit_extra(selected, {r['pixel_hash'] for rows in base_rows.values() for r in rows})
    view = base_config['views'][0] if len(base_config['views']) == 1 else ''
    train_rows = [dict(r, view=view) for r in base_rows['train']] + added
    size = base_config['image_size']
    stage = staged(output)
    try:
        check_space(stage, len(train_rows) + len(base_rows['val']) + len(base_rows['test']), size)
        base_x = np.load(base / 'X_train.npy', mmap_mode='r', allow_pickle=False)
        array = np.lib.format.open_memmap(stage / 'X_train.npy', mode='w+', dtype=np.float32,
                                          shape=(len(train_rows), size, size))
        try:
            for start in range(0, len(base_x), 1024):
                stop = min(start + 1024, len(base_x))
                array[start:stop] = base_x[start:stop]
            for i, row in enumerate(added, start=len(base_x)):
                array[i] = transform(Path(row['image_path']), size, row['pixel_hash'])
                if (i - len(base_x) + 1) % 2000 == 0:
                    print(f'train: {i - len(base_x) + 1} de {len(added)} imágenes nuevas', flush=True)
            array.flush()
            mean, std = moments(array)
        finally:
            array._mmap.close()
            del array
        labels = np.array([int(r['target']) for r in train_rows], dtype=np.int64)
        if not np.array_equal(labels[:len(base_x)], np.load(base / 'y_train.npy', allow_pickle=False)):
            raise ValueError('Las etiquetas de train de la base no coinciden con su y_train.npy')
        np.save(stage / 'y_train.npy', labels, allow_pickle=False)
        matrix = np.array([[int(f in labels_of(r['target_original'])) for f in findings] for r in train_rows],
                          dtype=np.uint8)
        np.save(stage / FINDINGS_FILE, matrix, allow_pickle=False)
        write_csv(stage / 'train.csv', [dict(r, array_index=i) for i, r in enumerate(train_rows)])
        for name in ('val', 'test'):
            for file in (f'X_{name}.npy', f'y_{name}.npy', f'{name}.csv'):
                shutil.copy2(base / file, stage / file)
        shutil.copy2(base / 'exclusiones.csv', stage / 'exclusiones.csv')
        write_csv(stage / 'exclusiones_ampliacion.csv', exclusions + rejected)
        write_json(stage / 'config.json', base_config | {'output': str(output), 'extension': config})
        preprocessing = json.loads((base / 'preprocessing.json').read_text(encoding='utf-8'))
        write_json(stage / 'preprocessing.json', preprocessing | {'train_mean': mean, 'train_std': std})
        base_labels = json.loads((base / 'labels.json').read_text(encoding='utf-8'))
        write_json(stage / 'labels.json', base_labels | {
            'findings': findings, 'findings_file': FINDINGS_FILE,
            'findings_note': 'Solo train: una columna por hallazgo de NIH, 1 si figura en Finding Labels.'})
        report = json.loads((base / 'report.json').read_text(encoding='utf-8'))
        new = lambda rows, target: [r for r in rows if r['target'] == target]
        report['splits']['train'] = {
            'images': len(train_rows), 'patients': len({r['patient_id'] for r in train_rows}),
            'class_0': int((labels == 0).sum()), 'class_1': int((labels == 1).sum()),
            'views': dict(Counter(r['view'] for r in train_rows))}
        write_json(stage / 'report.json', report | {
            'created_at_utc': datetime.now(timezone.utc).isoformat(), 'project_version': __version__,
            'python': sys.version, 'base': str(base),
            'extension': {'views': config['extra_views'], 'eligible': eligible,
                          'selected_positives': len(new(selected, 1)), 'selected_negatives': len(new(selected, 0)),
                          'selected_negatives_by_kind': dict(Counter(negative_kind(r) for r in new(selected, 0))),
                          'added_positives': len(new(added, 1)), 'added_negatives': len(new(added, 0)),
                          'added_patients': len({r['patient_id'] for r in added}),
                          'new_patients': len({r['patient_id'] for r in added}
                                              - {r['patient_id'] for r in base_rows['train']}),
                          'excluded': dict(Counter(r['reason'] for r in exclusions + rejected)),
                          'findings_positives': dict(zip(findings, map(int, matrix.sum(axis=0))))}})
        stage.rename(output)
    finally:
        discard(stage, output)
    print(f'Ampliación terminada: {output}', flush=True)
    return output
