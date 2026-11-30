"""CLI: rx-predecir imagen.png [otra.png ...] [--json] [--hallazgos | --modelo models/modelo_b_densenet121_v1 ...].

Aplica la misma transformación que la preparación y el umbral guardado en modelo.pt, elegido en validación.
Sin opciones usa el modelo B (derrame pleural); con --hallazgos, los tres modelos finales (derrame pleural,
cardiomegalia y neumotórax), cada uno con su umbral. --modelo se puede repetir para elegir otros.
Los modelos se entrenaron con radiografías PA de NIH: con otras vistas u otras imágenes el puntaje no significa nada.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rx_torax.evaluation.evaluate import load_model, score
from rx_torax.preprocessing.images import transform
from rx_torax.training.train import pick_device, write_csv

DEFAULT_MODEL = Path('models/modelo_b_densenet121_v1')
FINDING_MODELS = (DEFAULT_MODEL, Path('models/modelo_cardiomegalia'), Path('models/modelo_neumotorax'))


def load_image(path, size):
    try:
        return transform(path, size)
    except (OSError, ValueError) as error:
        raise ValueError(f'{path}: {error}') from error


def predict(model_dir, paths, device='auto'):
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError('No hay imágenes para predecir')
    if not (Path(model_dir) / 'modelo.pt').is_file():
        raise ValueError(f'No existe {Path(model_dir) / "modelo.pt"}')
    device = pick_device(device)
    artifact, model = load_model(model_dir, device)
    images = np.stack([load_image(path, artifact['image_size']) for path in paths])
    scores = score(artifact, model, images, np.arange(len(paths)), device)
    threshold = artifact['threshold']
    return [{'image': str(path), 'score': float(value), 'predicted': int(value >= threshold)}
            for path, value in zip(paths, scores)], artifact


def as_json(model_dir, rows, artifact):
    """Resultado listo para otra aplicación: un objeto por imagen y los datos del modelo usado."""
    target = artifact['target']
    return {'modelo': str(model_dir), 'hallazgo': target, 'umbral': round(float(artifact['threshold']), 6),
            'predicciones': [{'imagen': row['image'], 'puntaje': round(row['score'], 6),
                              'positivo': bool(row['predicted']),
                              'clase': target if row['predicted'] else f'sin {target}'} for row in rows]}


def predict_findings(model_dirs, paths, device='auto'):
    """Un modelo por hallazgo sobre las mismas imágenes: [(filas, artefacto), ...] en el orden de model_dirs."""
    results = [predict(model_dir, paths, device) for model_dir in model_dirs]
    targets = [artifact['target'] for _, artifact in results]
    repeated = sorted({t for t in targets if targets.count(t) > 1})
    if repeated:
        raise ValueError(f'Hay dos modelos para el mismo hallazgo: {", ".join(repeated)}')
    return results


def findings_json(model_dirs, results):
    """Como as_json, pero con varios hallazgos: por imagen, el puntaje y la decisión de cada modelo."""
    first_rows = results[0][0]
    return {'hallazgos': [{'modelo': str(model_dir), 'hallazgo': artifact['target'],
                           'umbral': round(float(artifact['threshold']), 6)}
                          for model_dir, (_, artifact) in zip(model_dirs, results)],
            'predicciones': [{'imagen': row['image'],
                              'hallazgos': [{'hallazgo': artifact['target'], 'puntaje': round(rows[i]['score'], 6),
                                             'positivo': bool(rows[i]['predicted'])}
                                            for rows, artifact in results]}
                             for i, row in enumerate(first_rows)]}


def findings_rows(results):
    """Una fila por imagen para --salida, con el puntaje y la decisión de cada hallazgo."""
    return [{'image': row['image'],
             **{f'{artifact["target"]}_{key}': rows[i][key] for rows, artifact in results
                for key in ('score', 'predicted')}}
            for i, row in enumerate(results[0][0])]


def print_findings(models, results, as_json_output):
    if as_json_output:
        print(json.dumps(findings_json(models, results), indent=2, ensure_ascii=False))
        return
    print(f'{len(models)} modelos · umbrales elegidos en validación: '
          + ' · '.join(f'{artifact["target"]} {artifact["threshold"]:.3f}' for _, artifact in results))
    for i, row in enumerate(results[0][0]):
        print(f'{Path(row["image"]).name}  ' + ' · '.join(
            f'{artifact["target"]} {rows[i]["score"]:.3f} {"sí" if rows[i]["predicted"] else "no"}'
            for rows, artifact in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imagenes', type=Path, nargs='+', help='PNG, JPEG o TIFF')
    parser.add_argument('--modelo', type=Path, action='append',
                        help=f'Carpeta con modelo.pt; se puede repetir (por defecto {DEFAULT_MODEL})')
    parser.add_argument('--hallazgos', action='store_true',
                        help='Usa los tres modelos finales: ' + ', '.join(str(m) for m in FINDING_MODELS))
    parser.add_argument('--json', action='store_true', help='Imprime el resultado como JSON')
    parser.add_argument('--salida', type=Path, help='CSV opcional con un puntaje por imagen')
    parser.add_argument('--dispositivo', default='auto', help='auto, cpu, mps o cuda')
    args = parser.parse_args()
    if args.hallazgos and args.modelo:
        parser.error('--hallazgos ya elige los modelos; no se combina con --modelo')
    models = list(FINDING_MODELS) if args.hallazgos else args.modelo or [DEFAULT_MODEL]
    try:
        if len(models) > 1:
            results = predict_findings(models, args.imagenes, args.dispositivo)
        else:
            rows, artifact = predict(models[0], args.imagenes, args.dispositivo)
    except ValueError as error:
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(1) from None
    if len(models) > 1:
        print_findings(models, results, args.json)
        if args.salida:
            write_csv(args.salida, findings_rows(results))
        return
    model = models[0]
    if args.json:
        print(json.dumps(as_json(model, rows, artifact), indent=2, ensure_ascii=False))
    else:
        target = artifact['target']
        print(f'{model.name} · umbral {artifact["threshold"]:.3f} (elegido en validación)')
        for row in rows:
            print(f'{Path(row["image"]).name}  {row["score"]:.3f}  {target if row["predicted"] else "sin " + target}')
    if args.salida:
        write_csv(args.salida, rows)


if __name__ == '__main__':
    main()
