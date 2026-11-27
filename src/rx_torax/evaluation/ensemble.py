"""CLI: rx-ensamblar --modelos models/modelo_b_densenet121_v1 models/modelo_d_efficientnet_b0 --salida models/ensamble_b_d.

Ensamble por promedio: el puntaje de cada imagen es la media de las probabilidades de los modelos, con el mismo
peso. Lee las predicciones de validación que ya guardó rx-evaluar, así que no vuelve a predecir, no necesita GPU y
sirve para redes de arquitecturas distintas. Todos los modelos tienen que tener las mismas imágenes, pacientes y
etiquetas, en el mismo orden.

El umbral es el de máximo F1 en esa validación, como el que guarda rx-entrenar. Deja <salida>/report.json, con los
modelos y la regla, y <salida>/evaluacion_val/ con el formato de rx-evaluar: rx-reponderar, rx-comparar y
rx-recalcular lo leen como a cualquier modelo.
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rx_torax.evaluation.evaluate import (BOOTSTRAP, PREVALENCES, metrics_with_intervals, read_nih_metadata,
                                          read_rows, save_figures, subgroups)
from rx_torax.evaluation.metrics import at_prevalence, best_threshold, binary_metrics, roc_auc, trivial_baselines
from rx_torax.training.train import versions, write_csv

SPLIT = 'val'
COMBINATION = 'media de las probabilidades, con el mismo peso para cada modelo'


def member(model_dir):
    """Reporte de entrenamiento, reporte de validación y predicciones de validación de un modelo."""
    model_dir = Path(model_dir)
    folder = model_dir / f'evaluacion_{SPLIT}'
    path = folder / f'predicciones_{SPLIT}.csv'
    if not path.is_file():
        raise ValueError(f'Falta {path}: primero rx-evaluar --modelo {model_dir} --conjunto {SPLIT}')
    rows = read_rows(path)
    if [int(r['array_index']) for r in rows] != list(range(len(rows))):
        raise ValueError(f'{path}: las filas no están en el orden del conjunto')
    read = lambda file: json.loads(file.read_text(encoding='utf-8'))
    return read(model_dir / 'report.json'), read(folder / 'report.json'), rows


def ensemble(model_dirs, output):
    model_dirs, output = [Path(path) for path in model_dirs], Path(output)
    if len(model_dirs) < 2:
        raise ValueError('Un ensamble necesita al menos dos modelos')
    if len({path.resolve() for path in model_dirs}) != len(model_dirs):
        raise ValueError('Hay un modelo repetido')
    if output.exists():
        raise ValueError(f'La salida ya existe: {output}')
    members = [member(path) for path in model_dirs]
    datas = {training['config']['data'] for training, _, _ in members}
    if len(datas) != 1:
        raise ValueError(f'Los modelos se entrenaron con datos distintos: {sorted(datas)}')
    targets = {evaluation['target'] for _, evaluation, _ in members}
    if len(targets) != 1:
        raise ValueError(f'Los modelos predicen hallazgos distintos: {sorted(targets)}')
    key = lambda rows: [(r['image'], r['patient_id'], r['target']) for r in rows]
    first = members[0][2]
    for path, (_, _, rows) in zip(model_dirs[1:], members[1:]):
        if key(rows) != key(first):
            raise ValueError(f'{path} no tiene las mismas imágenes, pacientes y etiquetas que {model_dirs[0]}')

    data, target = Path(datas.pop()), targets.pop()
    labels = np.array([int(r['target']) for r in first])
    patients = np.array([r['patient_id'] for r in first])
    scores = np.mean([[float(r['score']) for r in rows] for _, _, rows in members], axis=0)
    threshold = best_threshold(labels, scores)
    metrics, ranges, valid_rounds = metrics_with_intervals(labels, scores, patients, threshold)
    predicted = scores >= threshold
    rows = [{'image_path': r['image'], 'target_original': r['target_original']} for r in first]
    created = datetime.now(timezone.utc).isoformat()
    names = [str(path) for path in model_dirs]

    stage = output.with_name(output.name + '.parcial')
    if stage.exists():
        shutil.rmtree(stage)
    (stage / f'evaluacion_{SPLIT}').mkdir(parents=True)
    try:
        write_csv(stage / f'evaluacion_{SPLIT}' / f'predicciones_{SPLIT}.csv',
                  [{'array_index': i, 'image': r['image'], 'patient_id': r['patient_id'], 'target': int(label),
                    'target_original': r['target_original'], 'score': float(value), 'predicted': int(guess)}
                   for i, (r, label, value, guess) in enumerate(zip(first, labels, scores, predicted))])
        save_figures(stage / f'evaluacion_{SPLIT}' / 'resultados.png', labels, scores, threshold,
                     f'{output.name} · {SPLIT} · {len(labels)} imágenes')
        evaluation = {'created_at': created, 'model': str(output), 'data': str(data), 'split': SPLIT,
                      'models': names, 'combination': COMBINATION, 'target': target,
                      'images': len(labels), 'patients': int(len(set(patients))), 'positives': int(labels.sum()),
                      'threshold': threshold, 'threshold_source': 'máximo F1 en validación, como rx-entrenar',
                      'metrics': metrics, 'intervals_95': ranges,
                      'bootstrap': BOOTSTRAP | {'valid_rounds': valid_rounds},
                      'metrics_threshold_0_5': binary_metrics(labels, scores, 0.5),
                      'baselines': trivial_baselines(labels),
                      'at_prevalence': [at_prevalence(metrics['recall'], metrics['specificity'], p)
                                        for p in PREVALENCES],
                      'subgroups': subgroups(labels, scores, threshold, rows, target, read_nih_metadata(data)),
                      'subgroups_note': 'Los grupos por hallazgo comparan esa parte de una clase contra toda la otra.',
                      'members': {name: {'threshold': own['threshold'], 'f1': own['metrics']['f1'],
                                         'auc': roc_auc(labels, np.array([float(r['score']) for r in own_rows]))}
                                  for name, (_, own, own_rows) in zip(names, members)}}
        report = {'created_at': created, 'versions': versions(),
                  'config': {'data': str(data), 'output': str(output)},
                  'ensemble': {'models': names, 'combination': COMBINATION, 'split': SPLIT},
                  'threshold': threshold, 'val': {'auc': metrics['auc'], **binary_metrics(labels, scores, threshold)},
                  'note': 'Sin entrenamiento: combina las predicciones de validación guardadas de cada modelo.'}
        (stage / f'evaluacion_{SPLIT}' / 'report.json').write_text(
            json.dumps(evaluation, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        (stage / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--modelos', type=Path, nargs='+', required=True, help='Dos o más modelos evaluados en val')
    parser.add_argument('--salida', type=Path, required=True, help='Carpeta nueva del ensamble')
    args = parser.parse_args()
    try:
        report = ensemble(args.modelos, args.salida)
    except (ValueError, OSError, KeyError) as error:
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps({'threshold': report['threshold'], 'metrics': report['metrics'],
                      'intervals_95': report['intervals_95']}, indent=2))


if __name__ == '__main__':
    main()
