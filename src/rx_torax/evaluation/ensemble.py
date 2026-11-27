"""CLI: rx-ensamblar --modelos models/modelo_b_densenet121_v1 models/modelo_d_efficientnet_b0 --salida models/ensamble_b_d.

Ensamble por promedio: el puntaje de cada imagen es la media de las probabilidades de los modelos, con el mismo
peso. Lee las predicciones que ya guardó rx-evaluar, así que no vuelve a predecir, no necesita GPU y sirve para
redes de arquitecturas distintas. Todos los modelos tienen que tener las mismas imágenes, pacientes y etiquetas,
en el mismo orden.

En validación, el umbral es el de máximo F1, como el que guarda rx-entrenar. Deja <salida>/report.json, con los
modelos y la regla, y <salida>/evaluacion_val/ con el formato de rx-evaluar: rx-reponderar, rx-comparar y
rx-recalcular lo leen como a cualquier modelo.

Test, una sola vez: rx-ensamblar --salida models/ensamble_b_d --conjunto test --umbral reponderado. Usa los
modelos de <salida>/report.json y sus predicciones de test, y un umbral fijado con validación: el de
<salida>/report.json (--umbral val) o el de máximo F1 en la validación reponderada, que guardó rx-reponderar en
<salida>/evaluacion_val/reponderada.json (--umbral reponderado). Deja <salida>/evaluacion_test/ y no se repite.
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

COMBINATION = 'media de las probabilidades, con el mismo peso para cada modelo'
THRESHOLD_SOURCES = {'val': 'máximo F1 en validación, guardado en report.json del ensamble',
                     'reponderado': 'máximo F1 en la validación reponderada (rx-reponderar), fijado antes de abrir test'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def member(model_dir, split):
    """Reporte de entrenamiento, reporte de evaluación y predicciones de un modelo en split."""
    model_dir = Path(model_dir)
    folder = model_dir / f'evaluacion_{split}'
    path = folder / f'predicciones_{split}.csv'
    if not path.is_file():
        raise ValueError(f'Falta {path}: primero rx-evaluar --modelo {model_dir} --conjunto {split}')
    rows = read_rows(path)
    if [int(r['array_index']) for r in rows] != list(range(len(rows))):
        raise ValueError(f'{path}: las filas no están en el orden del conjunto')
    return read_json(model_dir / 'report.json'), read_json(folder / 'report.json'), rows


def load_members(model_dirs, split):
    """Predicciones de cada modelo; todos con los mismos datos, hallazgo, imágenes, pacientes y etiquetas."""
    members = [member(path, split) for path in model_dirs]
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
    return Path(datas.pop()), targets.pop(), members


def combine(members):
    first = members[0][2]
    labels = np.array([int(r['target']) for r in first])
    scores = np.mean([[float(r['score']) for r in rows] for _, _, rows in members], axis=0)
    return labels, scores


def write_evaluation(folder, output, split, data, target, names, members, threshold, threshold_source, created):
    """Deja en folder las predicciones, la figura y el report.json con el formato de rx-evaluar."""
    first = members[0][2]
    labels, scores = combine(members)
    patients = np.array([r['patient_id'] for r in first])
    metrics, ranges, valid_rounds = metrics_with_intervals(labels, scores, patients, threshold)
    predicted = scores >= threshold
    folder.mkdir(parents=True)
    write_csv(folder / f'predicciones_{split}.csv',
              [{'array_index': i, 'image': r['image'], 'patient_id': r['patient_id'], 'target': int(label),
                'target_original': r['target_original'], 'score': float(value), 'predicted': int(guess)}
               for i, (r, label, value, guess) in enumerate(zip(first, labels, scores, predicted))])
    save_figures(folder / 'resultados.png', labels, scores, threshold,
                 f'{output.name} · {split} · {len(labels)} imágenes')
    rows = [{'image_path': r['image'], 'target_original': r['target_original']} for r in first]
    evaluation = {'created_at': created, 'model': str(output), 'data': str(data), 'split': split,
                  'models': names, 'combination': COMBINATION, 'target': target,
                  'images': len(labels), 'patients': int(len(set(patients))), 'positives': int(labels.sum()),
                  'threshold': threshold, 'threshold_source': threshold_source,
                  'metrics': metrics, 'intervals_95': ranges,
                  'bootstrap': BOOTSTRAP | {'valid_rounds': valid_rounds},
                  'metrics_threshold_0_5': binary_metrics(labels, scores, 0.5),
                  'baselines': trivial_baselines(labels),
                  'at_prevalence': [at_prevalence(metrics['recall'], metrics['specificity'], p) for p in PREVALENCES],
                  'subgroups': subgroups(labels, scores, threshold, rows, target, read_nih_metadata(data)),
                  'subgroups_note': 'Los grupos por hallazgo comparan esa parte de una clase contra toda la otra.',
                  'members': {name: {'threshold': own['threshold'], 'f1': own['metrics']['f1'],
                                     'auc': roc_auc(labels, np.array([float(r['score']) for r in own_rows]))}
                              for name, (_, own, own_rows) in zip(names, members)}}
    (folder / 'report.json').write_text(json.dumps(evaluation, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return evaluation


def ensemble(model_dirs, output):
    """Arma el ensamble y lo evalúa en validación, con el umbral de máximo F1."""
    model_dirs, output = [Path(path) for path in model_dirs], Path(output)
    if len(model_dirs) < 2:
        raise ValueError('Un ensamble necesita al menos dos modelos')
    if len({path.resolve() for path in model_dirs}) != len(model_dirs):
        raise ValueError('Hay un modelo repetido')
    if output.exists():
        raise ValueError(f'La salida ya existe: {output}')
    data, target, members = load_members(model_dirs, 'val')
    labels, scores = combine(members)
    threshold = best_threshold(labels, scores)
    created = datetime.now(timezone.utc).isoformat()
    names = [str(path) for path in model_dirs]

    stage = output.with_name(output.name + '.parcial')
    if stage.exists():
        shutil.rmtree(stage)
    try:
        evaluation = write_evaluation(stage / 'evaluacion_val', output, 'val', data, target, names, members,
                                      threshold, 'máximo F1 en validación, como rx-entrenar', created)
        report = {'created_at': created, 'versions': versions(),
                  'config': {'data': str(data), 'output': str(output)},
                  'ensemble': {'models': names, 'combination': COMBINATION, 'split': 'val'},
                  'threshold': threshold, 'val': {'auc': evaluation['metrics']['auc'],
                                                  **binary_metrics(labels, scores, threshold)},
                  'note': 'Sin entrenamiento: combina las predicciones de validación guardadas de cada modelo.'}
        (stage / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return evaluation


def ensemble_test(output, threshold_kind):
    """Evalúa en test, una sola vez, el ensamble que ya se armó en validación, con un umbral fijado ahí."""
    output = Path(output)
    if threshold_kind not in THRESHOLD_SOURCES:
        raise ValueError(f'Umbral desconocido: {threshold_kind}')
    folder = output / 'evaluacion_test'
    if folder.exists():
        raise ValueError(f'{folder} ya existe: test ya se evaluó con este ensamble y no se repite')
    if not (output / 'report.json').is_file():
        raise ValueError(f'Falta {output / "report.json"}: primero rx-ensamblar --modelos ... --salida {output}')
    report = read_json(output / 'report.json')
    if 'ensemble' not in report:
        raise ValueError(f'{output} no es un ensamble de rx-ensamblar')
    if threshold_kind == 'val':
        threshold = report['threshold']
    else:
        path = output / 'evaluacion_val' / 'reponderada.json'
        if not path.is_file():
            raise ValueError(f'Falta {path}: primero rx-reponderar --modelos {output}')
        threshold = read_json(path)['reweighted_best_threshold']['threshold']
    names = report['ensemble']['models']
    data, target, members = load_members([Path(name) for name in names], 'test')
    if str(data) != report['config']['data']:
        raise ValueError(f'Los modelos usan {data} y el ensamble se armó con {report["config"]["data"]}')

    stage = output / 'evaluacion_test.parcial'
    if stage.exists():
        shutil.rmtree(stage)
    try:
        evaluation = write_evaluation(stage, output, 'test', data, target, names, members, threshold,
                                      THRESHOLD_SOURCES[threshold_kind], datetime.now(timezone.utc).isoformat())
        stage.rename(folder)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--modelos', type=Path, nargs='+', help='Solo en val: dos o más modelos evaluados en val')
    parser.add_argument('--salida', type=Path, required=True,
                        help='Carpeta del ensamble: nueva en val, la que se armó en val para test')
    parser.add_argument('--conjunto', choices=['val', 'test'], default='val')
    parser.add_argument('--umbral', choices=sorted(THRESHOLD_SOURCES), help='Solo en test: umbral fijado con validación')
    args = parser.parse_args()
    if args.conjunto == 'val' and (not args.modelos or args.umbral):
        parser.error('en val van --modelos y no --umbral: el umbral se elige ahí')
    if args.conjunto == 'test' and (args.modelos or not args.umbral):
        parser.error('en test van --umbral y no --modelos: los modelos son los del ensamble')
    try:
        report = (ensemble(args.modelos, args.salida) if args.conjunto == 'val' else
                  ensemble_test(args.salida, args.umbral))
    except (ValueError, OSError, KeyError) as error:
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps({'threshold': report['threshold'], 'metrics': report['metrics'],
                      'intervals_95': report['intervals_95']}, indent=2))


if __name__ == '__main__':
    main()
