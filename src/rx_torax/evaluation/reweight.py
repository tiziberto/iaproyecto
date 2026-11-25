"""CLI: rx-reponderar --modelos models/modelo_b_densenet121_v1 [models/otro].

Validación con la mezcla de estudios previos del test oficial. En la validación de B, el 20% de las positivas tiene
10 o más estudios previos; en test, el 53%. Cada imagen de validación recibe un peso según su clase y su grupo de
estudios previos (0, 1-9, 10 o más), para que la validación tenga la mezcla del test, y con esos pesos se calculan
F1, recall, especificidad, precisión, AUC y el umbral de máximo F1.

Del test usa solo la composición (clase y estudios previos de cada imagen), nunca las predicciones. Sirve para
elegir el umbral y la variante en las mejoras del final sin abrir el test.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from rx_torax.data.splits import follow_up_bin
from rx_torax.evaluation.evaluate import BOOTSTRAP, bootstrap, intervals, read_nih_metadata, read_rows

STRATA = ('0', '1-9', '10+')


def mix_weights(labels, strata, target_labels, target_strata):
    """Peso por imagen para que, dentro de cada clase, los grupos tengan la proporción del conjunto objetivo."""
    labels, strata = np.asarray(labels), np.asarray(strata)
    target_labels, target_strata = np.asarray(target_labels), np.asarray(target_strata)
    weights = np.zeros(len(labels))
    for label in (0, 1):
        for stratum in STRATA:
            here = (labels == label) & (strata == stratum)
            target = np.mean(target_strata[target_labels == label] == stratum)
            if here.any():
                weights[here] = target / np.mean(strata[labels == label] == stratum)
            elif target > 0:
                raise ValueError(f'Validación no tiene imágenes de clase {label} con {stratum} estudios previos')
    return weights


def weighted_metrics(labels, scores, threshold, weights):
    labels, scores, weights = np.asarray(labels), np.asarray(scores), np.asarray(weights, dtype=float)
    predicted = scores >= threshold
    tp, fn = weights[(labels == 1) & predicted].sum(), weights[(labels == 1) & ~predicted].sum()
    fp, tn = weights[(labels == 0) & predicted].sum(), weights[(labels == 0) & ~predicted].sum()
    return {'f1': float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0,
            'recall': float(tp / (tp + fn)), 'specificity': float(tn / (tn + fp)),
            'precision': float(tp / (tp + fp)) if tp + fp else 0.0}


def weighted_auc(labels, scores, weights):
    """Probabilidad ponderada de que una positiva puntúe más que una negativa; los empates valen la mitad."""
    labels, scores, weights = np.asarray(labels), np.asarray(scores), np.asarray(weights, dtype=float)
    positives, negatives = scores[labels == 1], scores[labels == 0]
    order = np.argsort(negatives, kind='stable')
    sorted_negatives, cumulative = negatives[order], np.cumsum(weights[labels == 0][order])
    below = np.searchsorted(sorted_negatives, positives, side='left')
    through = np.searchsorted(sorted_negatives, positives, side='right')
    lower = np.where(below > 0, cumulative[below - 1], 0.0)
    upper = np.where(through > 0, cumulative[through - 1], 0.0)
    won = weights[labels == 1] * (lower + 0.5 * (upper - lower))
    return float(won.sum() / (weights[labels == 1].sum() * cumulative[-1]))


def best_weighted_threshold(labels, scores, weights):
    """Puntaje que maximiza el F1 ponderado. Igual que best_threshold cuando todos los pesos valen 1."""
    labels, scores, weights = np.asarray(labels).astype(int), np.asarray(scores), np.asarray(weights, dtype=float)
    order = np.argsort(-scores, kind='stable')
    ordered = scores[order]
    tp = np.cumsum(weights[order] * labels[order])
    fp = np.cumsum(weights[order] * (1 - labels[order]))
    f1 = 2 * tp / (2 * tp + fp + (weights * labels).sum() - tp)
    valid = np.append(ordered[1:] != ordered[:-1], True)
    return float(ordered[np.argmax(np.where(valid, f1, -1.0))])


def weighted_summary(labels, scores, threshold, weights):
    return {'auc': weighted_auc(labels, scores, weights), **weighted_metrics(labels, scores, threshold, weights)}


def with_intervals(labels, scores, patients, threshold, weights):
    samples = bootstrap(labels, patients, lambda c: weighted_summary(labels[c], scores[c], threshold, weights[c]),
                        BOOTSTRAP['rounds'], BOOTSTRAP['seed'])
    return {'threshold': threshold, 'metrics': weighted_summary(labels, scores, threshold, weights),
            'intervals_95': intervals(samples)}


def load_validation(model_dir):
    """Predicciones de validación de un modelo, con el grupo de estudios previos de cada imagen."""
    model_dir = Path(model_dir)
    folder = model_dir / 'evaluacion_val'
    if not (folder / 'predicciones_val.csv').is_file():
        raise ValueError(f'Falta {folder}: primero rx-evaluar --modelo {model_dir} --conjunto val')
    rows = read_rows(folder / 'predicciones_val.csv')
    data = Path(json.loads((model_dir / 'report.json').read_text(encoding='utf-8'))['config']['data'])
    metadata = read_nih_metadata(data)
    if metadata is None:
        raise ValueError(f'{data} no tiene los metadatos de NIH: hacen falta los estudios previos de cada imagen')
    stratum = lambda image: follow_up_bin(int(metadata[image]['Follow-up #']))
    test = read_rows(data / 'test.csv')
    return {'images': [r['image'] for r in rows],
            'labels': np.array([int(r['target']) for r in rows]),
            'scores': np.array([float(r['score']) for r in rows]),
            'patients': np.array([r['patient_id'] for r in rows]),
            'strata': np.array([stratum(r['image']) for r in rows]),
            'test_labels': np.array([int(r['target']) for r in test]),
            'test_strata': np.array([stratum(Path(r['image_path'].replace('\\', '/')).name) for r in test]),
            'threshold': json.loads((folder / 'report.json').read_text(encoding='utf-8'))['threshold']}


def reweight(model_dir):
    """Validación sin reponderar y reponderada, en el umbral del modelo y en el de máximo F1 reponderado."""
    v = load_validation(model_dir)
    weights = mix_weights(v['labels'], v['strata'], v['test_labels'], v['test_strata'])
    ones = np.ones(len(weights))
    best = best_weighted_threshold(v['labels'], v['scores'], weights)
    mix = lambda labels, strata: {str(label): {s: float(np.mean(strata[labels == label] == s)) for s in STRATA}
                                  for label in (0, 1)}
    return {'model': str(model_dir), 'images': len(weights),
            'effective_images': float(weights.sum() ** 2 / np.square(weights).sum()),
            'mix_val': mix(v['labels'], v['strata']), 'mix_test': mix(v['test_labels'], v['test_strata']),
            'weights': {f'{label}_{s}': float(weights[(v['labels'] == label) & (v['strata'] == s)][0])
                        for label in (0, 1) for s in STRATA if ((v['labels'] == label) & (v['strata'] == s)).any()},
            'plain': with_intervals(v['labels'], v['scores'], v['patients'], v['threshold'], ones),
            'reweighted_model_threshold': with_intervals(v['labels'], v['scores'], v['patients'], v['threshold'],
                                                         weights),
            'reweighted_best_threshold': with_intervals(v['labels'], v['scores'], v['patients'], best, weights),
            'bootstrap': BOOTSTRAP,
            'note': 'Del test se usa solo la composición por clase y estudios previos, nunca sus predicciones.'}, v, weights


def paired(first, second, weights):
    """Diferencia del segundo menos el primero en la validación reponderada, cada uno en su umbral reponderado."""
    labels, patients = first['labels'], first['patients']
    t1 = best_weighted_threshold(labels, first['scores'], weights)
    t2 = best_weighted_threshold(labels, second['scores'], weights)

    def difference(chosen):
        a = weighted_summary(labels[chosen], first['scores'][chosen], t1, weights[chosen])
        b = weighted_summary(labels[chosen], second['scores'][chosen], t2, weights[chosen])
        return {f'{key}_diferencia': b[key] - a[key] for key in a}

    samples = bootstrap(labels, patients, difference, BOOTSTRAP['rounds'], BOOTSTRAP['seed'])
    return {'differences': difference(np.arange(len(labels))), 'intervals_95': intervals(samples)}


def describe(name, part):
    m, ci = part['metrics'], part['intervals_95']
    return (f'{name:<34} umbral {part["threshold"]:.3f} · F1 {m["f1"]:.3f} ({ci["f1"][0]:.3f} a {ci["f1"][1]:.3f}) · '
            f'AUC {m["auc"]:.3f} · recall {m["recall"]:.1%} · especificidad {m["specificity"]:.1%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modelos', type=Path, nargs='+', required=True, help='Uno o dos modelos evaluados en val')
    args = parser.parse_args()
    if len(args.modelos) > 2:
        parser.error('Se reponderan uno o dos modelos')
    try:
        results = [reweight(path) for path in args.modelos]
    except (ValueError, OSError, KeyError) as error:
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(1) from None
    for report, _, _ in results:
        print(f'\n{Path(report["model"]).name} · {report["images"]} imágenes de validación '
              f'(equivalen a {report["effective_images"]:.0f} con los pesos)')
        print(describe('  sin reponderar', report['plain']))
        print(describe('  reponderada, umbral del modelo', report['reweighted_model_threshold']))
        print(describe('  reponderada, su mejor umbral', report['reweighted_best_threshold']))
        output = Path(report['model']) / 'evaluacion_val' / 'reponderada.json'
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    if len(results) == 2:
        (_, first, weights), (_, second, _) = results
        if first['images'] != second['images'] or not np.array_equal(first['labels'], second['labels']):
            print('error: los dos modelos no tienen la misma validación', file=sys.stderr)
            raise SystemExit(1)
        result = paired(first, second, weights)
        low, high = result['intervals_95']['f1_diferencia']
        names = [Path(p).name for p in args.modelos]
        print(f'\n{names[1]} − {names[0]}, validación reponderada: F1 {result["differences"]["f1_diferencia"]:+.3f} '
              f'({low:+.3f} a {high:+.3f}) · AUC {result["differences"]["auc_diferencia"]:+.3f}')


if __name__ == '__main__':
    main()
