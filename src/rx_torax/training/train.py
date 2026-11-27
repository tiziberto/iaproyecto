"""CLI: rx-entrenar --config configs/modelo_a.json [--salida models/otra_carpeta]. Usa train y val; nunca abre test."""

import argparse
import csv
import importlib.metadata
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from rx_torax.evaluation.metrics import best_threshold, binary_metrics, roc_auc, trivial_baselines
from rx_torax.training.model import build_model, check_pretrained, input_normalization, to_input


DEFAULTS = {'architecture': 'densenet121', 'pretrained': True, 'epochs': 15, 'patience': 4, 'batch_size': 32,
            'learning_rate': 1e-4, 'weight_decay': 1e-4, 'augmentation': True, 'repeat_positives': 1, 'seed': 42,
            'device': 'auto', 'accumulation_steps': 1, 'multilabel': False}


def load_config(path, output=None):
    """Lee el JSON de entrenamiento; output reemplaza la carpeta de salida del JSON."""
    with Path(path).open(encoding='utf-8-sig') as stream:
        given = json.load(stream)
    if output is not None:
        given['output'] = str(output)
    required = {'data', 'output'}
    if not required <= given.keys() or given.keys() - required - set(DEFAULTS):
        raise ValueError(f"Configuración: faltan {sorted(required-given.keys())}; "
                         f"claves desconocidas {sorted(given.keys()-required-set(DEFAULTS))}")
    config = DEFAULTS | given
    for name in ['epochs', 'patience', 'batch_size', 'repeat_positives', 'accumulation_steps']:
        if not isinstance(config[name], int) or config[name] < 1:
            raise ValueError(f'{name} debe ser un entero positivo')
    check_pretrained(config['pretrained'])
    if type(config['multilabel']) is not bool:
        raise ValueError('multilabel debe ser true o false')
    if Path(config['output']).exists():
        raise ValueError(f"La salida ya existe: {config['output']}. Usar otra ruta para conservar el experimento")
    return config


def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_split(data, name, limit=None):
    images = np.load(data / f'X_{name}.npy', mmap_mode='r', allow_pickle=False)
    labels = np.load(data / f'y_{name}.npy', allow_pickle=False)
    indices = np.arange(len(labels))
    if limit and limit < len(labels):
        indices = np.linspace(0, len(labels) - 1, limit, dtype=int)
    return images, labels, indices


def train_targets(data, labels_info, labels, multilabel):
    """Etiquetas de train para la pérdida, la lista de hallazgos y la columna del hallazgo elegido.

    Sin multilabel, una columna: el hallazgo. Con multilabel, una columna por hallazgo de NIH, del archivo que
    deja rx-preparar --ampliar; la del hallazgo elegido tiene que ser igual a y_train.npy.
    """
    if not multilabel:
        return labels[:, None], None, 0
    findings = labels_info.get('findings')
    if not findings:
        raise ValueError('multilabel necesita los hallazgos de cada imagen: preparar con rx-preparar --ampliar')
    column = findings.index(labels_info['target'])
    matrix = np.load(data / labels_info['findings_file'], allow_pickle=False)
    if matrix.shape != (len(labels), len(findings)) or not np.array_equal(matrix[:, column], labels):
        raise ValueError(f"{labels_info['findings_file']} no coincide con y_train.npy")
    return matrix, findings, column


def loss_of(logits, target, column):
    """BCE del hallazgo elegido; con varias salidas, más la BCE media de las otras, que pesan en conjunto lo mismo."""
    loss = F.binary_cross_entropy_with_logits(logits[:, column], target[:, column])
    if logits.shape[1] > 1:
        others = [i for i in range(logits.shape[1]) if i != column]
        loss = loss + F.binary_cross_entropy_with_logits(logits[:, others], target[:, others])
    return loss


def repeat_positive_indices(indices, labels, repeat):
    """Cada positivo aparece `repeat` veces por época. Solo se usa con train."""
    return np.concatenate([indices, np.repeat(indices[labels[indices] == 1], repeat - 1)])


def augment(batch, generator):
    """Rotación, escala y desplazamiento leves por imagen, sin espejar: el tórax no es simétrico."""
    count = len(batch)
    uniform = lambda limit: (torch.rand(count, generator=generator) * 2 - 1) * limit
    angle = uniform(7 * math.pi / 180)
    scale = 1 + uniform(0.05)
    theta = torch.zeros(count, 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(angle) / scale
    theta[:, 0, 1] = -torch.sin(angle) / scale
    theta[:, 1, 0] = torch.sin(angle) / scale
    theta[:, 0, 2] = uniform(0.1)
    theta[:, 1, 2] = uniform(0.1)
    images = batch.unsqueeze(1)
    grid = F.affine_grid(theta.to(batch.device), images.size(), align_corners=False)
    return F.grid_sample(images, grid, padding_mode='zeros', align_corners=False).squeeze(1)


def batch_of(images, indices, device):
    return torch.from_numpy(np.array(images[indices], dtype=np.float32)).to(device)


def predict_logits(model, images, indices, mean, std, batch_size, device, column=0):
    """Logits del hallazgo elegido: la columna `column` de la salida de la red."""
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch = batch_of(images, indices[start:start + batch_size], device)
            logits.append(model(to_input(batch, mean, std))[:, column].cpu())
    return torch.cat(logits)


def train_epoch(model, images, targets, indices, mean, std, optimizer, config, device, rng, generator, column=0):
    """Una pasada por train. Con accumulation_steps > 1, cada paso del optimizador junta el gradiente de varios
    lotes chicos: ve batch_size × accumulation_steps imágenes, como un lote grande que no entra en memoria."""
    model.train()
    order = rng.permutation(indices)
    total = 0.0
    step = config['batch_size'] * config['accumulation_steps']
    for start in range(0, len(order), step):
        group = order[start:start + step]
        optimizer.zero_grad()
        for offset in range(0, len(group), config['batch_size']):
            chosen = group[offset:offset + config['batch_size']]
            batch = batch_of(images, chosen, device)
            if config['augmentation']:
                batch = augment(batch, generator)
            target = torch.from_numpy(targets[chosen].astype(np.float32)).to(device)
            loss = loss_of(model(to_input(batch, mean, std)), target, column)
            # Promedio sobre todo el grupo, igual que la pérdida de un lote de len(group) imágenes.
            (loss * (len(chosen) / len(group))).backward()
            total += loss.item() * len(chosen)
        optimizer.step()
    return total / len(order)


def versions():
    return {name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'numpy')}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(config, limit=None):
    data = Path(config['data'])
    output = Path(config['output'])
    stage = output.with_name(output.name + '.parcial')
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    preprocessing = json.loads((data / 'preprocessing.json').read_text(encoding='utf-8'))
    labels_info = json.loads((data / 'labels.json').read_text(encoding='utf-8'))
    target_name = labels_info['target']
    mean, std = input_normalization(config['pretrained'], preprocessing)
    images, labels, unique_indices = load_split(data, 'train', limit)
    targets, findings, column = train_targets(data, labels_info, labels, config['multilabel'])
    indices = repeat_positive_indices(unique_indices, labels, config['repeat_positives'])
    val_images, val_labels, val_indices = load_split(data, 'val', limit)
    device = pick_device(config['device'])
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    generator = torch.Generator().manual_seed(config['seed'])
    model = build_model(config['architecture'], config['pretrained'], len(findings or [target_name])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.3, patience=1)
    val_target = torch.from_numpy(val_labels[val_indices].astype(np.float32))
    print(f'Entrenando {config["architecture"]} en {device}: {len(unique_indices)} imágenes de train '
          f'({len(indices)} por época), {len(val_indices)} de val')

    checkpoint = stage / 'modelo.pt'
    history, best_auc, best_epoch = [], -1.0, 0
    started = time.perf_counter()
    for epoch in range(1, config['epochs'] + 1):
        epoch_started = time.perf_counter()
        rate = optimizer.param_groups[0]['lr']
        train_loss = train_epoch(model, images, targets, indices, mean, std, optimizer, config, device, rng, generator,
                                 column)
        logits = predict_logits(model, val_images, val_indices, mean, std, config['batch_size'] * 2, device, column)
        val_loss = F.binary_cross_entropy_with_logits(logits, val_target).item()
        val_auc = roc_auc(val_labels[val_indices], logits.numpy())
        scheduler.step(val_auc)
        history.append({'epoch': epoch, 'learning_rate': rate, 'train_loss': train_loss, 'val_loss': val_loss,
                        'val_auc': val_auc, 'seconds': time.perf_counter() - epoch_started})
        write_csv(stage / 'historial.csv', history)
        print(f'Época {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_auc={val_auc:.4f} '
              f'({history[-1]["seconds"]:.0f} s)')
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            torch.save({'architecture': config['architecture'], 'state_dict': model.state_dict(), 'train_mean': mean,
                        'train_std': std, 'image_size': preprocessing['image_size'], 'target': target_name,
                        'epoch': epoch, **({'findings': findings, 'target_index': column} if findings else {})},
                       checkpoint)
        elif epoch - best_epoch >= config['patience']:
            print(f'Sin mejora en {config["patience"]} épocas; se detiene el entrenamiento')
            break

    # Las métricas salen del artefacto guardado, no del último estado en memoria.
    artifact = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(artifact['state_dict'])
    logits = predict_logits(model, val_images, val_indices, mean, std, config['batch_size'] * 2, device, column)
    scores = torch.sigmoid(logits).numpy().astype(np.float64)
    labels_val = val_labels[val_indices]
    threshold = best_threshold(labels_val, scores)
    artifact['threshold'] = threshold
    torch.save(artifact, checkpoint)
    write_csv(stage / 'predicciones_val.csv',
              [{'array_index': int(index), 'target': int(label), 'score': float(score)}
               for index, label, score in zip(val_indices, labels_val, scores)])
    report = {'created_at': datetime.now(timezone.utc).isoformat(), 'config': config, 'limit': limit,
              'device': str(device), 'versions': versions(), 'train_images': len(unique_indices),
              'train_samples_per_epoch': len(indices), 'train_positive_fraction': float(labels[indices].mean()),
              'outputs': findings or [target_name], 'val_images': len(val_indices), 'best_epoch': best_epoch,
              'epochs_run': len(history),
              'train_seconds': time.perf_counter() - started,
              'val': {'auc': roc_auc(labels_val, scores), **binary_metrics(labels_val, scores, threshold)},
              'val_threshold_0_5': binary_metrics(labels_val, scores, 0.5),
              'val_baselines': trivial_baselines(labels_val),
              'note': 'El umbral se eligió con val, así que estas métricas son optimistas. Test no se usó.'}
    (stage / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--salida', type=Path, help='Carpeta de salida en lugar de la del JSON (no debe existir)')
    parser.add_argument('--limit', type=int, help='Usa como máximo N imágenes por conjunto, para probar el flujo')
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.salida)
    except (ValueError, OSError) as error:
        parser.exit(2, f'ERROR: {error}\n')
    report = train(config, args.limit)
    print(json.dumps({'best_epoch': report['best_epoch'], 'val': report['val']}, indent=2))


if __name__ == '__main__':
    main()
