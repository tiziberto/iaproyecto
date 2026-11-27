"""CLI: rx-convertir-pesos --nombre chexpert --origen <archivo .pt de torchxrayvision>.

Pesos de DenseNet121 preentrenados en radiografías, del proyecto torchxrayvision (github.com/mlmed/torchxrayvision,
release v1). Solo se aceptan los entrenados sin imágenes de NIH: CheXpert y MIMIC-CXR. Los de NIH, RSNA (que usa
imágenes de NIH) y el combinado que incluye NIH quedan afuera, porque NIH es el conjunto de este proyecto.

El archivo original es un modelo completo guardado con pickle. Se lee con un lector que solo admite las clases de
PyTorch y de torchxrayvision que contiene, se verifica su SHA-256 y se guarda una sola vez como pesos planos en
data/pesos/, que el entrenamiento carga con weights_only. torchxrayvision no hace falta instalarlo.

Estos pesos esperan un solo canal con valores de −1024 a 1024. La red del proyecto recibe tres canales iguales, así
que el primer filtro se reparte entre los tres (cada uno vale un tercio) y la entrada se escala igual que en
torchxrayvision: de [0, 1] a [−1024, 1024].
"""

import argparse
import hashlib
import pickle
import sys
import types
import warnings
from pathlib import Path

import torch
from torch import nn
from torchvision.models import densenet121

URL = 'https://github.com/mlmed/torchxrayvision/releases/download/v1/'
SOURCES = {
    'chexpert': {'file': 'chex-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt',
                 'sha256': '1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4',
                 'data': 'CheXpert (Stanford)'},
    'mimic': {'file': 'mimic_ch-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt',
              'sha256': '23b13a04459684ffa41247d068207a7657b4e1b4dec2b02431f5026bd75b1189',
              'data': 'MIMIC-CXR (etiquetas de CheXpert)'},
}
FOLDER = Path('data/pesos')
# (x - 0,5) / (1 / 2048) lleva [0, 1] a [−1024, 1024], la escala de torchxrayvision.
INPUT_MEAN, INPUT_STD = 0.5, 1 / 2048

ALLOWED = {('collections', 'OrderedDict'), ('torch._utils', '_rebuild_parameter'),
           ('torch._utils', '_rebuild_tensor_v2'), ('torch.nn.modules.activation', 'ReLU'),
           ('torch.nn.modules.batchnorm', 'BatchNorm2d'), ('torch.nn.modules.container', 'Sequential'),
           ('torch.nn.modules.conv', 'Conv2d'), ('torch.nn.modules.linear', 'Linear'),
           ('torch.nn.modules.pooling', 'AvgPool2d'), ('torch.nn.modules.pooling', 'MaxPool2d'),
           # Versiones nuevas de PyTorch guardan un set en cada capa; los archivos de torchxrayvision no lo tienen.
           ('builtins', 'set'), ('__builtin__', 'set')}
# Las clases de torchxrayvision se reemplazan por módulos vacíos: solo hacen falta sus pesos.
STUBS = {name: type(name, (nn.Module,), {'__module__': 'torchxrayvision.models'})
         for name in ('DenseNet', '_DenseBlock', '_DenseLayer', '_Transition')}


class RestrictedUnpickler(pickle.Unpickler):
    """Rechaza cualquier clase o función fuera de las que tiene un archivo de pesos de torchxrayvision."""

    def find_class(self, module, name):
        if module == 'torchxrayvision.models' and name in STUBS:
            return STUBS[name]
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'{module}.{name} no está permitido en un archivo de pesos')


RESTRICTED_PICKLE = types.SimpleNamespace(__name__='pickle_restringido', Unpickler=RestrictedUnpickler,
                                          load=lambda stream, **options: RestrictedUnpickler(stream, **options).load())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_features(path):
    """Pesos de la parte convolucional de un DenseNet121 de torchxrayvision, con el primer filtro en tres canales."""
    with warnings.catch_warnings():
        # El archivo es de una versión vieja de PyTorch: avisa que el código de las capas cambió desde entonces.
        warnings.simplefilter('ignore', torch.serialization.SourceChangeWarning)
        model = torch.load(path, map_location='cpu', weights_only=False, pickle_module=RESTRICTED_PICKLE)
    for module in model.modules():
        if not hasattr(module, '_non_persistent_buffers_set'):
            module._non_persistent_buffers_set = set()
    state = {key: value.detach().clone() for key, value in model.state_dict().items() if key.startswith('features.')}
    conv0 = state['features.conv0.weight']
    if conv0.shape[1] != 1:
        raise ValueError(f'Se esperaba un primer filtro de un canal y tiene {conv0.shape[1]}')
    state['features.conv0.weight'] = conv0.repeat(1, 3, 1, 1) / 3
    reference = {key: value for key, value in densenet121(weights=None).state_dict().items()
                 if key.startswith('features.')}
    if state.keys() != reference.keys():
        raise ValueError(f'Las capas no coinciden con DenseNet121: faltan {sorted(reference.keys() - state.keys())[:3]}, '
                         f'sobran {sorted(state.keys() - reference.keys())[:3]}')
    wrong = [key for key in state if state[key].shape != reference[key].shape]
    if wrong:
        raise ValueError(f'Tamaños distintos de DenseNet121 en {wrong[:3]}')
    return {key[len('features.'):]: value for key, value in state.items()}


def converted_path(name, folder=FOLDER):
    return Path(folder) / f'{name}_densenet121.pt'


def convert(name, source, folder=FOLDER):
    """Verifica el archivo original y guarda sus pesos planos en data/pesos/<nombre>_densenet121.pt."""
    spec = SOURCES[name]
    digest = sha256(source)
    if digest != spec['sha256']:
        raise ValueError(f'{source} no es el archivo esperado para {name}: SHA-256 {digest}, se esperaba {spec["sha256"]}')
    output = converted_path(name, folder)
    if output.exists():
        raise ValueError(f'{output} ya existe')
    features = read_features(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'name': name, 'data': spec['data'], 'source': URL + spec['file'], 'source_sha256': digest,
                'features': features, 'input_mean': INPUT_MEAN, 'input_std': INPUT_STD}, output)
    return output


def load_features(name, folder=FOLDER):
    """Pesos ya convertidos; verifica que vengan del archivo original esperado."""
    path = converted_path(name, folder)
    if not path.is_file():
        raise ValueError(f'Falta {path}: bajar {URL + SOURCES[name]["file"]} y correr '
                         f'rx-convertir-pesos --nombre {name} --origen <archivo bajado>')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['source_sha256'] != SOURCES[name]['sha256']:
        raise ValueError(f'{path} no viene del archivo esperado para {name}')
    return saved['features']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--nombre', choices=sorted(SOURCES), required=True)
    parser.add_argument('--origen', type=Path, required=True, help='Archivo .pt bajado de torchxrayvision')
    parser.add_argument('--carpeta', type=Path, default=FOLDER)
    args = parser.parse_args()
    try:
        output = convert(args.nombre, args.origen, args.carpeta)
    except (ValueError, OSError, pickle.UnpicklingError) as error:
        print(f'error: {error}', file=sys.stderr)
        raise SystemExit(1) from None
    print(f'{output}: pesos de {SOURCES[args.nombre]["data"]}, listos para "pretrained": "{args.nombre}"')


if __name__ == '__main__':
    main()
