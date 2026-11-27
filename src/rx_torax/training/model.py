"""Red y conversión de los arrays preparados a su entrada."""

from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121

from rx_torax.training.xray_weights import INPUT_MEAN, INPUT_STD, SOURCES, load_features


def build_model(architecture, pretrained, outputs=1):
    """Devuelve la red con `outputs` salidas: una (el logit del hallazgo) o una por hallazgo de NIH.

    pretrained: True para ImageNet, False sin preentrenar, o el nombre de unos pesos de radiografías
    ('chexpert' o 'mimic', ver xray_weights.py).
    """
    if architecture != 'densenet121':
        raise ValueError(f'Arquitectura no soportada: {architecture}')
    if isinstance(pretrained, str):
        model = densenet121(weights=None)
        model.features.load_state_dict(load_features(pretrained))
    else:
        model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier = nn.Linear(model.classifier.in_features, outputs)
    return model


def check_pretrained(pretrained):
    if not isinstance(pretrained, bool) and pretrained not in SOURCES:
        raise ValueError(f'pretrained debe ser true, false o uno de {sorted(SOURCES)}; no {pretrained!r}')


def input_normalization(pretrained, preprocessing):
    """Media y desvío de la entrada: los de train con ImageNet; la escala de torchxrayvision con sus pesos."""
    if isinstance(pretrained, str):
        return INPUT_MEAN, INPUT_STD
    return preprocessing['train_mean'], preprocessing['train_std']


def to_input(batch, mean, std):
    """Convierte N,H,W en [0, 1] a N,3,H,W con la media y el desvío de train."""
    return ((batch - mean) / std).unsqueeze(1).repeat(1, 3, 1, 1)
