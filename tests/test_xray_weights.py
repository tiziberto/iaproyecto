"""Pruebas de rx-convertir-pesos: lectura restringida de los pesos de torchxrayvision y su escala de entrada."""

import os
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from torch import nn
from torchvision.models import densenet, densenet121

from rx_torax.training.model import build_model, check_pretrained, input_normalization, to_input
from rx_torax.training.xray_weights import INPUT_MEAN, INPUT_STD, convert, load_features, read_features

BASES = {'DenseNet': densenet.DenseNet, '_DenseBlock': densenet._DenseBlock,
         '_DenseLayer': densenet._DenseLayer, '_Transition': densenet._Transition}


def save_like_torchxrayvision(path):
    """DenseNet121 de un canal guardado con las clases de torchxrayvision y el formato viejo, como los originales."""
    module = types.ModuleType('torchxrayvision.models')
    fakes = {name: type(name, (base,), {'__module__': 'torchxrayvision.models'}) for name, base in BASES.items()}
    for name, fake in fakes.items():
        setattr(module, name, fake)
    torch.manual_seed(0)
    model = densenet121(weights=None)
    model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.classifier = nn.Linear(1024, 18)
    for part in model.modules():
        for name, base in BASES.items():
            if type(part) is base:
                part.__class__ = fakes[name]
    sys.modules['torchxrayvision'] = types.ModuleType('torchxrayvision')
    sys.modules['torchxrayvision.models'] = module
    try:
        torch.save(model, path, _use_new_zipfile_serialization=False)
    finally:
        del sys.modules['torchxrayvision.models'], sys.modules['torchxrayvision']
    return model


class XrayWeightsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / 'original.pt'

    def tearDown(self):
        self.folder.cleanup()

    def test_three_equal_channels_give_the_same_features_as_the_original(self):
        original = save_like_torchxrayvision(self.path)
        converted = densenet121(weights=None)
        converted.features.load_state_dict(read_features(self.path))
        original.eval(), converted.eval()
        images = torch.rand(2, 64, 64)
        with torch.no_grad():
            expected = original.features(((images - INPUT_MEAN) / INPUT_STD).unsqueeze(1))
            got = converted.features(to_input(images, INPUT_MEAN, INPUT_STD))
        self.assertLess(((expected - got).abs().max() / expected.abs().max()).item(), 1e-5)

    def test_anything_outside_a_weights_file_is_rejected_without_running_it(self):
        torch.save(os.getcwd, self.path, _use_new_zipfile_serialization=False)
        with self.assertRaisesRegex(pickle.UnpicklingError, 'no está permitido'):
            read_features(self.path)

    def test_a_file_with_another_hash_is_not_converted(self):
        save_like_torchxrayvision(self.path)
        with self.assertRaisesRegex(ValueError, 'no es el archivo esperado'):
            convert('chexpert', self.path, Path(self.folder.name) / 'pesos')

    def test_missing_converted_weights_say_how_to_get_them(self):
        with self.assertRaisesRegex(ValueError, 'rx-convertir-pesos --nombre mimic'):
            load_features('mimic', Path(self.folder.name))

    def test_xray_weights_use_the_torchxrayvision_scale(self):
        preprocessing = {'train_mean': 0.51, 'train_std': 0.26}
        self.assertEqual(input_normalization(True, preprocessing), (0.51, 0.26))
        mean, std = input_normalization('chexpert', preprocessing)
        scaled = to_input(torch.tensor([[[0.0, 1.0]]]), mean, std)
        self.assertEqual(scaled.shape, (1, 3, 1, 2))
        self.assertEqual(scaled[0, :, 0].tolist(), [[-1024.0, 1024.0]] * 3)

    def test_only_weights_trained_without_nih_are_accepted(self):
        for value in (True, False, 'chexpert', 'mimic'):
            check_pretrained(value)
        for value in ('nih', 'all', 1, None):
            with self.subTest(pretrained=value), self.assertRaises(ValueError):
                check_pretrained(value)

    def test_the_project_network_loads_converted_weights(self):
        save_like_torchxrayvision(self.path)
        features = read_features(self.path)
        model = build_model('densenet121', False)
        model.features.load_state_dict(features)
        self.assertEqual(model.classifier.out_features, 1)
        self.assertEqual(model.features.conv0.weight.shape, (64, 3, 7, 7))


if __name__ == '__main__':
    unittest.main()
