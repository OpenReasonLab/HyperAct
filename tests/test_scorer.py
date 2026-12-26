import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

if find_spec("torch") and find_spec("safetensors"):
    import torch

    from hyperselect.scorer import Compressor, Scorer, auroc, fit_cnn, logits
else:
    raise unittest.SkipTest("Install requirements.txt to run the neural scorer tests.")


class ScorerTests(unittest.TestCase):
    def test_auroc_handles_ties(self):
        self.assertEqual(auroc([1, 0], [0.4, 0.4]), 0.5)
        self.assertEqual(auroc([0, 1, 0], [0.2, 0.5, 0.5]), 0.75)
        with self.assertRaises(ValueError):
            auroc([1, 1], [0.1, 0.9])

    def test_train_save_and_reload(self):
        generator = torch.Generator().manual_seed(11)
        features = [torch.randn(i + 2, 2, 8, generator=generator) for i in range(8)]
        labels = np.tile([0, 1], 4)
        questions = np.repeat(np.arange(4), 2)
        net, metric = fit_cnn(
            features, labels, questions, np.arange(8), 17, "cpu", epochs=1, log=lambda text: None
        )
        self.assertTrue(0 <= metric <= 1)
        expected = logits(net, features, "cpu", batch=1)
        self.assertTrue(np.isfinite(expected).all())
        compressor = Compressor(torch.zeros(2, 8), torch.eye(8).repeat(2, 1, 1))
        backbone = SimpleNamespace(L=2, H=8, device="cpu")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scorer.safetensors"
            Scorer.save(path, compressor, [net])
            loaded = Scorer.load(path, backbone, reader=None)
            actual = logits(loaded.nets[0], features, "cpu")
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            with self.assertRaisesRegex(ValueError, "Retrain"):
                Scorer.load(path, SimpleNamespace(L=3, H=8), reader=None)
