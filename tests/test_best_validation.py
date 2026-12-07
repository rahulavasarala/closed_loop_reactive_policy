"""Best-validation checkpoint selection and resume behavior."""
import tempfile
import unittest
from pathlib import Path

import torch

from training.train_diffusion_policy_rdp import save_best_validation


class BestValidationTest(unittest.TestCase):
    def test_only_improvements_replace_checkpoint_across_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoints' / 'best_val.ckpt'
            best = save_best_validation(path, 0.4, float('inf'), {'epoch': 1, 'ema_policy': {'weight': torch.tensor([1.])}})
            self.assertEqual(best, 0.4)
            best = save_best_validation(path, 0.5, best, {'epoch': 2})
            best = save_best_validation(path, float('nan'), best, {'epoch': 3})
            saved = torch.load(path, weights_only=False)
            self.assertEqual(saved['epoch'], 1)
            self.assertEqual(saved['validation_loss'], 0.4)
            best = saved['validation_loss']  # restore the best loss on resume
            best = save_best_validation(path, 0.3, best, {'epoch': 4})
            self.assertEqual(best, 0.3)
            self.assertEqual(torch.load(path, weights_only=False)['epoch'], 4)
