"""Local tests for the Modal launcher; no Modal account or cloud job required."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if importlib.util.find_spec('modal') is not None:
    spec = importlib.util.spec_from_file_location('rdp_modal_launcher', Path(__file__).resolve().parent.parent / 'training' / 'train_modal.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
else:
    launcher = None


@unittest.skipIf(launcher is None, 'Modal SDK is not installed')
class ModalLauncherTest(unittest.TestCase):
    def test_remote_import_does_not_read_local_project_paths(self):
        import modal
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / 'train_modal.py'
            copy.write_text((Path(__file__).resolve().parent.parent / 'training' / 'train_modal.py').read_text())
            spec = importlib.util.spec_from_file_location('remote_launcher_test', copy)
            module = importlib.util.module_from_spec(spec)
            with patch.object(modal, 'is_local', return_value=False):
                spec.loader.exec_module(module)
            self.assertIsNone(module.LOCAL_DATASET)
            self.assertIsNone(module.image)

    def test_overrides_cannot_replace_runner_settings(self):
        self.assertEqual(launcher.validate_overrides('tokenizer.epochs=2 "diffusion.down_dims=[32,64,128]"'),
                         ['tokenizer.epochs=2', 'diffusion.down_dims=[32,64,128]'])
        for item in ('device=cpu', '+loader_config=elsewhere', 'hydra.run.dir=/tmp', 'resume=true',
                     'tokenizer_checkpoint=elsewhere', 'not-an-override'):
            with self.assertRaises(ValueError):
                launcher.validate_overrides(item)

    def test_remote_runner_builds_isolated_config_and_commits(self):
        import subprocess
        import torch
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo'
            output = Path(tmp) / 'volume'
            (root / 'training').mkdir(parents=True)
            (root / 'data_collection').mkdir()
            (root / 'training' / 'custom.yaml').write_text('device: mps\n')
            (root / 'data_collection' / 'data_loader.yaml').write_text('synchronized_root: local\nnormalization_path: original.npz\n')
            class FakeVolume:
                commits = 0
                def commit(self):
                    self.commits += 1
            volume = FakeVolume()
            raw = launcher.train_remote._raw_f_
            with patch.object(launcher, 'REMOTE_ROOT', str(root)), patch.object(launcher, 'OUTPUT_MOUNT', str(output)), \
                 patch.object(launcher, 'REMOTE_DATASET', '/snapshot'), patch.object(launcher, 'volume', volume), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'get_device_name', return_value='test GPU'), \
                 patch.object(torch, 'zeros'), patch.object(subprocess, 'run') as run:
                raw('run-1', 'custom', False, ['tokenizer.epochs=1'])
                cmd = run.call_args.args[0]
                self.assertIn('device=cuda:0', cmd)
                self.assertIn('tokenizer_checkpoint=null', cmd)
                self.assertIn(f'hydra.run.dir={output}/runs/run-1', cmd)
                cfg = yaml.safe_load((output / 'runs/run-1/data_loader_modal.yaml').read_text())
                self.assertEqual(cfg['synchronized_root'], '/snapshot')
                self.assertEqual(cfg['normalization_path'], f'{output}/runs/run-1/normalization.npz')
                self.assertEqual(volume.commits, 1)
                with self.assertRaises(FileExistsError):
                    raw('run-1', 'custom', False, [])
                with self.assertRaises(FileNotFoundError):
                    raw('run-1', 'custom', True, [])
                run.side_effect = subprocess.CalledProcessError(1, 'trainer')
                with self.assertRaises(subprocess.CalledProcessError):
                    raw('failed-run', 'custom', False, [])
                self.assertEqual(volume.commits, 2)


if __name__ == '__main__':
    unittest.main()
