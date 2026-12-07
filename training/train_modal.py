#!/usr/bin/env python3
"""Train the RDP policy on Modal using a snapshot of the local dataset.

From the repository root (after installing and authenticating the Modal SDK):
    modal run training/train_modal.py
    modal run training/train_modal.py --smoke-test
    modal run training/train_modal.py --run-id RUN_ID --resume

The dataset path is read from data_collection/data_loader.yaml. Checkpoints are
saved to the persistent rdp-training-runs Modal Volume, not the local machine.
"""
from __future__ import annotations

import re
import os
import shlex
import uuid
from datetime import datetime, timezone
from pathlib import Path

import modal
import yaml

VOLUME_NAME = 'rdp-training-runs'
REMOTE_ROOT = '/workspace/rdp'
REMOTE_DATASET = '/workspace/rdp-dataset'
OUTPUT_MOUNT = '/rdp-output'

# Modal imports this module again inside its container, where __file__ points
# to /root/train_modal.py. Resolve laptop paths and define mounts only locally.
LOCAL_DATASET = None
image = None
if modal.is_local():
    ROOT = Path(__file__).resolve().parent.parent
    LOADER_CONFIG = Path(os.environ.get('RDP_MODAL_LOADER_CONFIG', ROOT / 'data_collection' / 'data_loader.yaml')).expanduser().resolve()
    with LOADER_CONFIG.open(encoding='utf-8') as stream:
        _loader = yaml.safe_load(stream)
    _dataset = Path(os.environ.get('RDP_MODAL_DATASET_PATH', _loader['synchronized_root'])).expanduser()
    LOCAL_DATASET = (_dataset if _dataset.is_absolute() else LOADER_CONFIG.parent / _dataset).resolve()
    if not LOCAL_DATASET.is_dir():
        raise ValueError(f'Configured synchronized dataset does not exist: {LOCAL_DATASET}')

    # Pin compatible CUDA-enabled PyTorch wheels for the Modal GPU image.
    image = (
        modal.Image.from_registry('nvidia/cuda:12.8.1-runtime-ubuntu22.04', add_python='3.11')
        .apt_install('git', 'libgl1', 'libglib2.0-0')
        .pip_install('torch==2.7.1', 'torchvision==0.22.1', index_url='https://download.pytorch.org/whl/cu128')
        .pip_install_from_requirements(str(ROOT / 'training' / 'requirements_rdp_training.txt'))
        .pip_install('git+https://github.com/cheind/hue-depth-encoding.git@a155dee71c92cc6c1d09363da5712ef343da3ead')
        .add_local_dir(str(ROOT / 'training'), remote_path=f'{REMOTE_ROOT}/training',
                       ignore=['.git/**', '**/__pycache__/**', 'outputs/**', '.DS_Store'])
        .add_local_dir(str(ROOT / 'data_collection'), remote_path=f'{REMOTE_ROOT}/data_collection',
                       ignore=['**/__pycache__/**', '.DS_Store'])
        .add_local_dir(str(LOCAL_DATASET), remote_path=REMOTE_DATASET,
                       ignore=['normalization.npz', '.DS_Store'])
    )
app = modal.App('rdp-training')
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def validate_overrides(overrides: str) -> list[str]:
    """Keep runner-owned paths and device settings anchored to this job."""
    values = shlex.split(overrides)
    reserved = {'device', 'loader_config', 'tokenizer_checkpoint', 'resume', 'hydra.run.dir'}
    for value in values:
        if '=' not in value or value.split('=', 1)[0].lstrip('+~') in reserved:
            raise ValueError(f'Invalid or reserved Hydra override: {value}')
    return values


@app.function(image=image, gpu='RTX-PRO-6000', volumes={OUTPUT_MOUNT: volume},
              timeout=24 * 60 * 60, cpu=4, memory=16384)
def train_remote(run_id: str, config_name: str, resume: bool, overrides: list[str], loader_yaml: str | None = None):
    import os
    import subprocess
    import sys

    import torch
    import yaml

    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', run_id):
        raise ValueError('run_id must contain only letters, numbers, underscores, or hyphens')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', config_name):
        raise ValueError('config_name must be the name of a training YAML file, without its extension')
    if not (Path(REMOTE_ROOT) / 'training' / f'{config_name}.yaml').is_file():
        raise ValueError(f'Training config not found: {config_name}.yaml')
    if not torch.cuda.is_available():
        raise RuntimeError('Modal did not provide a usable CUDA GPU')
    print(f'GPU: {torch.cuda.get_device_name(0)}; CUDA: {torch.version.cuda}', flush=True)
    torch.zeros(1, device='cuda:0')

    run_path = Path(OUTPUT_MOUNT) / 'runs' / run_id
    if resume and not (run_path / 'checkpoints' / 'tokenizer.ckpt').is_file():
        raise FileNotFoundError(f'Cannot resume: tokenizer checkpoint not found in {run_path}')
    if not resume and run_path.exists():
        raise FileExistsError(f'Run {run_id} already exists; use --resume or a new run ID')
    run_path.mkdir(parents=True, exist_ok=True)
    if loader_yaml is None:
        loader_yaml = (Path(REMOTE_ROOT) / 'data_collection' / 'data_loader.yaml').read_text(encoding='utf-8')
    config = yaml.safe_load(loader_yaml)
    config['synchronized_root'] = REMOTE_DATASET
    # Keep normalization and all generated output on the writable run volume.
    config['normalization_path'] = str(run_path / 'normalization.npz')
    remote_loader = run_path / 'data_loader_modal.yaml'
    remote_loader.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')

    cmd = [sys.executable, '-u', f'{REMOTE_ROOT}/training/train_diffusion_policy_rdp.py',
           '--config-name', config_name, 'device=cuda:0', f'loader_config={remote_loader}',
           'tokenizer_checkpoint=null', f'hydra.run.dir={run_path}', f'resume={str(resume).lower()}', *overrides]
    print(f'Run ID: {run_id}; persistent output: {run_path}', flush=True)
    try:
        subprocess.run(cmd, cwd=REMOTE_ROOT, env={**os.environ, 'PYTHONUNBUFFERED': '1'}, check=True)
    finally:
        volume.commit()
        print(f'Output committed to volume {VOLUME_NAME}: runs/{run_id}', flush=True)


@app.local_entrypoint()
def main(config_name: str = 'train_diffusion_policy_rdp', run_id: str = '', resume: bool = False,
         smoke_test: bool = False, overrides: str = ''):
    if resume and not run_id:
        raise ValueError('Provide --run-id when using --resume')
    if smoke_test and resume:
        raise ValueError('Do not combine --smoke-test with --resume')
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
    options = validate_overrides(overrides)
    if smoke_test:
        options.extend(['tokenizer.epochs=1', 'diffusion.epochs=1', 'diffusion.max_train_steps=1',
                        'dataloader.batch_size=2', 'diffusion.down_dims=[32,64,128]',
                        'diffusion.dp3.feature_dim=16'])
    print(f'Uploading snapshot of {LOCAL_DATASET} to the Modal job.', flush=True)
    print(f'Run ID: {run_id}\nRetrieve results with: modal volume get {VOLUME_NAME} runs/{run_id} ./modal-{run_id}', flush=True)
    train_remote.remote(run_id, config_name, resume, options, LOADER_CONFIG.read_text(encoding='utf-8'))
