# Training on Modal

The launcher requests one RTX PRO 6000 and uses CUDA rather than the device in
the training YAML. Install the Modal SDK in the local environment and authenticate
once:

```sh
conda activate cl-rdp
python -m pip install modal
python -m modal setup
```

From the repository root:

```sh
# One optimizer step per stage, for verifying the remote environment.
python -m modal run training/train_modal.py --smoke-test

# Full run using training/train_diffusion_policy_rdp.yaml.
python -m modal run training/train_modal.py

# Or use another YAML in training/ and pass Hydra overrides.
python -m modal run training/train_modal.py --config-name train_diffusion_policy_rdp_mac --overrides 'tokenizer.epochs=10 diffusion.epochs=20'
```

Each run gets a unique ID printed before launch. Outputs, including checkpoints,
are saved under `runs/<run-id>` in the persistent Modal Volume
`rdp-training-runs`. Modal commits the volume in the background, and the launcher
also commits it when the process exits. To download the run locally:

```sh
python -m modal volume get rdp-training-runs runs/<run-id> ./modal-<run-id>
```

With a validation split, `checkpoints/best_val.ckpt` contains the diffusion
checkpoint with the lowest observed validation loss; `checkpoints/latest.ckpt`
is the periodic resume checkpoint. Without a validation split, no best-validation
checkpoint is written.

To resume an interrupted run with the same dataset, settings, and checkpoint:

```sh
python -m modal run training/train_modal.py --run-id <run-id> --resume
```

A run is limited to 24 hours per invocation; resume it if needed. A resumed run
requires its tokenizer checkpoint. Do not reuse a run ID for a new run.

The launcher reads `synchronized_root` from `data_collection/data_loader.yaml`
and uploads a snapshot of that directory to the Modal container when the job
starts. Your laptop's dataset is not a live remote filesystem: changes made
locally after the job starts are not reflected in the running job. Each launch
needs access to the same local dataset, including when resuming. For larger
repeated datasets, upload once to a Modal Volume and adapt the mount instead.
The dataset itself is not copied to the checkpoint volume by this launcher.
Normalization is fitted remotely and written into the run directory.
To use a different local snapshot without editing the loader YAML, set
`RDP_MODAL_DATASET_PATH=/absolute/path/to/synchronized/episodes` for the launch.

The smoke test still scans the dataset to compute latent normalization statistics;
it may take time for a large dataset. Modal GPU, CPU, and memory usage may incur
charges. The launcher does not start a job until you run one of the commands above.

Synchronization writes GOP-2 RGB/depth chunks; raw recordings retain their
original encoding. Resynchronize raw episodes before training if their metadata
does not declare format version 2 and GOP 2. Point clouds are generated on the
fly, with fresh augmentation for each observation.

The `dataloader.rgb_cache_mb` and `dataloader.depth_cache_mb` settings bound
decoded-frame caches per worker; zero disables the respective cache. Two 128 MiB
caches and two workers use up to 512 MiB for cached frames, plus per-batch buffers
and other dataset memory. Persistent diffusion workers retain caches across epochs.
Epoch logs include data-wait and training time, frame cache hits/misses and hit
rates, and worker decode and point-cloud time. Worker times can overlap and need
not add up to wall time.

