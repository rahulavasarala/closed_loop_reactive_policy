# Latent inpainting in simulation

Install `training/requirements_rdp_training.txt` and train a new checkpoint:

```sh
python training/train_diffusion_policy_rdp.py
python training/inference_server.py --checkpoint /absolute/path/to/checkpoints/latest.ckpt --device cuda:0
python training/inference_runner.py --checkpoint /absolute/path/to/checkpoints/latest.ckpt
```

Run the server and runner in separate terminals with the same checkpoint. Old
tokenizer and policy checkpoints are incompatible with the aligned tokenizer and
inpainting protocol and configurable decoder inputs; retrain both stages. The training configuration sets
`tokenizer.latent_horizon`, `tokenizer.decoder_input_keys`, and `diffusion.max_inpaint_latents`. The action
horizon in `data_collection/data_loader.yaml` must divide evenly by the latent
horizon. Each latent represents one contiguous, equally sized action segment.

The runner's control window opens paused; press Start to publish commands and
Stop to stop publishing. Use `--no-gui` to start immediately without the window.
Both modes also accept Redis control messages as described in
`post_training/README.md`.

To run multiple evaluation trials and record pressure:

```sh
python training/inference_runner.py --checkpoint runs/run_pos/best_val.ckpt --num-trials 10 --record-pressure
python high_level_controller/markovian_expert.py --num-trials 10 --record-pressure
```

Inference resets and moves to a randomized home before each trial, then ends
on both blocks reaching their destination regions or after 15 seconds of
simulation time. Stop saves an interrupted trial and pauses; Start retries it.
The expert retains its own trial-completion behavior and can use
`--record-pressure` alongside `--record`. Both write separate per-trial CSV and
metadata files under `runs/pressure_trials/` (override with `--pressure-output`).
CSV samples contain timestamped fingertip forces, their maximum, the simulator's
commanded pressure and, for inference only, the predicted pressure with its
freshness. Missing predictions are blank, and expert recordings never reuse an
inference prediction. The inference destination check uses table-plane position
and may report success before a block is released and settled.

When the loader has a validation split, diffusion training also writes
`checkpoints/best_val.ckpt` whenever the EMA policy reaches a new lowest
validation loss. Use that checkpoint for inference by passing its path to both
commands above. `checkpoints/latest.ckpt` remains the periodic resume checkpoint.
No best-validation checkpoint is written when there is no validation split.

In `inference_settings.yaml`, `fast_decoder_hz` and `action_hz` must match the
training action rate. `num_actions_to_execute` must be a whole number of latent
segments, and `inpaint_latents` must fit both the trained prefix limit and the
remaining overlap. The prefix cannot exceed the number of segments advanced per
request. `planner_hz` must equal `action_hz / num_actions_to_execute`. Defaults
are 48 actions at 30 Hz, eight latent segments at 5 Hz, one inpainted segment,
24 actions per request, a 1.25 Hz planner, 30 Hz decoder, and 500 Hz publisher.

At startup the runner encodes the current pose, gripper and (if configured) pressure target as a constant
prefix and holds the current command during the prefix interval. Subsequent
requests condition on the previous plan's overlapping latents. The old plan
continues until the new plan's committed prefix finishes; the decoder carries
its GRU state across the handoff. Requests arriving after that boundary are
discarded. If the old plan expires, the runner holds the last command and
restarts with a current-state prefix. Inputs becoming stale or simulation time
resetting also clear the active plan. The request timeout and camera/state
freshness limits are configurable. Measure inference latency: with default
settings, the inpainted interval is approximately 200 ms.

The decoder uses the configured low-dimensional input keys when predicting the next action
waypoint. Training aligns those inputs with the preceding action tick, and inference
uses the latest sample at or before the decoding tick. Input normalization and key
order are stored in the checkpoint. The publisher interpolates position and gripper linearly and uses
normalized, sign-corrected quaternion interpolation. These are best-effort
Python scheduling rates and should be measured on the target machine. Prefix
conditioning does not guarantee position, velocity, or acceleration continuity.
The runner publishes pose and gripper-opening targets to Redis; stop other
high-level publishers first. If desired pressure is an action, its predicted value
is published as a reference to `sim::franka::predicted_desired_pressure`; it does
not set the simulator's desired pressure or gripper torque.
This is a simulation evaluation path, not a real-robot safety controller.
