# PPO fine-tuning in the Panda simulator

Install the existing training dependencies and `pip install -r post_training/requirements_ppo.txt`
in the `cl-rdp` environment. Start Redis, the Panda simulation and controller,
and the inference server using the **same initial checkpoint**. Stop any other
inference runner or expert publisher before training: they write the same Redis
command keys.

```sh
python training/inference_server.py --checkpoint runs/run_pos/best_val.ckpt --device cpu
python post_training/ppo_training.py --checkpoint runs/run_pos/best_val.ckpt
```

The GUI starts paused. Start requests a simulator reset, then moves and settles
at a randomized home using the expert's home procedure before collecting an
episode. The 15-second episode clock starts after homing. Stop stops command
publication and discards the interrupted episode.
The GUI shows the latest Redis fingertip forces, current decoder pressure
prediction, contact eligibility, last recorded reward with its paired force and
pre-action target, cumulative episode reward, the last applied contact-loss
penalty, its simulation timestamp and per-episode count, the fraction of recorded
transitions with nonzero reward, and PPO update status. The
threshold-to-zero event counter is reset for each episode and reports observed
force changes; it does not classify drops or reset the simulator. Decoder data
older than one second is shown as stale. Redis force values are the latest
published values and can themselves be stale if the simulator stops publishing.
The last applied penalty stays visible across episode resets for the current run.
For an unattended run, add `--no-gui`. The training entrypoint forces its
decoder to CPU. `--attempts`, `--iterations`, `--settings`, `--output`, and
`--reward-config` override the defaults. The reward configuration is a YAML
mapping of `RewardConfig` field names in `post_training/rewards.py`; it also
contains the command-increment and destination bounds.

The inference runner's Redis controls use `inference_runner::command` containing
JSON with a unique `id` and an `action` of `start`, `stop`, or `exit`; its
status is published to `inference_runner::status`. The GUI uses these keys.

The default run comprises 20 iterations of 10 attempts each (200 attempts in
total). The training batch retains
contact transitions from successful and timed-out attempts; interrupted attempts
are discarded. A transition is recorded only when the larger fingertip force
in its starting state is strictly greater than 0.1 N. A subsequent force of
zero is still recorded as the outcome of that action. Non-contact steps continue
running the controller and updating its GRU state, but are not recorded.
Separate contact bouts are treated as terminal segments, with their recorded
GRU starting states; returns do not bootstrap across excluded non-contact
periods. If no contact transitions are retained, the update is skipped. The
output contains episode summaries, contact-transition JSONL traces, iteration
summaries, and inference-compatible checkpoints. An
export includes optimizer, critic, reference decoder and iteration state; pass
it as `--checkpoint` to resume. Start the inference server with that same
checkpoint before resuming or evaluating, because the runner checks the
checkpoint digest.

Checkpoints are saved every five completed iterations: 50 episode attempts
with the default 10 attempts per iteration. A run that ends between checkpoint
intervals does not write an extra final checkpoint. Changing `--attempts`
changes the number of episodes between saves; the interval remains five
iterations. Episode and iteration logs are written throughout the run.

The tracking reward is `exp(-((measured_force - desired_pressure)^2) / (2 * (0.2 N)^2))`.
The measured force is the maximum fingertip reading at the next tick, and the
desired pressure is the frozen decoder's prediction before the action. A zero
desired pressure is scored like any other target. The recording threshold,
maximum reward (`force_weight`, default 1) and standard deviation
(`force_sigma_n`, default 0.2 N) are
configurable. A recorded transition from above the contact threshold directly to
zero incurs a one-time `-5` contact-loss penalty if the robot's pre-action
link7 XY position is outside both destination circles (default radius 5 cm).
Inside a destination circle the penalty is waived. This zone heuristic does not
verify a physical drop. The penalty is added to the tracking reward and does not
end or reset the attempt. Its amount is configurable as `contact_loss_penalty`.
Episode and iteration summaries include `reward_version`, maximum reward,
standard deviation and penalty, so results can be distinguished from earlier functions. Episode
summaries also include the nonzero reward count and fraction; a fraction of
`null` means the episode had no recorded transitions.
Gaussian rewards may be nonzero even when they are extremely small, so the
nonzero fraction alone does not show how often force is close to its target.

PPO samples only the gripper opening. The frozen original decoder supplies the
robot pose and pressure reference, both during rollouts and when the exported
checkpoint is used by the inference runner. Earlier PPO checkpoints that trained
position actions cannot be resumed with this gripper-only action space; start
from the original checkpoint instead.

The runner enforces the existing planner deadlines. A slow inference server can
miss those deadlines and produce no valid rollouts. `inference_server.py`
supports an `--inference-steps` override, but reducing diffusion steps can
change policy behavior; measure task success when choosing it.
