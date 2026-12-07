# Position-only experiment

This experiment observes both rectangles' XYZ positions in the simulator's world
frame, the robot pose, and gripper opening. The positions are sampled throughout
each episode, including while blocks move; they do not include block orientation.
The expert still uses its usual task logic. Action targets and tactile decoder
inputs are unchanged. No point cloud or image encoder is used.

From the repository root, with the `cl-rdp` environment activated, start Redis,
the simulator, and controller in separate terminals:

```sh
redis-server
./build/simulation/panda_simulation --no-camera
./build/simulation/panda_controller
```

In another terminal start the state-only recorder, then in a separate terminal
start 50 automatically recorded expert trials:

```sh
python data_collection/data_recorder.py --no-camera --output-root datasets/positions_raw
python high_level_controller/markovian_expert.py --record --num-trials 50
```

Each saved episode contains `rectangle_1_position.npz` and
`rectangle_2_position.npz`, with values and simulation/system timestamps. Check
that all 50 episodes completed; interrupted or failed attempts may need to be
recollected. Synchronize and train a fresh tokenizer and policy:

```sh
python data_collection/data_synchronizer.py --input-root datasets/positions_raw --output-root datasets/positions_sync
python training/train_diffusion_policy_rdp.py loader_config=data_collection/data_loader_positions.yaml
```

The position loader holds out 10% of episodes for validation with a fixed seed.
Its normalization file and dataset are separate from the vision experiment. For
Modal, select the same loader before launching (the default launcher continues to
use the original vision configuration):

```sh
RDP_MODAL_LOADER_CONFIG=data_collection/data_loader_positions.yaml python -m modal run training/train_modal.py --smoke-test
RDP_MODAL_LOADER_CONFIG=data_collection/data_loader_positions.yaml python -m modal run training/train_modal.py
```

Run inference with the newly trained checkpoint as described in `INFERENCE.md`;
the runner detects that the checkpoint has no camera observations. Evaluation
still requires live simulator block positions from Redis. A successful result
would support investigating the vision path, but the new collection and changed
input representation also affect the comparison, so it would not establish the
encoder as the sole cause by itself.
