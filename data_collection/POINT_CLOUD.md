# Fixed-camera point clouds

The simulator captures 224 × 224 RGB and depth frames from `top_down_camera` in
`franka_emika_panda/scene.xml`. The square aspect ratio has a narrower horizontal
field of view than the former 640 × 480 capture at the same vertical field of view.
Rebuild the simulator and restart it and the recorder together: the camera
shared-memory protocol changed from v3 to v4. The existing shared-memory name
remains `panda_wrist_camera` for compatibility with recorder arguments.

The recorder writes `rgb.mp4`, lossless HueCodec RGB in `depth.mp4`, camera
timestamps, and `camera_calibration.json` into each raw episode. The depth
range is 0.05–3.0 m; depths are clamped to this range and HueCodec quantizes
the original floating-point values. The synchronizer copies the calibration and
creates paired RGB/depth GOP-2 chunks (300 frames by default, configurable with
`--chunk-size`), with no change to the raw recordings. The loader seeks to the
requested frames and generates point clouds on the fly. Synchronized format v1
must be resynchronized from the raw episode before training. This format requires
PyAV with libx264/libx264rgb and huecodec in the Python environment; older
NPZ-based episodes are not supported by this pipeline.

For example, synchronize raw episodes into a new directory and then set
`synchronized_root` in `data_loader.yaml` to that directory:

```sh
python -m data_collection.data_synchronizer --input-root datasets/markovian_expert --output-root datasets/expert_sync_gop2
```

The synchronizer does not overwrite existing output episodes. GOP 2 can make
the synchronized videos larger; raw recordings and their encoding are unchanged.

To collect 50 expert attempts, start the simulator and controller, then run the
recorder in one terminal and the expert in another:

```sh
python -m data_collection.data_recorder --output-root datasets/markovian_expert
python high_level_controller/markovian_expert.py --num-trials 50 --record
```

Each trial stops any active recording, resets the simulator, and moves to a
randomized home position. The robot must remain within 5 mm of that target for
0.3 simulation seconds before recording and the expert's approach start. It
then records both transfers and the return home and waits for saving to finish.
The number of trials counts attempts, not verified successful transfers. The
recorder also accepts `r` for manual recording when attached to a terminal;
`--sync` on the expert retains the manual start workflow.

Optional pruning removes intervals where all specified keys stay within their
thresholds. For example, use a position threshold in meters and a gripper
threshold in normalized opening units:

```sh
python -m data_collection.data_synchronizer --input-root datasets/markovian_expert --output-root datasets/expert_sync_pruned --prune desired_pose_7d 0.005 --prune gripper_q_des 0.01
```

For 7D poses, only position is considered. Other prune keys must be scalars.
The retained samples are compacted to 60 Hz, so samples on opposite sides of a
removed interval become neighbors. Original timestamps are saved in
`source_simulation_timestamps` in `timeline.npz`. Include gripper or force keys
when their changes should prevent an interval from being pruned.

The recorder encodes camera frames while recording using a bounded queue. If
the encoder cannot keep up or fails, recording stops and the partial files are
left in a hidden episode directory with an `INCOMPLETE.txt` explanation. On a
normal stop, wait for the finalization message before starting another episode.

Configure workspace bounds (in robot-base meters), number of points, and
training augmentation in `data_collection/point_cloud_parameters.yaml`.
`point_cloud` is enabled in `data_loader.yaml`; its `dss` and `obs_horizon`
are independent of RGB and state. The observation is float32
`[horizon, num_points, 6]` with RGB in [0,1] followed by XYZ in meters. RGB and
depth are obtained from the same camera frame even when neither is configured
as a separate observation. Depth is decoded internally and is not a supported
observation modality. Camera intrinsics and the recorded camera-to-base
transform are used before workspace cropping. HueCodec range endpoints are
excluded as potentially clipped depth values. An empty crop raises an error.

Training samples use the configured color jitter, independent Gaussian XYZ
noise, and shared rigid translation and roll/pitch/yaw perturbations. The same
rigid perturbation and color offset are applied across an observation history.
Validation and the dataset viewer use unaugmented data. Points can move outside
the workspace after training augmentation because cropping happens first.

Inspect loader output with `python -m data_collection.data_loader_vis`. The
point-cloud panel displays the sampled RGBXYZ points in the robot base frame;
left-drag to rotate, middle-drag to pan, and scroll or right-drag to zoom; use
`[` and `]` to inspect the observation history. The view is retained when
changing samples. Pass
`--point-cloud-parameters /path/to/parameters.yaml` to use the same settings as
a training run. The panel initially shows the most recent observation.

To use a different parameters file, run:

```sh
python training/train_diffusion_policy_rdp.py point_cloud_parameters=/absolute/path/to/parameters.yaml
```

The `diffusion.dp3` settings in the training YAML control the point feature
dimension, color use, and PointNet normalization. DP3 reorders RGBXYZ to
XYZRGB internally. A separate RGB observation retains its ResNet encoder, and
low-dimensional observations are concatenated alongside the learned features.
Point-cloud configuration and episode calibration are stored in checkpoints and
must match when resuming. Switching observations or camera requires a new
compatible tokenizer checkpoint or a fresh two-stage run.

