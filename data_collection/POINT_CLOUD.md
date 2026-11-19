# Fixed-camera point clouds

The simulator captures from `top_down_camera` in `franka_emika_panda/scene.xml`.
Rebuild the simulator and restart it and the recorder together: the camera
shared-memory protocol changed from v3 to v4. The existing shared-memory name
remains `panda_wrist_camera` for compatibility with recorder arguments.

The recorder writes `camera_calibration.json` into each new raw episode, and
the synchronizer copies it into the synchronized episode. Existing wrist-camera
episodes have no reliable fixed-camera calibration: they remain valid for RGB
training but cannot be used for point-cloud training. Collect and synchronize
new demonstrations before enabling the modality.

Configure workspace bounds (in robot-base meters), valid depth limits, and
number of points in `data_collection/point_cloud_parameters.yaml`. Enable
`point_cloud` in `data_loader.yaml` by uncommenting its entry; its `dss` and
`obs_horizon` are independent of RGB and state. The observation is float32
`[horizon, num_points, 6]` with RGB in [0,1] followed by XYZ in meters. RGB and
depth are obtained from the same camera frame even when neither is configured
as a separate observation. An empty workspace crop raises an error.

Inspect loader output with `python -m data_collection.data_loader_vis`. The
point-cloud panel displays the sampled RGBXYZ points in the robot base frame;
drag to rotate and use `[` and `]` to inspect the observation history. Pass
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
