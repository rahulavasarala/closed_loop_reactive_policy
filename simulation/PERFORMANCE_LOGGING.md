# Panda performance logging

Build with `cmake --build build/simulation`, create a log directory, and start
both the simulator and controller with the same `PANDA_PERF_DIR` environment
variable. For example:

```sh
mkdir -p /tmp/panda-perf
PANDA_PERF_DIR=/tmp/panda-perf ./build/simulation/panda_simulation --camera
PANDA_PERF_DIR=/tmp/panda-perf ./build/simulation/panda_controller
```

Run the simulator with `--no-camera` to compare viewer FPS without offscreen
capture. The recording camera is enabled by default and is required for RGB-D
recording. Use a separate log directory for each run; a no-camera run does not
create or remove `camera.csv`.

Run the policy in another terminal as usual. The logger writes `viewer.csv`,
`camera.csv` (when enabled), `physics.csv`, and `controller.csv`, overwriting files with
those names in the chosen directory. It is disabled when `PANDA_PERF_DIR` is
unset; the directory must already exist.

Each row summarizes approximately two seconds. `unix_s` is wall-clock Unix
time, `elapsed_s` is time since that loop's logger started, `count` is the
number of completed iterations, and `rate_hz` is count divided by interval
length. Each timed component has mean, 95th percentile, and maximum wall time
in milliseconds. These times include waiting and OS scheduling, not just CPU
execution. `missed` is the number of physics, camera, or controller iterations
that finished work after their scheduled deadline; viewer has no deadline.
`deadline_late` reports lateness relative to that deadline. The physics loop
can catch up after falling behind, so its rate can briefly exceed the nominal
frequency and its lateness can accumulate. The camera skips missed capture
slots instead of rendering catch-up bursts. The controller resets its schedule
when late.

Physics `controls_redis_and_bias` includes receiving controls, calculating
bias and processing resets; `publish_redis` includes state collection and the
Redis write. Viewer `scene` includes framebuffer size lookup, and camera
`convert_publish` includes depth conversion and the shared-memory write.
The measurements do not directly report GPU execution time: OpenGL calls can
return asynchronously or block for earlier GPU work. Compare simultaneous
viewer and camera intervals and use a system profiler to distinguish them.

For joint diagnostics, set `PANDA_CONTROL_TRACE=/tmp/panda-control.csv` on the
controller. It writes one row per completed controller cycle with wall and
simulation times, reset generation, joint position, velocity, commanded torque,
and current and desired Cartesian positions. For an ablation, also set
`PANDA_DISABLE_NULLSPACE=1`; use only for diagnosis, not data collection.
Only one current controller can own the simulator's Redis lease at a time.
