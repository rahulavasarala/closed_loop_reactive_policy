#!/usr/bin/env python3
"""Run timestamped RDP plans against the simulated Panda using live tactile data."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import math
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import redis
import torch
import yaml
import zmq

from inference_common import checkpoint_digest, load_models, pack_message, unpack_message
from interpolator import ActionInterpolator, normalize_pose
from data_collection.data_recorder import EpisodeRecorder, LOW_DIMENSIONAL_MODALITIES
from data_collection.pressure_recorder import PressureRecorder, scalar
from data_collection.data_loader import MinMaxNormalizer
from data_collection.create_point_cloud import create_point_cloud
from decoder_inputs import normalize_decoder_state
from gui_helpers import build_fields

PRESSURE_REFERENCE_KEY = 'sim::franka::predicted_desired_pressure'
INFERENCE_COMMAND_KEY = 'inference_runner::command'
INFERENCE_STATUS_KEY = 'inference_runner::status'
INFERENCE_TELEMETRY_KEYS = tuple(dict.fromkeys([*LOW_DIMENSIONAL_MODALITIES.values(),
    'sim::franka::desired_cartesian_position', 'sim::franka::desired_cartesian_orientation',
    'sim::franka::sensed_force', 'sim::objects::rectangle_1::orientation',
    'sim::objects::rectangle_2::orientation', 'sim::franka::controller_lease',
    PRESSURE_REFERENCE_KEY, 'sim::franka::reset', 'sim::franka::reset_generation']))


class LiveCapture:
    """Collect state and camera frames independently of inference/decoding."""
    def __init__(self, recorder, needs_camera=True):
        self.recorder = recorder
        self.needs_camera = needs_camera
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name='rdp-live-capture', daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        next_low = next_camera = time.monotonic()
        try:
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= next_low:
                    self.recorder.capture_low_dimensional()
                    next_low = now + 1/60
                if self.needs_camera and now >= next_camera:
                    self.recorder.capture_camera()
                    next_camera = now + 1/30
                self.stop_event.wait(max(0., (min(next_low, next_camera) if self.needs_camera else next_low) - time.monotonic()))
        except Exception as exc:
            print(f'Live capture stopped: {exc}', flush=True)

    def close(self):
        self.stop_event.set()
        self.thread.join()
        self.recorder.close()


def at_or_before(samples, timestamp):
    for sample in reversed(samples):
        if sample[0] <= timestamp + 1e-9:
            return sample
    raise ValueError('not enough observation history')


def make_observations(checkpoint, low, cameras, anchor):
    """Build the same causal temporal windows and normalization as training."""
    normalizer = MinMaxNormalizer(checkpoint['normalization'])
    output = {}
    for key, (kind, stride, horizon) in checkpoint['sampling']['obs'].items():
        values = []
        for offset in range(horizon - 1, -1, -1):
            timestamp = anchor - offset * stride / checkpoint['timeline_hz']
            if kind in ('RGB', 'POINT_CLOUD'):
                _, _, frame, calibration = at_or_before(cameras, timestamp)
                if kind == 'RGB':
                    value = np.moveaxis(frame.rgb.astype(np.float32) / 255., -1, 0)
                else:
                    pc = checkpoint.get('point_cloud')
                    if pc is None or calibration not in pc['calibrations'].values():
                        raise ValueError('live camera calibration does not match checkpoint')
                    value = create_point_cloud(frame.rgb, frame.depth_m, calibration, pc['parameters'], seed=frame.generation)
            elif kind in ('SPATIAL', 'TS'):
                _, _, data = at_or_before(low, timestamp)
                if key not in data:
                    raise ValueError(f'live state has no modality {key}')
                value = np.asarray(data[key], dtype=np.float32).reshape(-1)
                value = normalizer.normalize(key, kind, value)
            else:
                raise ValueError(f'unsupported live observation type {kind}')
            values.append(value)
        output[key] = np.stack(values).astype(np.float32)
        if list(output[key].shape) != checkpoint['observation_shapes'][key]:
            raise ValueError(f'{key}: live observation shape differs from checkpoint')
    return output


def validate_settings(settings, checkpoint):
    hz = float(settings['action_hz'])
    latent_horizon = int(checkpoint['config']['tokenizer']['latent_horizon'])
    horizon = int(checkpoint['horizon'])
    if latent_horizon < 2 or horizon % latent_horizon:
        raise ValueError('checkpoint has an invalid latent horizon')
    segment = horizon // latent_horizon
    count = int(settings['num_actions_to_execute'])
    prefix = int(settings['inpaint_latents'])
    maximum = int(checkpoint['config']['diffusion']['max_inpaint_latents'])
    if count != settings['num_actions_to_execute'] or count <= 0 or count % segment:
        raise ValueError('num_actions_to_execute must be a positive whole number of latent segments')
    if prefix != settings['inpaint_latents'] or not 1 <= prefix <= maximum or prefix > count // segment or count // segment + prefix > latent_horizon:
        raise ValueError('inpaint_latents and execution interval must fit the trained latent horizon')
    expected = checkpoint['timeline_hz'] / next(iter(checkpoint['sampling']['actions'].values()))[1]
    if not math.isclose(hz, expected) or not math.isclose(float(settings['fast_decoder_hz']), expected):
        raise ValueError('action_hz and fast_decoder_hz must match the checkpoint action rate')
    if not math.isclose(float(settings['planner_hz']), hz / count):
        raise ValueError('planner_hz must equal action_hz / num_actions_to_execute')
    if any(not math.isfinite(float(settings[k])) or float(settings[k]) <= 0
           for k in ('control_hz', 'state_max_age_seconds', 'camera_max_age_seconds', 'request_timeout_seconds')):
        raise ValueError('rates, freshness limits, and request timeout must be positive')


def plan_overlap(active, advance, prefix_count, segment_duration):
    """Return the next plan's aligned start and committed latent prefix."""
    anchor = active['anchor'] + advance * segment_duration
    prefix = active['latent'][advance:advance + prefix_count].copy()
    return anchor, prefix


def accept_prediction(request, metadata, arrays, now, generation, latent_horizon, latent_dim, segment_duration):
    """Validate the complete response before scheduling its handoff."""
    count = len(request['prefix'])
    latent = arrays['latent']
    expected = request['anchor'] + np.arange(latent_horizon) * segment_duration
    deadline = request['anchor'] + count * segment_duration
    valid = (request['generation'] == generation and metadata.get('status') == 'ok'
             and metadata.get('request_id') == request['id'] and metadata.get('anchor_time') == request['anchor']
             and latent.shape == (latent_horizon, latent_dim) and np.isfinite(latent).all()
             and arrays['latent_times'].shape == expected.shape
             and np.allclose(arrays['latent_times'], expected, atol=1e-6, rtol=0)
             and np.allclose(latent[:count], request['prefix'], atol=1e-5, rtol=0))
    if not valid or now >= deadline:
        raise ValueError('invalid or late response')
    return {'latent': latent, 'anchor': request['anchor'], 'deadline': deadline, 'requested': False}


def startup_prefix(checkpoint, at, state, count):
    normalizer = MinMaxNormalizer(checkpoint['normalization'])
    values = {'desired_pose_7d': np.asarray(state['current_pose_7d'], dtype=np.float32),
              'gripper_q_des': np.asarray(state['gripper_q_des'], dtype=np.float32).reshape(-1)}
    if 'desired_pressure' in checkpoint['action_names']:
        values['desired_pressure'] = np.asarray(state['desired_pressure'], dtype=np.float32).reshape(-1)
    action = np.concatenate([normalizer.normalize(key, checkpoint['sampling']['actions'][key][0], values[key])
                             for key in checkpoint['action_names']])
    actions = torch.as_tensor(np.tile(action, (checkpoint['horizon'], 1)), device=at.device).unsqueeze(0)
    with torch.no_grad():
        return at.encode(actions, deterministic=True)[0][0, :count].cpu().numpy()


def decode_increment(checkpoint, at, latent, state, hidden):
    inputs = normalize_decoder_state(state, checkpoint['decoder_schema'])
    condition = torch.as_tensor(inputs, dtype=torch.float32, device=at.device).reshape(1, 1, -1)
    z = torch.as_tensor(latent, dtype=torch.float32, device=at.device).reshape(1, 1, -1)
    with torch.no_grad():
        action, hidden = at.decode_steps(z, condition, hidden)
    action = action[0, 0].cpu().numpy()
    if not np.isfinite(action).all():
        raise ValueError('decoder produced non-finite action')
    normalizer = MinMaxNormalizer(checkpoint['normalization'])
    unpacked, offset = {}, 0
    for key in checkpoint['action_names']:
        dim = checkpoint['action_dims'][key]
        unpacked[key] = normalizer.denormalize(key, checkpoint['sampling']['actions'][key][0], action[offset:offset + dim])
        offset += dim
    pressure = float(unpacked['desired_pressure'][0]) if 'desired_pressure' in unpacked else None
    return normalize_pose(unpacked['desired_pose_7d']), float(unpacked['gripper_q_des'][0]), pressure, hidden


def reference_decoder(checkpoint, tokenizer):
    """Restore the frozen pose decoder saved by gripper-only PPO."""
    metadata = checkpoint.get('ppo_training', {})
    if metadata.get('actor_mode') != 'gripper_only':
        return None
    if metadata.get('reference') is None:
        raise ValueError('gripper-only checkpoint is missing its frozen reference decoder')
    reference = copy.deepcopy(tokenizer)
    reference.load_state_dict(metadata['reference'])
    reference.eval()
    return reference


def decode_mixed(checkpoint, tokenizer, reference, latent, state, hidden):
    if reference is None:
        return decode_increment(checkpoint, tokenizer, latent, state, hidden)
    trained_hidden, reference_hidden = hidden if hidden is not None else (None, None)
    _, grip, _, trained_hidden = decode_increment(checkpoint, tokenizer, latent, state, trained_hidden)
    pose, _, pressure, reference_hidden = decode_increment(checkpoint, reference, latent, state, reference_hidden)
    return pose, grip, pressure, (trained_hidden, reference_hidden)


def publish_pressure_reference(client, pressure):
    if pressure is not None:
        if not np.isfinite(pressure):
            raise ValueError('predicted pressure must be finite')
        client.set(PRESSURE_REFERENCE_KEY, json.dumps(pressure))


class Publisher:
    """Publish at the control rate independently of decoder and network work."""
    def __init__(self, interpolator, hz):
        self.interpolator = interpolator
        self.period = 1 / hz
        self.lock = threading.Lock()
        self.now = None
        self.enabled = True
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name='rdp-control', daemon=True)

    def run(self):
        next_tick = time.monotonic()
        while not self.stop.is_set():
            try:
                raw = self.interpolator.redis.get('sim::franka::simulation_time')
                sim_time = float(json.loads(raw)) if raw is not None else None
            except (ValueError, TypeError, redis.RedisError):
                sim_time = None
            with self.lock:
                if self.enabled and self.now is not None and self.interpolator.start is not None:
                    # The capture buffer runs at 60 Hz; read the simulator clock
                    # directly to interpolate between those samples.
                    tick = sim_time if sim_time is not None and self.now <= sim_time <= self.now + .1 else self.now
                    self.interpolator.publish(tick)
            next_tick += self.period
            delay = next_tick - time.monotonic()
            if delay < -self.period:
                next_tick = time.monotonic()
            self.stop.wait(max(0., delay))

    def start(self):
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()


class InferenceControl:
    """Redis start/stop control for ordinary inference."""
    def __init__(self, start=False):
        self.running = start
        self.exiting = False
        self.last_command = None
        self.last_poll = 0.
        self.hidden = self.last_time = self.generation = None

    def initialize(self, checkpoint, tokenizer, client, settings):
        self.checkpoint, self.tokenizer, self.client = checkpoint, tokenizer, client
        self.reference = reference_decoder(checkpoint, tokenizer)
        raw = client.get(INFERENCE_COMMAND_KEY)
        if raw:
            try:
                self.last_command = json.loads(raw).get('id')
            except (ValueError, AttributeError):
                pass

    def poll(self, now):
        wall = time.monotonic()
        if wall - self.last_poll >= .1:
            self.last_poll = wall
            raw = self.client.get(INFERENCE_COMMAND_KEY)
            try:
                command = json.loads(raw) if raw else {}
                if command.get('id') and command['id'] != self.last_command:
                    self.last_command = command['id']
                    action = command.get('action')
                    if action == 'exit':
                        self.exiting = True
                    elif action in ('start', 'stop'):
                        self.running = action == 'start'
                        self.hidden = self.last_time = self.generation = None
            except (ValueError, AttributeError, TypeError):
                pass
            self.client.set(INFERENCE_STATUS_KEY, json.dumps({'state': 'running' if self.running else 'paused'}), ex=5)
        return 'exit' if self.exiting else 'run' if self.running else 'pause'

    def decode(self, timestamp, generation, state, latent):
        if (self.generation != generation or self.last_time is None or
                not 0 < timestamp - self.last_time <= .05):
            self.hidden = None
        self.generation, self.last_time = generation, timestamp
        pose, grip, pressure, self.hidden = decode_mixed(self.checkpoint, self.tokenizer, self.reference, latent, state, self.hidden)
        return (pose, grip, pressure), None

    def finish(self, outcome):
        self.hidden = self.last_time = self.generation = None


class InferenceTrials(InferenceControl):
    """Reset, home, run and optionally record sequential inference trials."""
    def __init__(self, start=False, num_trials=1, record_pressure=False,
                 pressure_output=Path('runs/pressure_trials'), headless=False):
        super().__init__(start=False)
        self.auto_start, self.headless = start, headless
        self.num_trials, self.completed, self.attempt = num_trials, 0, 0
        self.record_pressure, self.pressure_output = record_pressure, pressure_output
        self.phase, self.last_outcome = 'paused', None
        self.episode_start = self.last_sim = None
        self.pressure_recorder = None
        self.prediction = None
        self.zero_events, self.last_force, self.last_zero_time = 0, None, None
        self.last_success_check = 0.

    def initialize(self, checkpoint, tokenizer, client, settings):
        super().initialize(checkpoint, tokenizer, client, settings)
        if self.record_pressure:
            self.pressure_recorder = PressureRecorder(client, 'inference', self.pressure_output,
                                                       settings.get('_checkpoint_path'), settings.get('_checkpoint_digest'))
        if self.auto_start:
            self._reset()
        self._status()

    def _status(self):
        elapsed = (max(0., self.last_sim - self.episode_start)
                   if self.episode_start is not None and self.last_sim is not None else None)
        prediction = self.prediction
        self.client.set(INFERENCE_STATUS_KEY, json.dumps({'state': self.phase, 'trial': min(self.completed + 1, self.num_trials),
                        'num_trials': self.num_trials, 'attempt': self.attempt, 'completed': self.completed,
                        'episode_elapsed': elapsed, 'last_outcome': self.last_outcome,
                        'prediction': None if prediction is None else prediction[0],
                        'prediction_updated_at': None if prediction is None else prediction[1],
                        'zero_events': self.zero_events, 'last_zero_time': self.last_zero_time,
                        'record_pressure': self.record_pressure,
                        'recording_error': None if self.pressure_recorder is None else self.pressure_recorder.error}), ex=5)

    def _reset(self):
        from high_level_controller.markovian_expert import ExpertPolicy, PolicyConfig
        raw = self.client.get('sim::franka::reset_generation')
        if raw is None:
            raise RuntimeError('simulator reset generation is unavailable')
        self.reset_generation = int(json.loads(raw))
        self.client.set('sim::franka::reset', '1')
        self.reset_started = time.monotonic()
        self.home_policy = ExpertPolicy(self.client, PolicyConfig(), reset=False)
        self.phase = 'resetting'
        self.episode_start = None
        self.prediction = None
        self.zero_events, self.last_force, self.last_zero_time = 0, None, None
        self.last_success_check = 0.
        self.hidden = self.last_time = self.generation = None

    def _home(self, now, wall):
        from high_level_controller.markovian_expert import Phase
        if wall - self.home_started > 30.:
            raise RuntimeError('robot did not settle at randomized home within 30 seconds')
        if wall < self.home_next:
            return
        self.home_next = wall + 1. / self.home_policy.config.rate_hz
        state = self.home_policy._read_state()
        if state is None:
            if wall - self.home_last_state > 5.:
                raise RuntimeError('simulator state unavailable during homing')
            return
        self.home_last_state = wall
        sim = state['simulation_time']
        if self.home_policy.phase_started_at is None:
            self.home_policy._set_phase(Phase.START_HOME, sim)
            self.home_policy._start_trajectory(state, self.home_policy.start_home_position,
                                               self.home_policy.config.start_home_duration_s, arc_height=0.)
        done = self.home_policy._follow_trajectory(state, 1., 0.)
        error = np.linalg.norm(state['position'] - self.home_policy.start_home_position)
        if done and error <= self.home_policy.config.start_home_tolerance_m:
            if self.home_settled is None:
                self.home_settled = sim
            if sim - self.home_settled >= self.home_policy.config.start_home_settle_s and now is not None and abs(now - sim) <= .1:
                self.attempt += 1
                self.episode_start, self.phase = sim, 'running'
                if self.pressure_recorder is not None:
                    self.pressure_recorder.start_trial(self.completed + 1, self.attempt, sim)
                print(f'Inference trial {self.completed + 1}/{self.num_trials} started', flush=True)
        else:
            self.home_settled = None

    def _success(self):
        from high_level_controller.markovian_expert import PolicyConfig
        raw = self.client.mget(['sim::objects::rectangle_1::position', 'sim::objects::rectangle_2::position'])
        try:
            points = [np.asarray(json.loads(value), dtype=float).reshape(-1) for value in raw]
            if any(p.size != 3 or not np.isfinite(p).all() for p in points):
                return False
            slots = [np.asarray(slot[:2]) for slot in PolicyConfig().destination_slots]
            return any(all(np.linalg.norm(points[i][:2] - slots[assignment[i]]) <= .05 for i in range(2))
                       for assignment in ((0, 1), (1, 0)))
        except (TypeError, ValueError):
            return False

    def poll(self, now):
        wall = time.monotonic()
        if (self.phase == 'running' and now is not None and self.last_sim is not None
                and now < self.last_sim - 1e-6):
            self.last_sim = now
            self.phase = 'paused'
            self._status()
            return 'interrupted'
        if now is not None:
            self.last_sim = now
        if wall - self.last_poll >= .1:
            self.last_poll = wall
            raw = self.client.get(INFERENCE_COMMAND_KEY)
            try:
                command = json.loads(raw) if raw else {}
                if command.get('id') and command['id'] != self.last_command:
                    self.last_command = command['id']
                    action = command.get('action')
                    if action == 'exit':
                        self.phase = 'exit'
                    elif action == 'stop':
                        was_running = self.phase == 'running'
                        self.phase = 'paused'
                        if was_running:
                            self._status()
                            return 'interrupted'
                    elif action == 'start' and self.phase == 'paused' and self.completed < self.num_trials:
                        self._reset()
            except (ValueError, AttributeError, TypeError):
                pass
            self._status()
        if self.phase == 'exit' or (self.phase == 'complete' and self.headless):
            return 'exit'
        if self.phase == 'resetting':
            generation = self.client.get('sim::franka::reset_generation')
            reset = self.client.get('sim::franka::reset')
            if generation is not None and int(json.loads(generation)) > self.reset_generation and reset == '0':
                self.phase = 'homing'
                self.home_started = self.home_last_state = wall
                self.home_next, self.home_settled = 0., None
            elif wall - self.reset_started > 5.:
                raise RuntimeError('simulator did not acknowledge reset')
        if self.phase == 'homing':
            self._home(now, wall)
        if self.phase != 'running' or now is None:
            return 'pause'
        if now - self.episode_start >= 15.:
            return 'timeout'
        if wall - self.last_success_check >= .05:
            self.last_success_check = wall
            if self._success():
                return 'success'
        return 'run'

    def decode(self, timestamp, generation, state, latent):
        forces = [float(np.asarray(state[key]).item()) for key in ('left_fingertip_force', 'right_fingertip_force')]
        force = max(forces)
        if self.last_force is not None and self.last_force > .1 and force == 0.:
            self.zero_events += 1
            self.last_zero_time = timestamp
        self.last_force = force
        return super().decode(timestamp, generation, state, latent)

    def on_prediction(self, pressure, simulation_time):
        if pressure is not None:
            self.prediction = (float(pressure), time.time())
            if self.pressure_recorder is not None:
                self.pressure_recorder.set_prediction(pressure, simulation_time)

    def finish(self, outcome):
        super().finish(outcome)
        if self.pressure_recorder is not None:
            self.pressure_recorder.finish_trial(outcome, self.last_sim)
        self.last_outcome = outcome
        if outcome == 'interrupted':
            self.phase = 'paused'
        else:
            self.completed += 1
            if self.completed >= self.num_trials:
                self.phase = 'complete'
            else:
                self._reset()
        self._status()

    def close(self):
        if self.pressure_recorder is not None:
            self.pressure_recorder.close()


def format_inference_telemetry(info, values, now=None):
    """Format trial status without importing PPO or reading untrusted stale predictions."""
    now = time.time() if now is None else now
    left = scalar(values.get('sim::franka::left_fingertip_force'))
    right = scalar(values.get('sim::franka::right_fingertip_force'))
    updated = info.get('prediction_updated_at')
    fresh = updated is not None and 0 <= now - updated <= 1.
    target = info.get('prediction')
    target_text = f'{target:.3f} N' if target is not None and fresh else '-- (no fresh prediction)'
    last_zero = info.get('last_zero_time')
    return {'state': info.get('state', 'Waiting for runner'),
            'trial': f"{info.get('trial', '--')} / {info.get('num_trials', '--')} (attempt {info.get('attempt', 0)})",
            'elapsed': '--' if info.get('episode_elapsed') is None else f"{info['episode_elapsed']:.2f} s",
            'measured': '--' if left is None or right is None else f'{max(left, right):.3f} N',
            'fingertips': f"{'--' if left is None else f'{left:.3f}'} / {'--' if right is None else f'{right:.3f}'} N",
            'target': target_text,
            'event': f"{info.get('zero_events', 0)} this trial; last: {last_zero if last_zero is not None else '--'}",
            'outcome': info.get('last_outcome') or '--',
            'recording': (f"Error: {info['recording_error']}" if info.get('recording_error') else
                          ('Recording' if info.get('state') == 'running' else 'Enabled (inactive)')
                          if info.get('record_pressure') else 'Disabled')}


def gui_main():
    """Run Tk on the main thread and inference in a worker."""
    import sys
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument('--no-gui', action='store_true')
    preliminary.add_argument('--settings', type=Path, default=Path(__file__).with_name('inference_settings.yaml'))
    preliminary.add_argument('--num-trials', type=int, default=1)
    preliminary.add_argument('--record-pressure', action='store_true')
    preliminary.add_argument('--pressure-output', type=Path, default=Path('runs/pressure_trials'))
    options, remaining = preliminary.parse_known_args()
    argv = ['--settings', str(options.settings), '--num-trials', str(options.num_trials),
            '--pressure-output', str(options.pressure_output), *(['--record-pressure'] if options.record_pressure else []), *remaining]
    if options.num_trials < 1:
        preliminary.error('--num-trials must be positive')
    if '-h' in remaining or '--help' in remaining:
        main(argv)
        return
    if options.no_gui:
        main(argv, training_hook=InferenceTrials(start=True, num_trials=options.num_trials,
             record_pressure=options.record_pressure, pressure_output=options.pressure_output, headless=True))
        return
    import tkinter as tk
    from tkinter import ttk
    settings = yaml.safe_load(options.settings.read_text())
    client = redis.Redis(host=settings['redis_host'], port=settings['redis_port'], decode_responses=True)
    root = tk.Tk()
    root.title('Inference control')
    root.geometry('900x700')
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)
    frame = ttk.Frame(root, padding=16)
    frame.grid(row=0, column=0, sticky='ew')
    labels = (('state', 'Status'), ('trial', 'Trial'), ('elapsed', 'Trial time'),
              ('measured', 'Measured force from Redis (max)'), ('fingertips', 'Left / right fingertip force'),
              ('target', 'Current predicted desired force'), ('event', '> 0.1 N to zero events'),
              ('outcome', 'Previous trial outcome'), ('recording', 'Pressure recording'))
    fields = build_fields(frame, labels)
    canvas = tk.Canvas(root, highlightthickness=0)
    scroll = ttk.Scrollbar(root, orient='vertical', command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set)
    canvas.grid(row=1, column=0, sticky='nsew')
    scroll.grid(row=1, column=1, sticky='ns')
    key_frame = ttk.Frame(canvas, padding=16)
    canvas.create_window((0, 0), window=key_frame, anchor='nw')
    key_frame.bind('<Configure>', lambda _: canvas.configure(scrollregion=canvas.bbox('all')))
    keys = INFERENCE_TELEMETRY_KEYS
    key_fields = build_fields(key_frame, [(key, key) for key in keys])

    def command(action):
        client.set(INFERENCE_COMMAND_KEY, json.dumps({'id': uuid.uuid4().hex, 'action': action}))

    row = len(labels)
    ttk.Button(frame, text='Start', command=lambda: command('start')).grid(row=row, column=0, pady=(10, 0))
    ttk.Button(frame, text='Stop', command=lambda: command('stop')).grid(row=row, column=1, pady=(10, 0))
    errors = []

    def worker():
        try:
            main(argv, training_hook=InferenceTrials(num_trials=options.num_trials,
                 record_pressure=options.record_pressure, pressure_output=options.pressure_output))
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    def refresh():
        if not thread.is_alive():
            root.quit()
            return
        try:
            raw_status = client.get(INFERENCE_STATUS_KEY)
            info = json.loads(raw_status) if raw_status else {}
            values = dict(zip(keys, client.mget(keys)))
            formatted = format_inference_telemetry(info, values)
            for key, value in formatted.items():
                fields[key].configure(text=value)
            for key in keys:
                value = formatted['target'] if key == PRESSURE_REFERENCE_KEY else (values[key] if values[key] is not None else '--')
                key_fields[key].configure(text=value)
        except (redis.RedisError, ValueError, TypeError):
            fields['state'].configure(text='Redis unavailable or invalid status')
        root.after(200, refresh)

    def close():
        command('exit')
        root.quit()

    root.protocol('WM_DELETE_WINDOW', close)
    root.after(200, refresh)
    try:
        root.mainloop()
    finally:
        if thread.is_alive():
            command('exit')
            thread.join(timeout=10)
        client.close()
        root.destroy()
    if errors:
        raise errors[0]


def main(argv=None, training_hook=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, default=Path(__file__).with_name('inference_settings.yaml'))
    parser.add_argument('--checkpoint', help='override checkpoint in settings')
    parser.add_argument('--device', help='override the decoder device')
    parser.add_argument('--no-gui', action='store_true', help='run without the control window')
    parser.add_argument('--num-trials', type=int, default=1, help='number of completed trials')
    parser.add_argument('--record-pressure', action='store_true', help='save pressure data for each trial')
    parser.add_argument('--pressure-output', type=Path, default=Path('runs/pressure_trials'))
    args = parser.parse_args(argv)
    settings = yaml.safe_load(args.settings.read_text())
    if args.device:
        settings['device'] = args.device
    checkpoint_path = args.checkpoint or settings.get('checkpoint')
    if not checkpoint_path:
        parser.error('provide --checkpoint or set checkpoint in inference_settings.yaml')
    if args.num_trials < 1:
        parser.error('--num-trials must be positive')
    checkpoint, at, _ = load_models(checkpoint_path, settings['device'], include_policy=False)
    frozen_reference = reference_decoder(checkpoint, at) if training_hook is None else None
    validate_settings(settings, checkpoint)
    digest = checkpoint_digest(checkpoint_path)
    settings['_checkpoint_path'] = str(Path(checkpoint_path).resolve())
    settings['_checkpoint_digest'] = digest
    client = redis.Redis(host=settings['redis_host'], port=settings['redis_port'], decode_responses=True)
    recorder = EpisodeRecorder(Path('.'), client, settings['camera_shm'])
    needs_camera = any(spec[0] in ('RGB', 'POINT_CLOUD') for spec in checkpoint['sampling']['obs'].values())
    capture = LiveCapture(recorder, needs_camera=needs_camera)
    publisher = Publisher(ActionInterpolator(client), float(settings['control_hz']))
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rdp-request')
    hz = float(settings['action_hz'])
    segment = at.segment_steps
    prefix_count = int(settings['inpaint_latents'])
    advance = int(settings['num_actions_to_execute']) // segment
    segment_duration = segment / hz
    next_id = 0
    pending = candidate = active = None
    inflight = None
    hidden = None
    last_sim = None
    last_progress = time.monotonic()
    next_decode = None
    generation = 0
    if training_hook is not None:
        training_hook.initialize(checkpoint, at, client, settings)
        publisher.enabled = False

    def request(request_id, anchor, observation_time, prefix, low, cameras):
        obs = make_observations(checkpoint, low, cameras, observation_time)
        obs['latent_prefix'] = prefix
        obs['prefix_times'] = anchor + np.arange(len(prefix)) * segment_duration
        context = zmq.Context.instance()
        sock = context.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(settings['server_address'])
        try:
            sock.send_multipart(pack_message({'request_id': request_id, 'anchor_time': anchor,
                                             'checkpoint_digest': digest}, obs))
            if not sock.poll(int(float(settings['request_timeout_seconds']) * 1000)):
                raise TimeoutError('inference server timed out')
            return unpack_message(sock.recv_multipart())
        finally:
            sock.close(linger=0)

    capture.start()
    publisher.start()
    print('Waiting for live observation history and inference server.', flush=True)
    try:
        while True:
            time.sleep(.001)
            wall = time.monotonic()
            low, cameras = recorder.live_snapshot()
            if not low:
                if training_hook is not None:
                    mode = training_hook.poll(None)
                    with publisher.lock:
                        publisher.enabled = False
                        publisher.interpolator.start = publisher.interpolator.end = None
                        publisher.interpolator.waypoints.clear()
                    if active is not None or candidate is not None or pending is not None:
                        generation += 1
                    active = candidate = pending = None
                    hidden = next_decode = None
                    if mode in ('success', 'timeout', 'interrupted'):
                        training_hook.finish(mode)
                    if mode == 'exit':
                        break
                continue
            now = float(low[-1][0])
            if last_sim is not None and now < last_sim - 1e-6:
                generation += 1
                active = candidate = pending = None
                hidden = next_decode = None
                with publisher.lock:
                    publisher.interpolator.start = publisher.interpolator.end = None
                last_progress = wall
            elif last_sim is None or now > last_sim + 1e-9:
                last_progress = wall
            last_sim = now
            if training_hook is not None:
                mode = training_hook.poll(now)
                if mode != 'run':
                    with publisher.lock:
                        publisher.enabled = False
                        publisher.interpolator.start = publisher.interpolator.end = None
                        publisher.interpolator.waypoints.clear()
                    if active is not None or candidate is not None or pending is not None:
                        generation += 1
                    active = candidate = pending = None
                    hidden = next_decode = None
                    if mode in ('success', 'timeout', 'interrupted'):
                        training_hook.finish(mode)
                    if mode == 'exit':
                        break
                    continue
                with publisher.lock:
                    publisher.enabled = True
            wall_ns = time.time_ns()
            needs_camera = any(spec[0] in ('RGB', 'POINT_CLOUD') for spec in checkpoint['sampling']['obs'].values())
            fresh = ((wall_ns - low[-1][1]) / 1e9 <= settings['state_max_age_seconds']
                     and wall - last_progress <= settings['state_max_age_seconds']
                     and (not needs_camera or (cameras and (wall_ns - cameras[-1][1]) / 1e9 <= settings['camera_max_age_seconds']
                                              and now - cameras[-1][0] <= settings['camera_max_age_seconds'])))
            with publisher.lock:
                publisher.now = now
                if publisher.interpolator.start is None and fresh:
                    state = low[-1][2]
                    publisher.interpolator.initialize(now, state['current_pose_7d'], float(state['gripper_q_des'].item()))
                if not fresh and publisher.interpolator.start is not None:
                    publisher.interpolator.hold(now)
            if not fresh:
                if active is not None or pending is not None or candidate is not None:
                    generation += 1
                active = pending = candidate = None
                hidden = next_decode = None
                continue
            if pending is not None and pending['future'].done():
                request_info = pending
                pending = None
                try:
                    meta, arrays = request_info['future'].result()
                    candidate = accept_prediction(request_info, meta, arrays, now, generation,
                                                  at.downsampled_input_h, at.n_embed, segment_duration)
                except (ValueError, KeyError, RuntimeError, TimeoutError, zmq.ZMQError) as exc:
                    print(f'Discarded inference response: {exc}', flush=True)
            if pending is not None and now >= pending['anchor'] + prefix_count * segment_duration:
                print('Inference missed its committed prefix deadline.', flush=True)
                pending = None
            if candidate is not None and now >= candidate['deadline']:
                active, candidate = candidate, None
                next_decode = active['deadline']
            if active is not None and now >= active['anchor'] + checkpoint['horizon'] / hz:
                active = None
                hidden = next_decode = None
                with publisher.lock:
                    publisher.interpolator.hold(now)
            if active is not None and next_decode is not None and now >= next_decode:
                # The current measurement predicts the next waypoint, so use
                # the latent segment that contains that waypoint's timestamp.
                index = int(round((next_decode - active['anchor']) * hz)) + 1
                if index < checkpoint['horizon']:
                    try:
                        state = at_or_before(low, next_decode)[2]
                        if training_hook is None:
                            pose, grip, pressure, hidden = decode_mixed(checkpoint, at, frozen_reference, active['latent'][index // segment], state, hidden)
                        else:
                            command, outcome = training_hook.decode(next_decode, generation, state, active['latent'][index // segment])
                            if outcome is not None:
                                with publisher.lock:
                                    publisher.enabled = False
                                    publisher.interpolator.start = publisher.interpolator.end = None
                                    publisher.interpolator.waypoints.clear()
                                active = candidate = pending = None
                                hidden = next_decode = None
                                generation += 1
                                training_hook.finish(outcome)
                                continue
                            pose, grip, pressure = command
                        target_time = next_decode + 1 / hz
                        if target_time > now:
                            publish_pressure_reference(client, pressure)
                            if training_hook is not None and hasattr(training_hook, 'on_prediction'):
                                training_hook.on_prediction(pressure, now)
                            with publisher.lock:
                                publisher.interpolator.set_target(now, target_time, pose, grip)
                        next_decode += 1 / hz
                        if next_decode <= now - 1 / hz:
                            raise ValueError('fast decoder missed its action deadline')
                    except (ValueError, RuntimeError, redis.RedisError) as exc:
                        print(f'Invalid decoded action: {exc}', flush=True)
                        active = None
                        hidden = next_decode = None
                        with publisher.lock:
                            publisher.interpolator.hold(now)
                        if training_hook is not None:
                            with publisher.lock:
                                publisher.enabled = False
                            training_hook.finish('interrupted')
                else:
                    next_decode += 1 / hz
            if pending is None and candidate is None and (inflight is None or inflight.done()) and (active is None or
                    (not active['requested'] and now >= active['anchor'] + advance * segment_duration)):
                try:
                    if active is None:
                        anchor = now + checkpoint['action_start_offset_ticks'] / checkpoint['timeline_hz']
                        prefix = startup_prefix(checkpoint, at, low[-1][2], prefix_count)
                        hidden = next_decode = None
                    else:
                        anchor, prefix = plan_overlap(active, advance, prefix_count, segment_duration)
                        active['requested'] = True
                    next_id += 1
                    future = pool.submit(request, next_id, anchor, now, prefix, low, cameras)
                    inflight = future
                    pending = {'future': future, 'id': next_id, 'anchor': anchor, 'prefix': prefix,
                               'generation': generation}
                except (ValueError, KeyError, RuntimeError) as exc:
                    print(f'Waiting for valid observations: {exc}', flush=True)
    except KeyboardInterrupt:
        print('Stopping inference runner.', flush=True)
    finally:
        publisher.close()
        capture.close()
        pool.shutdown(wait=True, cancel_futures=True)
        if training_hook is not None and hasattr(training_hook, 'close'):
            training_hook.close()
        client.close()


if __name__ == '__main__':
    gui_main()
