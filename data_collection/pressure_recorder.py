"""Lightweight per-trial CSV recording of simulator pressure telemetry."""
from __future__ import annotations

import csv
import json
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import redis


KEYS = ('sim::franka::simulation_time', 'sim::franka::left_fingertip_force',
        'sim::franka::right_fingertip_force', 'sim::franka::desired_pressure')
FIELDS = ('simulation_time', 'wall_time_unix', 'left_force_n', 'right_force_n',
          'measured_force_n', 'desired_pressure_n', 'predicted_desired_pressure_n',
          'prediction_age_seconds', 'prediction_fresh')


def scalar(raw):
    if raw is None:
        return None
    try:
        value = json.loads(raw)
        if isinstance(value, list):
            if len(value) != 1:
                return None
            value = value[0]
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


class PressureRecorder:
    """One CSV and metadata file per started trial, sampled at 60 Hz wall time."""
    def __init__(self, client, controller, output_root=Path('runs/pressure_trials'),
                 checkpoint=None, checkpoint_digest=None, rate_hz=60.0, prediction_max_age=0.2):
        self.client, self.controller = client, controller
        self.checkpoint, self.checkpoint_digest = checkpoint, checkpoint_digest
        self.period = 1.0 / rate_hz
        self.prediction_max_age = prediction_max_age
        run_id = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8]
        self.run_dir = Path(output_root) / (controller + '-' + run_id)
        self.lock = threading.Lock()
        self.thread = None
        self.prediction = None
        self.error = None

    @property
    def active(self):
        return self.thread is not None

    def start_trial(self, trial, attempt, simulation_start):
        if self.active:
            raise RuntimeError('pressure recording already active')
        self.run_dir.mkdir(parents=True, exist_ok=True)
        stem = f'trial_{trial:03d}_attempt_{attempt:03d}'
        self.csv_path = self.run_dir / (stem + '.csv')
        self.metadata_path = self.run_dir / (stem + '.json')
        self.stream = self.csv_path.open('x', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.stream, fieldnames=FIELDS)
        self.writer.writeheader()
        self.stream.flush()
        self.samples = 0
        self.last_sample_simulation_time = None
        self.error = None
        self.started_wall = time.time()
        self.simulation_start = float(simulation_start)
        self.trial, self.attempt = trial, attempt
        with self.lock:
            self.prediction = None
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name='pressure-recorder', daemon=True)
        self.thread.start()

    def set_prediction(self, value, simulation_time):
        if self.controller != 'inference' or value is None or not self.active:
            return
        value, simulation_time = float(value), float(simulation_time)
        if not math.isfinite(value) or not math.isfinite(simulation_time):
            return
        with self.lock:
            self.prediction = (value, simulation_time, time.monotonic())

    def _sample(self):
        raw = self.client.mget(KEYS)
        sim, left, right, desired = [scalar(item) for item in raw]
        if sim is None:
            return
        self.last_sample_simulation_time = sim
        with self.lock:
            prediction = self.prediction
        age = None if prediction is None else max(0.0, time.monotonic() - prediction[2])
        self.writer.writerow({'simulation_time': sim, 'wall_time_unix': time.time(),
                              'left_force_n': left, 'right_force_n': right,
                              'measured_force_n': max(left, right) if left is not None and right is not None else None,
                              'desired_pressure_n': desired,
                              'predicted_desired_pressure_n': None if prediction is None else prediction[0],
                              'prediction_age_seconds': age,
                              'prediction_fresh': None if prediction is None else age <= self.prediction_max_age})
        self.samples += 1
        self.stream.flush()

    def _run(self):
        next_sample = time.monotonic()
        try:
            while not self.stop_event.is_set():
                try:
                    self._sample()
                except redis.RedisError as error:
                    self.error = f'Redis read failed: {error}'
                    break
                next_sample += self.period
                if next_sample < time.monotonic() - self.period:
                    next_sample = time.monotonic()
                self.stop_event.wait(max(0., next_sample - time.monotonic()))
        except Exception as error:
            self.error = str(error)

    def finish_trial(self, outcome, simulation_end=None):
        if not self.active:
            return
        self.stop_event.set()
        self.thread.join()
        self.thread = None
        self.stream.close()
        metadata = {'version': 1, 'controller': self.controller, 'trial': self.trial, 'attempt': self.attempt,
                    'checkpoint': self.checkpoint, 'checkpoint_digest': self.checkpoint_digest,
                    'outcome': outcome, 'simulation_start': self.simulation_start,
                    'simulation_end': self.last_sample_simulation_time if simulation_end is None else simulation_end,
                    'started_at_unix': self.started_wall, 'ended_at_unix': time.time(), 'samples': self.samples,
                    'complete': outcome in ('success', 'timeout') and self.error is None and self.samples > 0,
                    'error': self.error if self.error is not None else ('no valid samples' if self.samples == 0 else None),
                    'csv': self.csv_path.name}
        self.metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        print(f'Pressure recording: {self.csv_path} ({self.samples} samples, {outcome})', flush=True)

    def close(self):
        self.finish_trial('interrupted')
