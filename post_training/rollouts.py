"""Transition bookkeeping for sequential simulation-time decoder ticks."""
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class DecoderTick:
    simulation_time: float
    reset_generation: int
    observation: Any
    hidden: Any
    action: Any
    log_probability: float
    value: float
    reference: Any


class TransitionCollector:
    """Pair adjacent decoder ticks; a gap or reset invalidates the pending tick."""

    def __init__(self, max_interval_s):
        if not math.isfinite(max_interval_s) or max_interval_s <= 0:
            raise ValueError('max_interval_s must be positive')
        self.max_interval_s = float(max_interval_s)
        self.pending = None

    def clear(self):
        self.pending = None

    def push(self, tick):
        if not math.isfinite(tick.simulation_time):
            self.clear()
            raise ValueError('simulation time must be finite')
        previous, self.pending = self.pending, tick
        if previous is None:
            return None
        elapsed = tick.simulation_time - previous.simulation_time
        if (tick.reset_generation != previous.reset_generation or
                not 0 < elapsed <= self.max_interval_s):
            return None
        return previous, tick.observation


class EpisodeBatch:
    """Keep successful and timed-out attempts; discard interruptions."""

    def __init__(self, attempts):
        if not isinstance(attempts, int) or attempts < 1:
            raise ValueError('attempts must be a positive integer')
        self.attempts = attempts
        self.retained = []
        self.counts = {'success': 0, 'timeout': 0, 'interrupted': 0}

    @property
    def complete(self):
        return sum(self.counts.values()) >= self.attempts

    def finish(self, transitions, outcome):
        if self.complete:
            raise RuntimeError('batch already complete')
        if outcome not in self.counts:
            raise ValueError(f'unknown episode outcome: {outcome}')
        self.counts[outcome] += 1
        if outcome in ('success', 'timeout') and transitions:
            self.retained.append(tuple(transitions))
