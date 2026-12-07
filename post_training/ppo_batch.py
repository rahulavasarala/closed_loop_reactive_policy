"""Episode-level filtering and PPO updates, independent of the live runner."""
from __future__ import annotations

import copy
from pathlib import Path
import torch

from post_training.ppo_core import export_tokenizer, train_episodes
from post_training.rollouts import EpisodeBatch


class PPOBatchTrainer:
    def __init__(self, checkpoint, tokenizer, actor, critic, attempts=10, device='cpu'):
        self.checkpoint, self.tokenizer = checkpoint, tokenizer
        self.actor, self.critic, self.device = actor, critic, device
        self.attempts = attempts
        self.batch = EpisodeBatch(attempts)
        self.optimizer_state = None
        self.reference_state = None
        self.iteration = 0

    def finish_episode(self, session, outcome):
        """Commit contact transitions from successful or timed-out episodes."""
        self.batch.finish(session.transitions, outcome)
        if not self.batch.complete:
            return None
        segments = contact_segments(self.batch.retained)
        result = train_episodes(self.actor, self.critic, segments,
                                device=self.device, optimizer_state=self.optimizer_state)
        if result is not None:
            losses, stats, self.optimizer_state = result
        else:
            losses, stats = None, None
        summary = {'iteration': self.iteration, 'outcomes': dict(self.batch.counts),
                   'accepted_steps': sum(len(segment) for segment in segments),
                   'losses': losses, 'statistics': stats}
        self.batch = EpisodeBatch(self.attempts)
        self.iteration += 1
        return summary

    def save(self, path):
        """Save an inference-compatible checkpoint plus resumable PPO state."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        export_tokenizer(self.tokenizer, self.actor)
        checkpoint = copy.copy(self.checkpoint)
        checkpoint['tokenizer'] = self.tokenizer.state_dict()
        checkpoint['ppo_training'] = {'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(),
                                      'optimizer': self.optimizer_state, 'iteration': self.iteration,
                                      'reference': self.reference_state, 'actor_mode': 'gripper_only'}
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(checkpoint, temporary)
        temporary.replace(path)


def contact_segments(episodes):
    """Split retained episodes at no-contact steps without joining GRU histories.

    Each bout is a terminal gripper subtask: PPO does not bootstrap across
    excluded non-contact states. Stored per-step hidden states initialize each
    bout using the actual history observed during rollout.
    """
    segments = []
    for episode in episodes:
        current = []
        previous_index = None
        for transition in episode:
            index = transition.tick_index
            if current and index != previous_index + 1:
                last = copy.copy(current[-1])
                last.dones = torch.ones_like(last.dones)
                segments.append((*current[:-1], last))
                current = []
            current.append(transition)
            previous_index = index
        if current:
            last = copy.copy(current[-1])
            last.dones = torch.ones_like(last.dones)
            segments.append((*current[:-1], last))
    return segments
