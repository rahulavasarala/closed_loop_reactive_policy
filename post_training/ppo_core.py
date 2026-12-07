"""RSL-RL adapters for the pretrained recurrent action decoder."""
from __future__ import annotations

import copy
import torch
from torch import nn
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel, RNNModel
from rsl_rl.storage import RolloutStorage


class SelectedDecoderHead(nn.Module):
    """Keep all original outputs for export, but sample only gripper opening."""
    def __init__(self, output, indices):
        super().__init__()
        self.output = copy.deepcopy(output)
        self.register_buffer('indices', torch.as_tensor(indices, dtype=torch.long))

    def forward(self, hidden):
        return self.output(hidden).index_select(-1, self.indices)


def action_indices(checkpoint):
    offsets = {}
    offset = 0
    for name in checkpoint['action_names']:
        offsets[name] = offset
        offset += checkpoint['action_dims'][name]
    return [offsets['gripper_q_des']]


def make_models(checkpoint, tokenizer, device='cpu', exploration_std=0.03):
    """Return an RSL-RL GRU actor with identical pretrained recurrent weights."""
    obs = TensorDict({'decoder': torch.zeros(1, tokenizer.n_embed + tokenizer.force_dim, device=device),
                      'critic': torch.zeros(1, tokenizer.n_embed + tokenizer.force_dim + 4, device=device)},
                     batch_size=[1], device=device)
    groups = {'actor': ['decoder'], 'critic': ['critic']}
    actor = RNNModel(obs, groups, 'actor', output_dim=1, hidden_dims=[tokenizer.rnn.hidden_size], rnn_type='gru',
                     rnn_hidden_dim=tokenizer.rnn.hidden_size,
                     distribution_cfg={'class_name': 'rsl_rl.modules.distribution:GaussianDistribution',
                                       'init_std': exploration_std, 'learn_std': False})
    actor.rnn.rnn.load_state_dict(tokenizer.rnn.state_dict())
    actor.mlp = SelectedDecoderHead(tokenizer.output, action_indices(checkpoint))
    critic = MLPModel(obs, groups, 'critic', output_dim=1, hidden_dims=[128, 128])
    return actor.to(device), critic.to(device), obs


def export_tokenizer(tokenizer, actor):
    """Copy trained GRU and full output head into an inference tokenizer."""
    tokenizer.rnn.load_state_dict(actor.rnn.rnn.state_dict())
    tokenizer.output.load_state_dict(actor.mlp.output.state_dict())
    return tokenizer


def train_episodes(actor, critic, episodes, *, device='cpu', learning_rate=3e-5,
                   epochs=4, clip_param=0.2, gamma=0.99, gae_lambda=0.95,
                   optimizer_state=None, sequence_length=32):
    """Run a PPO update on complete, pre-filtered episodes.

    Each stored transition is an RSL-RL Transition with a terminal flag on the
    final entry.  The single-environment layout concatenates variable-length
    episodes and lets RSL-RL split them on the actual terminal flags.
    """
    if not episodes:
        return None
    transitions = [item for episode in episodes for item in episode]
    if not transitions:
        raise ValueError('accepted episodes must contain transitions')
    for episode in episodes:
        if not episode or any(bool(t.dones.item()) for t in episode[:-1]) or not bool(episode[-1].dones.item()):
            raise ValueError('episodes must have exactly one final terminal transition')
    first = transitions[0]
    storage = RolloutStorage('rl', 1, len(transitions), first.observations,
                             tuple(first.actions.shape[1:]), device=device)
    for transition in transitions:
        storage.add_transition(transition)
    ppo = PPO(actor, critic, storage, num_learning_epochs=epochs, num_mini_batches=1,
              learning_rate=learning_rate, clip_param=clip_param, gamma=gamma,
              lam=gae_lambda, schedule='fixed', device=device)
    if optimizer_state is not None:
        ppo.optimizer.load_state_dict(optimizer_state)
    ppo.compute_returns(first.observations)
    # Split recurrent minibatches without changing terminal flags used for GAE.
    # Saved hidden states initialize each chunk; only the generator sees these
    # additional boundaries, never the return computation.
    if sequence_length < 1:
        raise ValueError('sequence_length must be positive')
    count = 0
    for i in range(len(transitions)):
        count += 1
        if bool(storage.dones[i].item()):
            count = 0
        elif count == sequence_length:
            storage.dones[i] = 1
            count = 0
    losses, statistics = ppo.update()
    return losses, statistics, ppo.optimizer.state_dict()
