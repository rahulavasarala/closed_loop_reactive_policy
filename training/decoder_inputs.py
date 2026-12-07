"""Metadata and normalization for configurable low-dimensional decoder inputs."""
import numpy as np

from data_collection.data_recorder import LOW_DIMENSIONAL_MODALITIES


def values_for_key(values, key, width=None):
    if key not in values:
        raise ValueError(f'missing decoder input {key}')
    value = np.asarray(values[key], dtype=np.float32).reshape(-1)
    if value.size == 0 or (width is not None and value.size != width) or not np.isfinite(value).all():
        raise ValueError(f'decoder input {key} has invalid dimensions or non-finite values')
    return value


def episode_values(episode, key):
    if key not in episode.timeline:
        raise ValueError(f'{episode.name}: missing decoder input {key}')
    value = np.asarray(episode.timeline[key], dtype=np.float32)
    if value.ndim == 1:
        value = value[:, None]
    if value.ndim != 2 or value.shape[0] != episode.length or value.shape[1] == 0 or not np.isfinite(value).all():
        raise ValueError(f'{episode.name}: decoder input {key} has invalid dimensions or non-finite values')
    return value


def build_decoder_schema(keys, training_episodes, episodes, schema=None):
    keys = list(keys)
    if not keys or len(keys) != len(set(keys)) or any(k not in LOW_DIMENSIONAL_MODALITIES for k in keys):
        raise ValueError('decoder_input_keys must contain unique recorded low-dimensional keys')
    fields = []
    for key in keys:
        training = [episode_values(episode, key) for episode in training_episodes]
        width = training[0].shape[1]
        if any(x.shape[1] != width for x in training):
            raise ValueError(f'decoder input {key} dimensions differ between episodes')
        if any(episode_values(episode, key).shape[1] != width for episode in episodes):
            raise ValueError(f'decoder input {key} dimensions differ between episodes')
        data = np.concatenate(training, axis=0)
        lo, hi = data.min(axis=0), data.max(axis=0)
        fields.append({'key': key, 'dim': width, 'min': lo, 'span': np.where(hi - lo < 1e-8, 1., hi - lo)})
    if schema is not None:
        if not same_decoder_schema(fields, schema):
            raise ValueError('decoder input schema or normalization differs from training split')
        return schema
    return fields


def same_decoder_schema(a, b):
    return len(a) == len(b) and all(
        x['key'] == y['key'] and x['dim'] == y['dim']
        and np.array_equal(x['min'], y['min']) and np.array_equal(x['span'], y['span'])
        for x, y in zip(a, b))


def validate_decoder_schema(schema, keys):
    if not isinstance(schema, list) or not schema or [f.get('key') for f in schema] != list(keys):
        raise ValueError('invalid checkpoint decoder input schema')
    if len(keys) != len(set(keys)) or any(key not in LOW_DIMENSIONAL_MODALITIES for key in keys):
        raise ValueError('invalid checkpoint decoder input keys')
    for field in schema:
        width = field.get('dim')
        lo, span = np.asarray(field.get('min')), np.asarray(field.get('span'))
        if not isinstance(width, int) or width < 1 or lo.shape != (width,) or span.shape != (width,) or not np.isfinite(lo).all() or not np.isfinite(span).all() or np.any(span <= 0):
            raise ValueError('invalid checkpoint decoder input dimensions or normalization')


def normalize_decoder_state(state, schema):
    parts = [(values_for_key(state, field['key'], field['dim']) - field['min']) / field['span'] for field in schema]
    return np.concatenate(parts).astype(np.float32)
