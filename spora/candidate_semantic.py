"""Frozen semantic candidate representations and prototype preference direction."""

import torch
from torch.nn import functional as F


def answer_mean_embedding(hidden, prompt_length, answer_length):
    if (
        not isinstance(hidden, torch.Tensor)
        or hidden.ndim != 2
        or type(prompt_length) is not int
        or type(answer_length) is not int
        or prompt_length < 1
        or answer_length < 1
        or prompt_length + answer_length > hidden.shape[0]
    ):
        raise ValueError('Answer embedding boundaries are invalid')
    answer = hidden[
        prompt_length:prompt_length + answer_length
    ].float()
    return F.normalize(answer.mean(0), dim=-1)


def prototype_direction(chosen, rejected):
    if (
        not isinstance(chosen, torch.Tensor)
        or not isinstance(rejected, torch.Tensor)
        or chosen.shape != rejected.shape
        or chosen.ndim != 2
        or chosen.shape[0] != rejected.shape[0]
        or chosen.shape[0] < 1
    ):
        raise ValueError('Prototype preference embeddings are invalid')
    difference = (
        F.normalize(chosen.float(), dim=-1)
        - F.normalize(rejected.float(), dim=-1)
    ).mean(0)
    return F.normalize(difference, dim=-1)


def direction_scores(direction, candidates):
    if (
        not isinstance(direction, torch.Tensor)
        or direction.ndim != 1
        or not isinstance(candidates, torch.Tensor)
        or candidates.ndim != 2
        or candidates.shape[1] != direction.numel()
    ):
        raise ValueError('Semantic preference score shapes are invalid')
    return F.normalize(candidates.float(), dim=-1) @ F.normalize(
        direction.float(),
        dim=-1,
    )
