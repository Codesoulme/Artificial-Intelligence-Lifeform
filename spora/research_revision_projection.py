"""Project symbolic revision bindings into low-rank neural associations."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .language_training import atomic_save
from .research_relation_chain import encode_associations
from .research_ttt_ntp import LowRankFastWeight


@dataclass(frozen=True)
class RevisionTensorProjection:
    role_bank: LowRankFastWeight
    holder_bank: LowRankFastWeight
    lender_bank: LowRankFastWeight
    labels: tuple[str, ...]
    vectors: torch.Tensor

    def __post_init__(self):
        if (len(self.labels) != len(self.vectors) or len(self.labels) != len(set(self.labels))
                or self.vectors.ndim != 2 or not bool(torch.isfinite(self.vectors).all())):
            raise ValueError('Invalid revision tensor codebook')

    def read_label(self, bank, query):
        query = F.normalize(query.float(), dim=-1)
        keys = bank.keys.to(query.device)
        values = bank.values.to(query.device)
        read = (query @ keys.T) @ values
        vectors = self.vectors.to(query.device)
        scores = F.normalize(read, dim=-1) @ F.normalize(vectors, dim=-1).T
        index = int(scores.argmax())
        return self.labels[index], float(scores[index])


def encode_phrase(embedding, tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f'No tokens in phrase {text!r}')
    vector = embedding[torch.tensor(ids, device=embedding.device)].float().mean(0)
    return F.normalize(vector, dim=-1)


def build_projection(embedding, tokenizer, roles, holders, lenders=None):
    lenders = lenders or {}
    labels = tuple(sorted(
        set(roles.values()) | set(holders.values()) | set(lenders.values())
    ))
    if not labels:
        raise ValueError('Revision projection needs at least one value')
    vectors = torch.stack([encode_phrase(embedding, tokenizer, label) for label in labels])
    label_index = {label: index for index, label in enumerate(labels)}
    empty = vectors.new_empty((0, vectors.shape[-1]))
    role_keys = (torch.stack([encode_phrase(embedding, tokenizer, key) for key in roles])
                 if roles else empty)
    role_targets = (torch.stack([vectors[label_index[value]] for value in roles.values()])
                    if roles else empty)
    holder_keys = (torch.stack([encode_phrase(embedding, tokenizer, key) for key in holders])
                   if holders else empty)
    holder_targets = (torch.stack([vectors[label_index[value]] for value in holders.values()])
                      if holders else empty)
    role_bank = encode_associations(role_keys, role_targets) if roles else LowRankFastWeight(empty, empty)
    holder_bank = (encode_associations(holder_keys, holder_targets)
                   if holders else LowRankFastWeight(empty, empty))
    lender_keys = (torch.stack([encode_phrase(embedding, tokenizer, key) for key in lenders])
                   if lenders else empty)
    lender_targets = (torch.stack([vectors[label_index[value]] for value in lenders.values()])
                      if lenders else empty)
    lender_bank = (encode_associations(lender_keys, lender_targets)
                   if lenders else LowRankFastWeight(empty, empty))
    return (
        RevisionTensorProjection(role_bank, holder_bank, lender_bank, labels, vectors),
        role_keys,
        holder_keys,
    )


def save_projection(projection, path):
    atomic_save({
        'role_keys': projection.role_bank.keys.cpu(),
        'role_values': projection.role_bank.values.cpu(),
        'holder_keys': projection.holder_bank.keys.cpu(),
        'holder_values': projection.holder_bank.values.cpu(),
        'lender_keys': projection.lender_bank.keys.cpu(),
        'lender_values': projection.lender_bank.values.cpu(),
        'labels': projection.labels,
        'vectors': projection.vectors.cpu(),
    }, path)


def load_projection(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    empty = payload['vectors'].new_empty((0, payload['vectors'].shape[-1]))
    return RevisionTensorProjection(
        LowRankFastWeight(payload['role_keys'], payload['role_values']),
        LowRankFastWeight(payload['holder_keys'], payload['holder_values']),
        LowRankFastWeight(
            payload.get('lender_keys', empty),
            payload.get('lender_values', empty),
        ),
        tuple(payload['labels']),
        payload['vectors'],
    )
