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
    location_bank: LowRankFastWeight
    location_origin_bank: LowRankFastWeight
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


@dataclass(frozen=True)
class LabelAssociation:
    bank: LowRankFastWeight
    labels: tuple[str, ...]
    vectors: torch.Tensor

    def __post_init__(self):
        if (not self.labels or len(self.labels) != len(self.vectors)
                or len(self.labels) != len(set(self.labels)) or self.vectors.ndim != 2
                or not bool(torch.isfinite(self.vectors).all())):
            raise ValueError('Invalid label association')

    def read_label(self, query):
        query = F.normalize(query.float(), dim=-1)
        keys = self.bank.keys.to(query.device)
        values = self.bank.values.to(query.device)
        read = (query @ keys.T) @ values
        vectors = self.vectors.to(query.device)
        scores = F.normalize(read, dim=-1) @ F.normalize(vectors, dim=-1).T
        index = int(scores.argmax())
        return self.labels[index], float(scores[index])


@dataclass(frozen=True)
class RevisionProvenanceProjection:
    source: LabelAssociation
    temporal: LabelAssociation


def encode_phrase(embedding, tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f'No tokens in phrase {text!r}')
    vector = embedding[torch.tensor(ids, device=embedding.device)].float().mean(0)
    return F.normalize(vector, dim=-1)


def build_projection(embedding, tokenizer, roles, holders, lenders=None,
                     locations=None, location_origins=None):
    lenders = lenders or {}
    locations = locations or {}
    location_origins = location_origins or {}
    labels = tuple(sorted(
        set(roles.values()) | set(holders.values()) | set(lenders.values())
        | set(locations.values()) | set(location_origins.values())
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
    location_keys = (
        torch.stack([encode_phrase(embedding, tokenizer, key) for key in locations])
        if locations else empty
    )
    location_targets = (
        torch.stack([vectors[label_index[value]] for value in locations.values()])
        if locations else empty
    )
    location_bank = (
        encode_associations(location_keys, location_targets)
        if locations else LowRankFastWeight(empty, empty)
    )
    origin_keys = (
        torch.stack([encode_phrase(embedding, tokenizer, key) for key in location_origins])
        if location_origins else empty
    )
    origin_targets = (
        torch.stack([vectors[label_index[value]] for value in location_origins.values()])
        if location_origins else empty
    )
    location_origin_bank = (
        encode_associations(origin_keys, origin_targets)
        if location_origins else LowRankFastWeight(empty, empty)
    )
    return (
        RevisionTensorProjection(
            role_bank,
            holder_bank,
            lender_bank,
            location_bank,
            location_origin_bank,
            labels,
            vectors,
        ),
        role_keys,
        holder_keys,
    )


def build_label_association(embedding, tokenizer, mapping):
    if not mapping:
        raise ValueError('Label association needs at least one binding')
    labels = tuple(sorted(set(mapping.values())))
    vectors = torch.stack([encode_phrase(embedding, tokenizer, label) for label in labels])
    label_index = {label: index for index, label in enumerate(labels)}
    keys = torch.stack([encode_phrase(embedding, tokenizer, key) for key in mapping])
    targets = torch.stack([vectors[label_index[value]] for value in mapping.values()])
    return LabelAssociation(encode_associations(keys, targets), labels, vectors)


def build_provenance_projection(embedding, tokenizer, sources, timestamps):
    if not sources or not timestamps or set(sources) != set(timestamps):
        raise ValueError('Provenance projection needs paired source and time bindings')
    return RevisionProvenanceProjection(
        build_label_association(embedding, tokenizer, sources),
        build_label_association(embedding, tokenizer, timestamps),
    )


def save_projection(projection, path):
    atomic_save({
        'role_keys': projection.role_bank.keys.cpu(),
        'role_values': projection.role_bank.values.cpu(),
        'holder_keys': projection.holder_bank.keys.cpu(),
        'holder_values': projection.holder_bank.values.cpu(),
        'lender_keys': projection.lender_bank.keys.cpu(),
        'lender_values': projection.lender_bank.values.cpu(),
        'location_keys': projection.location_bank.keys.cpu(),
        'location_values': projection.location_bank.values.cpu(),
        'location_origin_keys': projection.location_origin_bank.keys.cpu(),
        'location_origin_values': projection.location_origin_bank.values.cpu(),
        'labels': projection.labels,
        'vectors': projection.vectors.cpu(),
    }, path)


def save_provenance_projection(projection, path):
    atomic_save({
        'source_keys': projection.source.bank.keys.cpu(),
        'source_values': projection.source.bank.values.cpu(),
        'source_labels': projection.source.labels,
        'source_vectors': projection.source.vectors.cpu(),
        'time_keys': projection.temporal.bank.keys.cpu(),
        'time_values': projection.temporal.bank.values.cpu(),
        'time_labels': projection.temporal.labels,
        'time_vectors': projection.temporal.vectors.cpu(),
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
        LowRankFastWeight(
            payload.get('location_keys', empty),
            payload.get('location_values', empty),
        ),
        LowRankFastWeight(
            payload.get('location_origin_keys', empty),
            payload.get('location_origin_values', empty),
        ),
        tuple(payload['labels']),
        payload['vectors'],
    )


def load_provenance_projection(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    return RevisionProvenanceProjection(
        LabelAssociation(
            LowRankFastWeight(payload['source_keys'], payload['source_values']),
            tuple(payload['source_labels']),
            payload['source_vectors'],
        ),
        LabelAssociation(
            LowRankFastWeight(payload['time_keys'], payload['time_values']),
            tuple(payload['time_labels']),
            payload['time_vectors'],
        ),
    )
