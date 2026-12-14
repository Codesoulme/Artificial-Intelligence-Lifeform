"""Structured identity/fact lanes for experimental continuous text memory.

The lane lengths are explicit metadata owned by the memory record. They are
not inferred from a question or silently recovered from a language model.
This module is a serialization primitive; it does not route natural language
or decide whether a fact is true.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


MAX_RECORD_CHUNKS = 16


def _packet_shape(config, length):
    capacity = config['fact_slots'] - (config.get('eos_token_id') is not None)
    if capacity < 1 or type(length) is not int or not 1 <= length <= capacity * MAX_RECORD_CHUNKS:
        raise ValueError('Invalid structured fact length')
    count = (length + capacity - 1) // capacity
    width = config['memory_width']
    return (width,) if count == 1 else (count, width)


@dataclass
class StructuredTextRecord:
    packet: torch.Tensor
    metadata: dict
    revision: int


class StructuredTextMemoryState:
    """Persisted structured records accompanying a GrowingState snapshot."""

    FORMAT = 'spora-structured-text-state-v1'
    RELATIONAL_FORMAT = 'spora-structured-text-state-v2'
    VERSIONED_FORMAT = 'spora-structured-text-state-v3'
    CHUNKED_FORMAT = 'spora-structured-text-state-v4'

    def __init__(self, codec_config, records=None, revision=0, relations=None, history=None):
        self.codec_config = dict(codec_config)
        self.records = {} if records is None else dict(records)
        self.revision = revision
        self.relations = {} if relations is None else dict(relations)
        self.history = {} if history is None else dict(history)

    @staticmethod
    def tensor_name(key):
        return f'structured_text/{key}'

    def validate(self, memory_width, key_count=None):
        if not isinstance(self.codec_config, dict) or self.codec_config.get('memory_width') != memory_width:
            raise ValueError('Structured text codec width does not match the individual')
        identity_slots = self.codec_config.get('identity_slots')
        fact_slots = self.codec_config.get('fact_slots')
        if (type(identity_slots) is not int or type(fact_slots) is not int
                or identity_slots < 1 or fact_slots < 1):
            raise ValueError('Invalid structured text lane configuration')
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError('Invalid structured text revision')
        if not isinstance(self.records, dict):
            raise ValueError('Structured text records must be a mapping')
        if not isinstance(self.relations, dict):
            raise ValueError('Structured text relations must be a mapping')
        slots = set()
        for pair, slot in self.relations.items():
            if (not isinstance(pair, tuple) or len(pair) != 2
                    or type(pair[0]) is not int or pair[0] < 0
                    or (key_count is not None and pair[0] >= key_count)
                    or not isinstance(pair[1], str) or not pair[1].strip()
                    or pair[1] != pair[1].strip() or len(pair[1]) > 128
                    or type(slot) is not int or slot not in self.records or slot in slots):
                raise ValueError('Invalid structured text relation binding')
            slots.add(slot)
        for key, record in self.records.items():
            if type(key) is not int or key < 0 or (key_count is not None and key >= key_count):
                raise ValueError('Invalid structured text record key')
            if (not isinstance(record, StructuredTextRecord)
                    or type(record.revision) is not int or record.revision < 1
                    or not isinstance(record.metadata, dict)
                    or set(record.metadata) != {'identity_length', 'fact_length'}
                    or type(record.metadata['identity_length']) is not int
                    or type(record.metadata['fact_length']) is not int
                    or not 1 <= record.metadata['identity_length'] <= identity_slots
                    or record.metadata['fact_length'] < 1):
                raise ValueError('Invalid structured text record metadata')
            shape = _packet_shape(self.codec_config, record.metadata['fact_length'])
            if (not isinstance(record.packet, torch.Tensor) or record.packet.shape != shape
                    or record.packet.dtype != torch.float32 or not bool(torch.isfinite(record.packet).all())):
                raise ValueError('Invalid structured text record packet')
            if record.revision > self.revision:
                raise ValueError('Structured text record revision is ahead of state')
        if not isinstance(self.history, dict):
            raise ValueError('Invalid structured relation history')
        for pair, earlier in self.history.items():
            if pair not in self.relations or not isinstance(earlier, tuple) or not earlier:
                raise ValueError('Structured history requires a current relation')
            last = 0
            current_revision = self.records[self.relations[pair]].revision
            for slot in earlier:
                if type(slot) is not int or slot in slots or slot not in self.records:
                    raise ValueError('Invalid structured history slot')
                revision = self.records[slot].revision
                if not last < revision < current_revision:
                    raise ValueError('Structured history revisions must increase before the current value')
                slots.add(slot)
                last = revision

    def put(self, key, packet, metadata, memory_width, key_count=None):
        if key in self.relations.values() or any(key in slots for slots in self.history.values()):
            raise ValueError('Relation-bound records require a relation write')
        return self._put(key, packet, metadata, memory_width, key_count, self.relations, self.history)

    def _put(self, key, packet, metadata, memory_width, key_count, relations, history):
        if type(key) is not int or key < 0 or (key_count is not None and key >= key_count):
            raise ValueError('Invalid structured text record key')
        if not isinstance(packet, torch.Tensor) or packet.ndim not in (1, 2) or packet.shape[-1] != memory_width:
            raise ValueError('Structured text packet has the wrong shape')
        records = {index: StructuredTextRecord(value.packet.detach().clone(),
                                                dict(value.metadata), value.revision)
                   for index, value in self.records.items()}
        next_revision = self.revision + 1
        records[key] = StructuredTextRecord(packet.detach().clone().float(), dict(metadata), next_revision)
        result = StructuredTextMemoryState(self.codec_config, records, next_revision, relations, history)
        result.validate(memory_width, key_count)
        return result

    def put_relation(self, entity, relation, packet, metadata, memory_width, key_count, *,
                     replace_existing=False, retain_previous=False):
        """Write a relation and optionally start retaining its prior revisions."""
        self.validate(memory_width, key_count)
        if (type(entity) is not int or type(key_count) is not int or key_count < 1
                or not 0 <= entity < key_count or not isinstance(relation, str)
                or not relation.strip() or relation != relation.strip() or len(relation) > 128
                or type(replace_existing) is not bool or type(retain_previous) is not bool):
            raise ValueError('Invalid entity, relation, or replacement intent')
        pair = (entity, relation)
        relations = dict(self.relations)
        history = dict(self.history)
        if pair in relations:
            if not replace_existing:
                raise ValueError('Relation already exists; explicit replacement required')
            slot = relations[pair]
            if retain_previous or pair in history:
                history[pair] = (*history.get(pair, ()), slot)
                slot = None
        else:
            slot = None
        if slot is None:
            slot = next((i for i in range(key_count) if i not in self.records), None)
            if slot is None:
                raise ValueError('Structured text record capacity exhausted')
            relations[pair] = slot
        return self._put(slot, packet, metadata, memory_width, key_count, relations, history)

    def relation_slot(self, entity, relation, as_of_revision=None):
        current = self.relations.get((entity, relation))
        if current is None or as_of_revision is None:
            return current
        for slot in (current, *reversed(self.history.get((entity, relation), ()))):
            if self.records[slot].revision <= as_of_revision:
                return slot
        return None

    def schema(self):
        self.validate(self.codec_config['memory_width'])
        schema = {
            'format': self.VERSIONED_FORMAT if self.history else self.RELATIONAL_FORMAT if self.relations else self.FORMAT,
            'codec': dict(self.codec_config),
            'revision': self.revision,
            'records': [
                {'key': key, 'metadata': dict(record.metadata), 'revision': record.revision}
                for key, record in sorted(self.records.items())
            ],
        }
        if self.relations:
            schema['relations'] = [
                {'entity': entity, 'relation': relation, 'slot': slot}
                for (entity, relation), slot in sorted(self.relations.items())
            ]
        if self.history:
            schema['history'] = [{'entity': entity, 'relation': relation, 'slots': list(slots)}
                                 for (entity, relation), slots in sorted(self.history.items())]
        if any(record.packet.ndim == 2 for record in self.records.values()):
            schema['format'] = self.CHUNKED_FORMAT
        return schema

    @classmethod
    def from_schema(cls, schema, tensors, device='cpu'):
        if (not isinstance(schema, dict) or schema.get('format') not in (cls.FORMAT, cls.RELATIONAL_FORMAT, cls.VERSIONED_FORMAT, cls.CHUNKED_FORMAT)
                or not isinstance(schema.get('codec'), dict)
                or not isinstance(schema.get('records'), list)):
            raise ValueError('Invalid structured text state schema')
        records = {}
        for row in schema['records']:
            if (not isinstance(row, dict) or set(row) != {'key', 'metadata', 'revision'}
                    or type(row['key']) is not int or row['key'] in records):
                raise ValueError('Invalid structured text record schema')
            name = cls.tensor_name(row['key'])
            if name not in tensors:
                raise ValueError('Missing structured text record tensor')
            records[row['key']] = StructuredTextRecord(
                tensors[name].to(device), dict(row['metadata']), row['revision'])
        relations = {}
        chunked = schema['format'] == cls.CHUNKED_FORMAT
        if chunked != any(record.packet.ndim == 2 for record in records.values()):
            raise ValueError('Structured packet format mismatch')
        if schema['format'] in (cls.RELATIONAL_FORMAT, cls.VERSIONED_FORMAT) or (chunked and 'relations' in schema):
            if not isinstance(schema.get('relations'), list) or not schema['relations']:
                raise ValueError('Invalid structured text relations schema')
            for row in schema['relations']:
                if (not isinstance(row, dict) or set(row) != {'entity', 'relation', 'slot'}
                        or type(row['entity']) is not int or not isinstance(row['relation'], str)):
                    raise ValueError('Invalid structured text relation schema')
                pair = (row['entity'], row['relation'])
                if pair in relations:
                    raise ValueError('Duplicate structured text relation')
                relations[pair] = row['slot']
        elif 'relations' in schema:
            raise ValueError('Unexpected relations in legacy schema')
        history = {}
        if schema['format'] == cls.VERSIONED_FORMAT or (chunked and 'history' in schema):
            if not isinstance(schema.get('history'), list) or not schema['history']:
                raise ValueError('Missing structured relation history')
            for row in schema['history']:
                if (not isinstance(row, dict) or set(row) != {'entity', 'relation', 'slots'}
                        or type(row['entity']) is not int or not isinstance(row['relation'], str)
                        or not isinstance(row['slots'], list)):
                    raise ValueError('Invalid structured history schema')
                pair = (row['entity'], row['relation'])
                if pair in history:
                    raise ValueError('Duplicate structured relation history')
                history[pair] = tuple(row['slots'])
        elif 'history' in schema:
            raise ValueError('Unexpected history in legacy schema')
        result = cls(schema['codec'], records, schema.get('revision'), relations, history)
        result.validate(schema['codec'].get('memory_width'))
        return result


class StructuredTextMemoryCodec(nn.Module):
    """Pack identity and fact token sequences into separate fixed slot lanes."""

    def __init__(self, embedding, *, memory_width=None, identity_slots=3,
                 fact_slots=5, identity_slot_width=None, fact_slot_width=None,
                 seed=29071, eos_token_id=None):
        super().__init__()
        if (not isinstance(embedding, torch.Tensor) or embedding.ndim != 2
                or not embedding.is_floating_point() or min(embedding.shape) < 2):
            raise ValueError('A floating vocabulary embedding matrix is required')
        if (type(identity_slots) is not int or type(fact_slots) is not int
                or identity_slots < 1 or fact_slots < 1):
            raise ValueError('Lane slot counts must be positive integers')
        target_width = embedding.shape[1] if memory_width is None else memory_width
        if type(target_width) is not int or target_width < 2:
            raise ValueError('Memory width must be a positive integer')
        if identity_slot_width is None and fact_slot_width is None:
            if target_width % (identity_slots + fact_slots) != 0:
                raise ValueError('Memory width must divide into usable lane slots')
            identity_slot_width = fact_slot_width = target_width // (identity_slots + fact_slots)
        elif (type(identity_slot_width) is not int or type(fact_slot_width) is not int
              or identity_slot_width < 2 or fact_slot_width < 2
              or identity_slots * identity_slot_width + fact_slots * fact_slot_width != target_width):
            raise ValueError('Lane widths must exactly cover memory width')
        if type(seed) is not int:
            raise ValueError('Seed must be an integer')
        if (eos_token_id is not None
                and (type(eos_token_id) is not int or not 0 <= eos_token_id < embedding.shape[0])):
            raise ValueError('EOS token id is outside the vocabulary')
        self.vocab_size, self.embedding_width = embedding.shape
        self.memory_width = target_width
        self.identity_slots = identity_slots
        self.fact_slots = fact_slots
        self.total_slots = identity_slots + fact_slots
        self.identity_slot_width = identity_slot_width
        self.fact_slot_width = fact_slot_width
        self.slot_width = identity_slot_width if identity_slot_width == fact_slot_width else None
        self.seed = seed
        self.eos_token_id = eos_token_id
        generator = torch.Generator(device='cpu').manual_seed(seed)
        identity_projection = torch.randn((embedding.shape[1], identity_slot_width),
                                          generator=generator, dtype=torch.float32,
                                          device='cpu').to(embedding.device)
        fact_projection = torch.randn((embedding.shape[1], fact_slot_width),
                                      generator=generator, dtype=torch.float32,
                                      device='cpu').to(embedding.device)
        self.register_buffer('identity_projection', identity_projection)
        self.register_buffer('fact_projection', fact_projection)
        with torch.no_grad():
            identity_codes, fact_codes = [], []
            for chunk in embedding.split(4096):
                values = chunk.float()
                identity_codes.append(F.normalize(values @ identity_projection, dim=-1))
                fact_codes.append(F.normalize(values @ fact_projection, dim=-1))
            identity_codebook, fact_codebook = torch.cat(identity_codes), torch.cat(fact_codes)
        if not bool(torch.isfinite(identity_codebook).all() and torch.isfinite(fact_codebook).all()):
            raise ValueError('Projected vocabulary contains non-finite values')
        self.register_buffer('identity_codebook', identity_codebook)
        self.register_buffer('fact_codebook', fact_codebook)

    def _ids(self, ids, lane, *, allow_empty=False):
        if isinstance(ids, torch.Tensor):
            if ids.ndim != 1 or ids.dtype != torch.long:
                raise ValueError(f'{lane} token ids must be a one-dimensional long tensor')
            values = ids.detach().cpu().tolist()
        elif isinstance(ids, (list, tuple)):
            values = list(ids)
        else:
            raise ValueError(f'{lane} token ids must be a sequence')
        if not values and not allow_empty:
            raise ValueError(f'{lane} token ids must not be empty')
        if any(type(value) is not int or value < 0 or value >= self.vocab_size for value in values):
            raise ValueError(f'{lane} token id is outside the vocabulary')
        if self.eos_token_id is not None and self.eos_token_id in values:
            raise ValueError(f'{lane} input must not contain the EOS token')
        return values

    def _pack_lane(self, ids, slots, slot_width, codebook, lane):
        values = self._ids(ids, lane)
        sequence = values if self.eos_token_id is None else values + [self.eos_token_id]
        if len(sequence) > slots:
            raise ValueError(f'{lane} token sequence exceeds its lane capacity')
        lane_code = codebook.new_zeros((slots, slot_width))
        lane_code[:len(sequence)] = codebook.index_select(
            0, torch.tensor(sequence, dtype=torch.long, device=codebook.device))
        return lane_code.reshape(-1), len(values)

    def encode(self, identity_ids, fact_ids):
        """Return a full memory vector and its boundary metadata."""
        identity, identity_length = self._pack_lane(
            identity_ids, self.identity_slots, self.identity_slot_width,
            self.identity_codebook, 'Identity')
        fact, fact_length = self._pack_lane(
            fact_ids, self.fact_slots, self.fact_slot_width,
            self.fact_codebook, 'Fact')
        return torch.cat((identity, fact)), {
            'identity_length': identity_length,
            'fact_length': fact_length,
        }

    def encode_record(self, identity_ids, fact_ids):
        from .research_chunked_text import encode_chunks

        chunks = encode_chunks(self, identity_ids, fact_ids, max_chunks=MAX_RECORD_CHUNKS)
        if len(chunks) == 1:
            return chunks[0].packet, chunks[0].metadata
        packet = torch.stack([chunk.packet for chunk in chunks])
        return packet, {'identity_length': len(identity_ids), 'fact_length': len(fact_ids)}

    def fact_content(self, packet, metadata):
        """Compare only ordered content vectors, excluding identity, padding and per-block EOS."""
        length = metadata['fact_length']
        if packet.shape != _packet_shape(self.config_dict(), length):
            raise ValueError('Incomplete structured record')
        start = self.identity_slots * self.identity_slot_width
        capacity = self.fact_slots - (self.eos_token_id is not None)
        lanes = packet[..., start:].reshape(-1, self.fact_slots, self.fact_slot_width)
        return lanes[:, :capacity].reshape(-1, self.fact_slot_width)[:length].flatten()

    def decode_record(self, packet, metadata):
        from .research_chunked_text import TextChunk, decode_chunks

        length = metadata['fact_length']
        if packet.shape != _packet_shape(self.config_dict(), length):
            raise ValueError('Incomplete structured record')
        if packet.ndim == 1:
            return self.decode(packet, metadata)
        capacity = self.fact_slots - (self.eos_token_id is not None)
        chunks = [TextChunk(i, len(packet), part, {
            'identity_length': metadata['identity_length'],
            'fact_length': min(capacity, length - i * capacity),
        }) for i, part in enumerate(packet)]
        decoded = decode_chunks(self, chunks, max_chunks=MAX_RECORD_CHUNKS)
        return {'identity': {'token_ids': decoded['identity_ids']},
                'fact': {'token_ids': decoded['fact_ids']}, 'metadata': dict(metadata)}

    def _metadata(self, metadata):
        if not isinstance(metadata, dict):
            raise ValueError('Lane boundary metadata is required')
        values = {}
        for name, capacity in (('identity_length', self.identity_slots),
                               ('fact_length', self.fact_slots)):
            value = metadata.get(name)
            if type(value) is not int or not 1 <= value <= capacity:
                raise ValueError(f'Invalid {name}')
            values[name] = value
        return values

    @torch.no_grad()
    def fact_scores(self, code, metadata):
        """Return vocabulary similarities for the recorded fact and EOS positions."""
        if (not isinstance(code, torch.Tensor) or code.ndim != 1 or code.numel() != self.memory_width
                or not code.is_floating_point() or not bool(torch.isfinite(code).all())):
            raise ValueError('Code has the wrong finite floating shape')
        length = self._metadata(metadata)['fact_length'] + (self.eos_token_id is not None)
        if length > self.fact_slots:
            raise ValueError('Fact boundary exceeds its lane capacity')
        offset = self.identity_slots * self.identity_slot_width
        lane = code[offset:].to(self.fact_codebook).reshape(self.fact_slots, self.fact_slot_width)[:length]
        return F.normalize(lane, dim=-1) @ self.fact_codebook.T

    @torch.no_grad()
    def decode(self, code, metadata):
        """Decode both lanes using persisted boundary metadata."""
        if (not isinstance(code, torch.Tensor) or code.ndim != 1
                or code.numel() != self.memory_width or not code.is_floating_point()
                or not bool(torch.isfinite(code).all())):
            raise ValueError('Code has the wrong finite floating shape')
        bounds = self._metadata(metadata)
        vector = code.to(self.identity_codebook.device)
        results = {}
        start = 0
        for name, slots, slot_width, codebook, length in (
                ('identity', self.identity_slots, self.identity_slot_width,
                 self.identity_codebook, bounds['identity_length']),
                ('fact', self.fact_slots, self.fact_slot_width,
                 self.fact_codebook, bounds['fact_length'])):
            expected_slots = length + (1 if self.eos_token_id is not None else 0)
            tokens, margins = [], []
            lane_start = start
            for slot in range(expected_slots):
                lane_vector = vector[lane_start + slot * slot_width:
                                     lane_start + (slot + 1) * slot_width]
                scores = codebook @ F.normalize(lane_vector, dim=0)
                top = scores.topk(2)
                tokens.append(int(top.indices[0]))
                margins.append(float(top.values[0] - top.values[1]))
            if self.eos_token_id is not None and tokens[-1] != self.eos_token_id:
                raise ValueError(f'{name} lane did not terminate at EOS')
            results[name] = {'token_ids': tokens[:-1] if self.eos_token_id is not None else tokens,
                             'margins': margins}
            start += slots * slot_width
        return {**results, 'metadata': bounds}

    def config_dict(self):
        return {
            'vocab_size': self.vocab_size,
            'embedding_width': self.embedding_width,
            'memory_width': self.memory_width,
            'identity_slots': self.identity_slots,
            'fact_slots': self.fact_slots,
            'total_slots': self.total_slots,
            'slot_width': self.slot_width,
            'identity_slot_width': self.identity_slot_width,
            'fact_slot_width': self.fact_slot_width,
            'seed': self.seed,
            'eos_token_id': self.eos_token_id,
        }

    @classmethod
    def from_config(cls, embedding, config):
        """Rebuild a codec from its persisted, versioned configuration."""
        if not isinstance(config, dict):
            raise ValueError('Structured text codec configuration must be a mapping')
        required = ('memory_width', 'identity_slots', 'fact_slots',
                    'identity_slot_width', 'fact_slot_width')
        if any(name not in config for name in required):
            raise ValueError('Structured text codec configuration is incomplete')
        return cls(
            embedding,
            memory_width=config['memory_width'],
            identity_slots=config['identity_slots'],
            fact_slots=config['fact_slots'],
            identity_slot_width=config['identity_slot_width'],
            fact_slot_width=config['fact_slot_width'],
            seed=config.get('seed', 29071),
            eos_token_id=config.get('eos_token_id'),
        )


class StructuredTextWriteGate:
    """Score novelty and optional query relevance before a text-lane write."""

    def __init__(self, embedding, minimum_strength=0.35):
        if (not isinstance(embedding, torch.Tensor) or embedding.ndim != 2
                or not embedding.is_floating_point() or min(embedding.shape) < 2):
            raise ValueError('A floating vocabulary embedding matrix is required')
        if (isinstance(minimum_strength, bool) or not isinstance(minimum_strength, (int, float))
                or not math.isfinite(minimum_strength) or not 0 <= minimum_strength <= 1):
            raise ValueError('Minimum write strength must be finite and in [0, 1]')
        self.embedding = embedding.detach().float()
        self.minimum_strength = float(minimum_strength)

    def _mean_embedding(self, token_ids):
        if (not isinstance(token_ids, (list, tuple)) or not token_ids
                or any(type(token) is not int or not 0 <= token < self.embedding.shape[0]
                       for token in token_ids)):
            raise ValueError('Token ids must be a nonempty vocabulary sequence')
        vector = self.embedding.index_select(0, torch.tensor(token_ids, dtype=torch.long,
                                                             device=self.embedding.device)).mean(0)
        return F.normalize(vector, dim=0)

    def evaluate(self, candidate_packet, previous_packet, observation_ids, query_ids=None):
        if (not isinstance(candidate_packet, torch.Tensor) or candidate_packet.ndim != 1
                or candidate_packet.numel() < 2 or not candidate_packet.is_floating_point()
                or not bool(torch.isfinite(candidate_packet).all())):
            raise ValueError('Candidate packet must be finite and one-dimensional')
        if previous_packet is not None:
            if (not isinstance(previous_packet, torch.Tensor)
                    or previous_packet.shape != candidate_packet.shape
                    or not previous_packet.is_floating_point()
                    or not bool(torch.isfinite(previous_packet).all())):
                raise ValueError('Previous packet must match the candidate packet')
            novelty = float(1 - F.cosine_similarity(
                candidate_packet.float().unsqueeze(0), previous_packet.float().unsqueeze(0)).item())
        else:
            novelty = 1.0
        novelty = max(0.0, min(1.0, novelty))
        if query_ids is None:
            relevance = 1.0
        else:
            relevance = float((1 + F.cosine_similarity(
                self._mean_embedding(observation_ids).unsqueeze(0),
                self._mean_embedding(query_ids).unsqueeze(0)).item()) / 2)
            relevance = max(0.0, min(1.0, relevance))
        strength = max(0.0, min(1.0, novelty * relevance))
        return {
            'novelty': novelty,
            'query_relevance': relevance,
            'write_strength': strength,
            'write': strength >= self.minimum_strength,
            'minimum_strength': self.minimum_strength,
        }
