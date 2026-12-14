"""Structured provenance packet storage and exact retrieval."""

from hashlib import sha256
import json
from pathlib import Path

import torch

from spora.provenance import FACTS, select_provenance_facts
from spora.structured_text_memory import StructuredTextMemoryCodec


class ProvenanceMemory:
    """Encode source facts into SPORA structured packets and read them back."""

    FORMAT = 'spora-provenance-memory-v1'

    def __init__(self, embedding, tokenizer, packets=None):
        self.tokenizer = tokenizer
        self.codec = StructuredTextMemoryCodec(
            embedding,
            memory_width=3 * 15 + 64 * 9,
            identity_slots=3,
            fact_slots=64,
            identity_slot_width=15,
            fact_slot_width=9,
            eos_token_id=tokenizer.eos_token_id,
        )
        if packets is None:
            identity = tokenizer.encode(
                'spora',
                add_special_tokens=False,
            )[:1]
            self.packets = {}
            for fact in FACTS:
                token_ids = tokenizer.encode(
                    fact['text'],
                    add_special_tokens=False,
                )
                packet, metadata = self.codec.encode(identity, token_ids)
                self.packets[fact['id']] = {
                    'packet': packet.detach().cpu(),
                    'metadata': dict(metadata),
                    'token_ids': tuple(token_ids),
                }
        else:
            self.packets = dict(packets)

    @classmethod
    def from_model(cls, model, tokenizer):
        embedding = model.get_input_embeddings().weight.detach()
        return cls(embedding, tokenizer)

    @staticmethod
    def source_sha256():
        encoded = json.dumps(
            FACTS,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
        return sha256(encoded).hexdigest()

    @staticmethod
    def packet_sha256(record):
        if (
            not isinstance(record, dict)
            or not isinstance(record.get('packet'), torch.Tensor)
            or not isinstance(record.get('metadata'), dict)
            or not isinstance(record.get('token_ids'), tuple)
        ):
            raise ValueError('Provenance packet record is invalid')
        digest = sha256()
        digest.update(
            record['packet'].detach().cpu().contiguous().numpy().tobytes()
        )
        digest.update(json.dumps(
            record['metadata'],
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8'))
        digest.update(json.dumps(
            list(record['token_ids']),
            separators=(',', ':'),
        ).encode('utf-8'))
        return digest.hexdigest()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'format': self.FORMAT,
            'codec': self.codec.config_dict(),
            'packets': self.packets,
            'source_sha256': self.source_sha256(),
            'packet_sha256': {
                fact_id: self.packet_sha256(record)
                for fact_id, record in self.packets.items()
            },
        }, path)

    @classmethod
    def load(cls, path, embedding, tokenizer):
        payload = torch.load(
            Path(path),
            map_location='cpu',
            weights_only=True,
        )
        if (
            not isinstance(payload, dict)
            or payload.get('format') != cls.FORMAT
        ):
            raise ValueError('Unsupported provenance memory format')
        if payload.get('source_sha256') != cls.source_sha256():
            raise ValueError('Provenance source facts changed')
        expected_digests = payload.get('packet_sha256')
        packets = payload.get('packets')
        if not isinstance(expected_digests, dict) or not isinstance(packets, dict):
            raise ValueError('Provenance packet digests are missing')
        if set(expected_digests) != set(packets):
            raise ValueError('Provenance packet digest inventory mismatch')
        for fact_id, record in packets.items():
            if cls.packet_sha256(record) != expected_digests[fact_id]:
                raise ValueError('Provenance packet digest mismatch')
        codec = StructuredTextMemoryCodec.from_config(
            embedding,
            payload['codec'],
        )
        memory = cls(
            embedding,
            tokenizer,
            packets=packets,
        )
        memory.codec = codec
        return memory

    def read(self, fact_id):
        if fact_id not in self.packets:
            raise ValueError('Unknown provenance fact')
        record = self.packets[fact_id]
        decoded = self.codec.decode(
            record['packet'].to(self.codec.identity_codebook.device),
            record['metadata'],
        )
        token_ids = tuple(decoded['fact']['token_ids'])
        if token_ids != record['token_ids']:
            raise ValueError('Provenance packet did not round-trip exactly')
        return self.tokenizer.decode(
            list(token_ids),
            skip_special_tokens=True,
        )

    def retrieve(self, question, limit=2):
        facts = select_provenance_facts(question, limit)
        return self.retrieve_ids(fact['id'] for fact in facts)

    def retrieve_ids(self, fact_ids):
        return [
            {
                'id': fact_id,
                'text': self.read(fact_id),
            }
            for fact_id in fact_ids
        ]

    def copy_token_ids(self, question, limit=1):
        if not isinstance(limit, int) or limit < 1:
            raise ValueError('Copy fact limit must be positive')
        return (
            self.copy_content_token_ids(question, limit)
            + [self.tokenizer.eos_token_id]
        )

    def copy_content_token_ids(self, question, limit=1):
        if not isinstance(limit, int) or limit < 1:
            raise ValueError('Copy fact limit must be positive')
        rows = self.retrieve(question, limit)
        text = '\n'.join(row['text'] for row in rows)
        return self.tokenizer.encode(
            text,
            add_special_tokens=False,
        )
