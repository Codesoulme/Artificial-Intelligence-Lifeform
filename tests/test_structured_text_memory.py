import unittest
import copy
import tempfile
from pathlib import Path

import torch

from spora.growing import new_state
from spora.durable import TensorStore
from spora.state_codec import flatten, restore
from spora.structured_text_memory import (StructuredTextMemoryCodec, StructuredTextMemoryState,
                                          StructuredTextWriteGate)
from spora.temporal import TemporalConfig, TemporalSPORA


class StructuredTextMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.embedding = torch.randn(32, 24)
        self.codec = StructuredTextMemoryCodec(
            self.embedding, memory_width=24, identity_slots=2, fact_slots=4,
            seed=71, eos_token_id=31)

    def test_lanes_round_trip_independently(self):
        code, metadata = self.codec.encode([2], [7, 8])
        decoded = self.codec.decode(code, metadata)
        self.assertEqual(decoded['identity']['token_ids'], [2])
        self.assertEqual(decoded['fact']['token_ids'], [7, 8])
        self.assertEqual(decoded['metadata'], {'identity_length': 1, 'fact_length': 2})
        self.assertEqual(self.codec.fact_scores(code, metadata).argmax(-1).tolist(), [7, 8, 31])

    def test_content_novelty_ignores_identity_padding_and_all_chunk_terminators(self):
        for length in (1, 3, 4, 6, 7):
            fact = list(range(4, 4 + length))
            expected = self.codec.fact_codebook[fact].flatten()
            for key in (1, 2):
                packet, metadata = self.codec.encode_record([key], fact)
                self.assertTrue(torch.equal(self.codec.fact_content(packet, metadata), expected))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.codec.fact_content(packet[:-1], metadata)

    def test_content_novelty_without_eos_uses_full_width(self):
        codec = StructuredTextMemoryCodec(self.embedding, memory_width=24, identity_slots=2, fact_slots=4)
        fact = [4, 6, 8, 10, 12]
        packet, metadata = codec.encode_record([3], fact)
        self.assertTrue(torch.equal(codec.fact_content(packet, metadata), codec.fact_codebook[fact].flatten()))

    def test_multiple_chunks_form_one_revision_and_survive_snapshot(self):
        state = StructuredTextMemoryState(self.codec.config_dict())
        facts = ([3, 4], [7, 8, 9, 10, 11, 12, 13], [14, 15, 16, 17])
        for index, fact in enumerate(facts):
            packet, meta = self.codec.encode_record([2], fact)
            state = state.put_relation(2, 'residence', packet, meta, 24, 8,
                                       replace_existing=index > 0, retain_previous=index > 0)
            if index == 0:
                self.assertEqual(state.schema()['format'], state.RELATIONAL_FORMAT)
                self.assertTrue(torch.equal(packet, self.codec.encode([2], fact)[0]))
        self.assertEqual(state.schema()['format'], state.CHUNKED_FORMAT)
        tensors = {state.tensor_name(k): r.packet for k, r in state.records.items()}
        loaded = state.from_schema(state.schema(), tensors)
        for rev, fact in enumerate(facts, 1):
            record = loaded.records[loaded.relation_slot(2, 'residence', rev)]
            self.assertEqual(record.revision, rev)
            decoded = self.codec.decode_record(record.packet, record.metadata)
            self.assertEqual(decoded['fact']['token_ids'], fact)
        tensors[state.tensor_name(1)] = tensors[state.tensor_name(1)][:-1]
        with self.assertRaises(ValueError):
            state.from_schema(state.schema(), tensors)

    def test_rejects_incomplete_mixed_or_excessive_record(self):
        packet, meta = self.codec.encode_record([2], [5, 6, 7, 8])
        with self.assertRaises(ValueError):
            self.codec.decode_record(packet[:1], meta)
        packet[1] = self.codec.encode([3], [8])[0]
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.codec.decode_record(packet, meta)
        with self.assertRaises(ValueError):
            self.codec.encode_record([2], [5] * 49)

    def test_identity_and_fact_boundaries_are_explicit(self):
        code, metadata = self.codec.encode([2], [7, 8])
        changed = dict(metadata, fact_length=1)
        with self.assertRaises(ValueError):
            self.codec.decode(code, changed)

    def test_lane_capacity_is_independent(self):
        with self.assertRaisesRegex(ValueError, 'Identity'):
            self.codec.encode([2, 3, 4], [7])
        with self.assertRaisesRegex(ValueError, 'Fact'):
            self.codec.encode([2], [7, 8, 9, 10])

    def test_metadata_is_required_and_validated(self):
        code, metadata = self.codec.encode([2], [7])
        with self.assertRaises(ValueError):
            self.codec.decode(code, None)
        with self.assertRaises(ValueError):
            self.codec.decode(code, dict(metadata, identity_length=0))

    def test_unequal_lane_widths_round_trip(self):
        codec = StructuredTextMemoryCodec(
            torch.randn(32, 24), memory_width=24, identity_slots=2, fact_slots=2,
            identity_slot_width=8, fact_slot_width=4, seed=73, eos_token_id=31)
        code, metadata = codec.encode([2], [7])
        decoded = codec.decode(code, metadata)
        self.assertEqual(decoded['identity']['token_ids'], [2])
        self.assertEqual(decoded['fact']['token_ids'], [7])

    def test_codec_config_rebuild_preserves_seeded_codebooks(self):
        code, metadata = self.codec.encode([2], [7, 8])
        rebuilt = StructuredTextMemoryCodec.from_config(
            self.embedding, self.codec.config_dict())
        rebuilt_code, rebuilt_metadata = rebuilt.encode([2], [7, 8])
        decoded = rebuilt.decode(code, metadata)
        self.assertTrue(torch.equal(rebuilt_code, code))
        self.assertEqual(decoded['identity']['token_ids'], [2])
        self.assertEqual(decoded['fact']['token_ids'], [7, 8])
        self.assertEqual(rebuilt.config_dict()['seed'], 71)

    def test_write_gate_rejects_exact_repeat_and_accepts_new_packet(self):
        gate = StructuredTextWriteGate(self.embedding, minimum_strength=0.20)
        first, _ = self.codec.encode([2], [7])
        second, _ = self.codec.encode([2], [8])
        repeat = gate.evaluate(first, first, [2, 7])
        correction = gate.evaluate(second, first, [2, 8])
        self.assertFalse(repeat['write'])
        self.assertEqual(repeat['novelty'], 0.0)
        self.assertTrue(correction['write'])
        self.assertGreater(correction['novelty'], 0.3)

    def test_write_gate_uses_query_relevance_without_deciding_truth(self):
        gate = StructuredTextWriteGate(self.embedding, minimum_strength=0.0)
        packet, _ = self.codec.encode([2], [7])
        result = gate.evaluate(packet, None, [2, 7], query_ids=[2, 7])
        self.assertEqual(result['novelty'], 1.0)
        self.assertGreaterEqual(result['query_relevance'], 0.0)
        self.assertLessEqual(result['query_relevance'], 1.0)
        self.assertTrue(result['write'])

    def test_structured_records_round_trip_through_state_codec(self):
        model = TemporalSPORA(TemporalConfig(width=16, layers=2, heads=2,
                                             memory_width=16, expert_rank=4,
                                             memory_layers=(0, 1), history_writer='rls'))
        state = new_state(model)
        config = {'memory_width': 16, 'identity_slots': 1, 'fact_slots': 1}
        structured = StructuredTextMemoryState(config)
        packet = torch.arange(16, dtype=torch.float32)
        state.structured_text = structured.put(
            2, packet, {'identity_length': 1, 'fact_length': 1}, 16,
            model.config.key_count)
        schema, tensors = flatten(model, state)
        self.assertIn('structured_text', schema)
        self.assertIn('structured_text/2', tensors)
        restored_model, restored_state = restore(schema, tensors)
        self.assertEqual(restored_state.structured_text.revision, 1)
        self.assertTrue(torch.equal(restored_state.structured_text.records[2].packet, packet))
        self.assertEqual(restored_state.structured_text.records[2].metadata,
                         {'identity_length': 1, 'fact_length': 1})
        self.assertEqual(restored_model.config.memory_width, 16)

    def test_tampered_structured_metadata_is_rejected(self):
        model = TemporalSPORA(TemporalConfig(width=16, layers=2, heads=2,
                                             memory_width=16, expert_rank=4,
                                             memory_layers=(0, 1), history_writer='rls'))
        state = new_state(model)
        state.structured_text = StructuredTextMemoryState(
            {'memory_width': 16, 'identity_slots': 1, 'fact_slots': 1}).put(
                2, torch.zeros(16), {'identity_length': 1, 'fact_length': 1}, 16,
                model.config.key_count)
        schema, tensors = flatten(model, state)
        tampered = copy.deepcopy(schema)
        tampered['structured_text']['records'][0]['metadata']['fact_length'] = 0
        with self.assertRaises(ValueError):
            restore(tampered, tensors)

    def test_relation_capacity_and_schema_validation(self):
        config = {'memory_width': 16, 'identity_slots': 1, 'fact_slots': 1}
        meta = {'identity_length': 1, 'fact_length': 1}
        old = StructuredTextMemoryState(config).put(0, torch.zeros(16), meta, 16, 2)
        self.assertEqual(old.schema()['format'], old.FORMAT)
        updated = old.put_relation(1, 'hobby', torch.ones(16), meta, 16, 2)
        self.assertEqual(updated.relations[(1, 'hobby')], 1)
        self.assertNotIn((1, 'hobby'), old.relations)
        with self.assertRaisesRegex(ValueError, 'capacity exhausted'):
            updated.put_relation(1, 'drink', torch.ones(16), meta, 16, 2)
        schema = updated.schema()
        tensors = {updated.tensor_name(k): v.packet for k, v in updated.records.items()}
        broken = copy.deepcopy(schema)
        broken['relations'].append({'entity': 1, 'relation': 'drink', 'slot': 1})
        with self.assertRaises(ValueError):
            StructuredTextMemoryState.from_schema(broken, tensors)
        broken = copy.deepcopy(schema)
        broken['relations'][0]['slot'] = 7
        with self.assertRaises(ValueError):
            StructuredTextMemoryState.from_schema(broken, tensors)

    def test_structured_records_use_incremental_durable_transactions(self):
        model = TemporalSPORA(TemporalConfig(width=16, layers=2, heads=2,
                                             memory_width=16, expert_rank=4,
                                             memory_layers=(0, 1), history_writer='rls'))
        state = new_state(model)
        config = {'memory_width': 16, 'identity_slots': 1, 'fact_slots': 1}
        state.structured_text = StructuredTextMemoryState(config).put(
            2, torch.ones(16), {'identity_length': 1, 'fact_length': 1}, 16,
            model.config.key_count)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'structured.sqlite'
            with TensorStore.create(path, model, new_state(model)) as store:
                first = store.commit(model, state, 0)
                self.assertGreaterEqual(first['changed_tensors'], 1)
                loaded_model, loaded_state, _, revision = store.read()
                self.assertEqual(revision, 1)
                self.assertTrue(torch.equal(loaded_state.structured_text.records[2].packet,
                                            torch.ones(16)))
                second_state = loaded_state
                second_state.structured_text = second_state.structured_text.put(
                    3, torch.full((16,), 2.), {'identity_length': 1, 'fact_length': 1},
                    16, loaded_model.config.key_count)
                store.commit(loaded_model, second_state, revision)
                _, latest, _, latest_revision = store.read()
                self.assertEqual(latest_revision, 2)
                self.assertIn(2, latest.structured_text.records)
                self.assertIn(3, latest.structured_text.records)
                failed_state = latest
                failed_state.structured_text = failed_state.structured_text.put(
                    4, torch.full((16,), 3.), {'identity_length': 1, 'fact_length': 1},
                    16, loaded_model.config.key_count)

                def interrupt(stage):
                    if stage == 'after_first_tensor':
                        raise RuntimeError('interrupted')

                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    store.commit(loaded_model, failed_state, latest_revision, hook=interrupt)
                _, recovered, _, recovered_revision = store.read()
                self.assertEqual(recovered_revision, latest_revision)
                self.assertNotIn(4, recovered.structured_text.records)


if __name__ == '__main__':
    unittest.main()
