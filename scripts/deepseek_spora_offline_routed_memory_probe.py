"""Offline composition of research gates, dense routing and a memory reader.

Facts, value boundaries and update-free record contents are supplied by the
test. This probe does not implement autonomous writing or durable memory.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch import nn
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts import deepseek_spora_ttt_read_adapter_pilot as pilot
from scripts.deepseek_spora_attentive_sequence_reload import load_nonbase
from scripts.deepseek_spora_dense_route_diagnostic import NEW_QUERIES, NEW_RECORDS
from scripts.deepseek_spora_entity_span_probe import OUT as SPAN_DIR, classify
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_intent_contrast_probe import OUT as INTENT_DIR
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_output_aware_writer import norm_vectors
from spora.research_attentive_semantic_head import AttentiveSemanticHead, use_attentive_slots
from spora.semantic_text_writer import TextSemanticWriter, value_positions, value_positions_retokenized

READER = ROOT / 'runs/deepseek-spora-attentive-multirelation-20261116'
DENSE = ROOT / 'runs/deepseek-spora-dense-route-generalization-20261116.json'
OUT = ROOT / 'runs/deepseek-spora-offline-routed-memory-20261116.json'
VALUES = {'e_drink': '豆浆', 'e_city': '杭州', 'f_drink': '牛奶', 'f_city': '武汉',
          'g_drink': '绿茶', 'g_city': '成都', 'h_drink': '果汁', 'h_city': '深圳'}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'writer': READER / 'writer.pt',
             'head': READER / 'attentive-head.pt', 'reader_report': READER / 'result.json',
             'intent': INTENT_DIR / 'gate.pt', 'intent_report': INTENT_DIR / 'result.json',
             'span': SPAN_DIR / 'gate.pt', 'span_report': SPAN_DIR / 'result.json', 'dense': DENSE}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    reader_report = json.loads(paths['reader_report'].read_text(encoding='utf-8'))
    intent_report = json.loads(paths['intent_report'].read_text(encoding='utf-8'))
    span_report = json.loads(paths['span_report'].read_text(encoding='utf-8'))
    dense = json.loads(paths['dense'].read_text(encoding='utf-8'))
    data = {key: torch.load(paths[key], map_location='cpu', weights_only=True)
            for key in ('writer', 'head', 'intent', 'span')}
    backbone = {key: hashes[key] for key in ('base', 'layer6', 'layer12')}
    if (hashes['base'] != base.WEIGHT_SHA or hashes['writer'] != reader_report['writer_sha256']
            or hashes['head'] != reader_report['candidate_sha256'] or data['head']['writer_sha256'] != hashes['writer']
            or data['head']['layer_sha256'] != {'6': hashes['layer6'], '12': hashes['layer12']}
            or hashes['intent'] != intent_report['gate_sha256'] or hashes['span'] != span_report['gate_sha256']
            or data['intent']['source_sha256'] != backbone or data['span']['source_sha256'] != backbone
            or dense['source_sha256'] != backbone or data['intent']['feature'] != 'early_mean'
            or data['span']['feature'] != 'final'):
        raise ValueError('Artifact provenance or feature binding mismatch')
    route_threshold = dense['results']['early_mean']['fixed_gate']['threshold']
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    intent = nn.Linear(model.config.hidden_size, 1).eval()
    intent.load_state_dict(data['intent']['state'], strict=True)
    span_gate = nn.Linear(model.config.hidden_size, 1).eval()
    span_gate.load_state_dict(data['span']['state'], strict=True)
    writer = TextSemanticWriter(model.config.hidden_size).to('cuda').eval()
    writer.load_state_dict(data['writer']['state'], strict=True)
    head_data = data['head']
    head = AttentiveSemanticHead(model.lm_head, rank=head_data['rank'], gain=64.,
                                 max_slots=head_data['max_slots'], count_aware=head_data.get('count_aware', False)).to('cuda').eval()
    load_nonbase(head, head_data['state'])
    model.lm_head = head
    records = []
    with torch.inference_mode():
        for key, fact in NEW_RECORDS:
            value = VALUES[key]
            try:
                encoded, positions = value_positions(tokenizer, fact, value)
                retokenized = False
            except ValueError:
                encoded, positions = value_positions_retokenized(tokenizer, fact, value)
                retokenized = True
            if len(positions) > head.max_slots:
                raise ValueError('Unsupported number of slots')
            encoded = {k: v.to('cuda') for k, v in encoded.items()}
            fact_states = model.model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
            slots = norm_vectors(writer(fact_states.hidden_states[1][0, positions].float()), data['writer']['train_norm'])
            # Ranking uses normal tokenization; writing may require explicit boundary tokenization.
            ranking_inputs = tokenizer(fact, return_tensors='pt', add_special_tokens=False).to('cuda')
            ranking_states = model.model(**ranking_inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            ranking = F.normalize(ranking_states.hidden_states[1][0].float().mean(0).cpu(), dim=-1)
            records.append({'key': key, 'fact': fact, 'value': value, 'slots': slots,
                            'ranking': ranking, 'retokenized': retokenized})
        record_matrix = torch.stack([item['ranking'] for item in records])
        rows = []
        for question, expected in NEW_QUERIES:
            encoded = tokenizer(question, return_tensors='pt', return_offsets_mapping=True, add_special_tokens=False)
            offsets = encoded.pop('offset_mapping')[0].tolist()
            outputs = model.model(**{k: v.to('cuda') for k, v in encoded.items()},
                                  output_hidden_states=True, use_cache=False, return_dict=True)
            early = F.normalize(outputs.hidden_states[1][0].float().mean(0).cpu(), dim=-1)
            intent_probability = float(intent(early).sigmoid().item())
            token_features = F.layer_norm(outputs.last_hidden_state[0].float(), (model.config.hidden_size,)).cpu()
            scores = span_gate(token_features).squeeze(-1).sigmoid().tolist()
            spans = classify(scores, data['span']['threshold'])
            similarities = record_matrix @ early
            winner = int(similarities.argmax())
            similarity = float(similarities[winner])
            accepted = intent_probability >= data['intent']['threshold'] and len(spans) == 1 and similarity >= route_threshold
            row = {'question': question, 'expected': expected, 'accepted': bool(accepted),
                   'predicted_spans': [[offsets[s[0]][0], offsets[s[-1]][1]] for s in spans],
                   'intent_probability': intent_probability, 'similarity': similarity,
                   'selected': records[winner]['key'], 'answer': None, 'correct': False}
            if accepted:
                prompt = pilot.closed_think_inputs(tokenizer, question, 'cuda')
                with use_attentive_slots(records[winner]['slots']):
                    generated = model.generate(**prompt, use_cache=True, do_sample=False, max_new_tokens=16,
                                               pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                tail = generated[0, prompt['input_ids'].shape[1]:].tolist()
                row['answer'] = tokenizer.decode(tail, skip_special_tokens=True).strip()
                row['answer_ids'] = tail
                row['correct'] = (expected is not None and records[winner]['key'] == expected and
                                  tail == tokenizer.encode(VALUES[expected], add_special_tokens=False) + [tokenizer.eos_token_id])
            rows.append(row)
    summary = {'known_queries': sum(row['expected'] is not None for row in rows),
               'known_answer_correct': sum(row['correct'] for row in rows),
               'known_rejected': sum(row['expected'] is not None and not row['accepted'] for row in rows),
               'known_wrong_accepted': sum(row['expected'] is not None and row['accepted'] and not row['correct'] for row in rows),
               'unsupported_queries': sum(row['expected'] is None for row in rows),
               'unsupported_accepted': sum(row['expected'] is None and row['accepted'] for row in rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows,
              'records': [{key: item[key] for key in ('key', 'fact', 'value', 'retokenized')} for item in records],
              'source_sha256': hashes, 'gain_override': 64., 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Fact values, boundaries and record contents supplied by the experiment.',
                              'Span is only counted; predicted span is not bound to the selected record identity.',
                              'Queries and thresholds were previously inspected; no independent benchmark.',
                              'No time metadata, updates, persistence, contradiction resolution or autonomous writing.',
                              'Rejected queries are not converted into user-facing replies.',
                              'High gain may strongly reproduce incorrect selected memory.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
