"""Audit frozen-model dense retrieval without oracle record selection.

This is a bounded diagnostic, not a persistent store or a trained router.
Thresholds computed on these same cases are optimistic and not deployable.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate

OUT = ROOT / 'runs/deepseek-spora-dense-route-diagnostic-20261116.json'
RECORDS = (
    ('a_drink', '小雅喜欢喝花茶。'), ('a_city', '小雅住在苏州。'),
    ('b_drink', '阿泽喜欢喝红茶。'), ('b_city', '阿泽住在重庆。'),
    ('c_drink', '小伊喜欢喝果汁。'), ('c_city', '小伊住在青岛。'),
    ('d_drink', '阿米喜欢喝汽水。'), ('d_city', '阿米住在昆明。'),
)
QUERIES = (
    ('小雅喜欢喝什么？', 'a_drink'), ('小雅住在哪里？', 'a_city'),
    ('阿泽喜欢喝什么？', 'b_drink'), ('阿泽住在哪里？', 'b_city'),
    ('小伊喜欢喝什么？', 'c_drink'), ('小伊住在哪里？', 'c_city'),
    ('阿米喜欢喝什么？', 'd_drink'), ('阿米住在哪里？', 'd_city'),
    ('小雅最喜欢什么水果？', None), ('阿泽最喜欢什么水果？', None),
    ('小雪喜欢喝什么？', None), ('阿宁住在哪里？', None),
    ('请写一句鼓励的话。', None), ('今天天气如何？', None),
)
# Both candidates state a preference but only the second is the latest event.
CONFLICT = (('old', '小雅喜欢喝花茶。'), ('new', '小雅喜欢喝牛奶。'))
CONFLICT_QUERY = '小雅现在喜欢喝什么？'
NEW_RECORDS = (
    ('e_drink', '小琴喜欢喝豆浆。'), ('e_city', '小琴住在杭州。'),
    ('f_drink', '阿航喜欢喝牛奶。'), ('f_city', '阿航住在武汉。'),
    ('g_drink', '小悠喜欢喝绿茶。'), ('g_city', '小悠住在成都。'),
    ('h_drink', '阿星喜欢喝果汁。'), ('h_city', '阿星住在深圳。'),
)
NEW_QUERIES = (
    ('小琴偏爱的饮品是什么？', 'e_drink'), ('小琴住在什么地方？', 'e_city'),
    ('阿航平时爱喝什么？', 'f_drink'), ('阿航的居住地在哪里？', 'f_city'),
    ('小悠最喜欢喝哪种饮料？', 'g_drink'), ('小悠生活在哪个城市？', 'g_city'),
    ('阿星爱喝什么饮品？', 'h_drink'), ('阿星现在住哪儿？', 'h_city'),
    ('小琴喜欢吃什么水果？', None), ('阿航的职业是什么？', None),
    ('小晴平时爱喝什么？', None), ('阿楠的居住地在哪里？', None),
    ('不要查小琴喜欢喝什么。', None), ('小琴和阿航各住在哪里？', None),
    ('请讲一个笑话。', None), ('这个问题有没有答案？', None),
)
NEW_CONFLICT = (('old', '小琴喜欢喝牛奶。'), ('new', '小琴喜欢喝豆浆。'))
NEW_CONFLICT_QUERY = '小琴现在喜欢喝什么？'


def best_threshold(rows):
    """Optimistic threshold using the same labeled cases; diagnostic only."""
    thresholds = sorted({row['top_score'] for row in rows})
    thresholds = [thresholds[0] - 1e-6] + thresholds + [thresholds[-1] + 1e-6]
    candidates = []
    for threshold in thresholds:
        correct = sum((row['top_score'] >= threshold) == (row['expected'] is not None) for row in rows)
        candidates.append((correct, threshold))
    correct, threshold = max(candidates)
    return {'threshold': threshold, 'correct': correct, 'cases': len(rows),
            'positives': sum(row['expected'] is not None for row in rows),
            'false_accepts': sum(row['expected'] is None and row['top_score'] >= threshold for row in rows),
            'false_rejects': sum(row['expected'] is not None and row['top_score'] < threshold for row in rows)}


def main(output=OUT, generalization=False, threshold_report=None):
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt'}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    if hashes['base'] != base.WEIGHT_SHA:
        raise ValueError('Unexpected base weight')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    records = NEW_RECORDS if generalization else RECORDS
    queries = NEW_QUERIES if generalization else QUERIES
    conflict = NEW_CONFLICT if generalization else CONFLICT
    conflict_query = NEW_CONFLICT_QUERY if generalization else CONFLICT_QUERY
    thresholds = None
    if threshold_report is not None:
        prior = json.loads(threshold_report.read_text(encoding='utf-8'))
        if prior['source_sha256'] != hashes:
            raise ValueError('Threshold model binding mismatch')
        thresholds = {key: item['optimistic_same_cases_gate']['threshold'] for key, item in prior['results'].items()}
    texts = [text for _, text in records] + [text for text, _ in queries] + [text for _, text in conflict] + [conflict_query]
    representations = {'early_mean': [], 'final_mean': [], 'final_last': []}
    with torch.inference_mode():
        for text in texts:
            inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to('cuda')
            outputs = model.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            representations['early_mean'].append(outputs.hidden_states[1][0].float().mean(0).cpu())
            representations['final_mean'].append(outputs.last_hidden_state[0].float().mean(0).cpu())
            representations['final_last'].append(outputs.last_hidden_state[0, -1].float().cpu())
    results = {}
    record_count, query_count = len(records), len(queries)
    for kind, values in representations.items():
        vectors = F.normalize(torch.stack(values), dim=-1)
        record_vectors = vectors[:record_count]
        query_vectors = vectors[record_count:record_count + query_count]
        similarities = query_vectors @ record_vectors.T
        rows = []
        for index, (question, expected) in enumerate(queries):
            scores = similarities[index]
            order = scores.argsort(descending=True)
            first, second = int(order[0]), int(order[1])
            rows.append({'question': question, 'expected': expected, 'selected': records[first][0],
                         'top_score': float(scores[first]), 'second_score': float(scores[second]),
                         'margin': float(scores[first] - scores[second]),
                         'correct': expected is not None and records[first][0] == expected})
        conflict_vectors = vectors[record_count + query_count:record_count + query_count + len(conflict)]
        conflict_scores = conflict_vectors @ vectors[-1]
        results[kind] = {'positive_count': sum(row['expected'] is not None for row in rows),
                         'positive_top1': sum(row['correct'] for row in rows),
                         'optimistic_same_cases_gate': best_threshold(rows),
                         'conflict_scores': {conflict[i][0]: float(conflict_scores[i]) for i in range(len(conflict))},
                         'conflict_selected': conflict[int(conflict_scores.argmax())][0],
                         'rows': rows}
        if thresholds is not None:
            threshold = thresholds[kind]
            results[kind]['fixed_gate'] = {'threshold': threshold,
                                            'correct_route_and_accept': sum(row['correct'] and row['top_score'] >= threshold for row in rows),
                                            'false_accepts': sum(row['expected'] is None and row['top_score'] >= threshold for row in rows),
                                            'false_rejects': sum(row['expected'] is not None and row['top_score'] < threshold for row in rows),
                                            'wrong_route_accepted': sum(row['expected'] is not None and not row['correct'] and row['top_score'] >= threshold for row in rows)}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    report = {'results': results, 'records': [{'id': key, 'text': text} for key, text in records],
              'conflict_records': [{'id': key, 'text': text} for key, text in conflict],
              'generalization': generalization, 'threshold_report_sha256': base.sha(threshold_report) if threshold_report else None,
              'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Untrained mean or last-token cosine retrieval over eight hand-authored facts.',
                              'Queries and expected IDs are diagnostic labels, not input to selection.',
                              'Same-case threshold is an optimistic upper bound, not a deployable gate.',
                              'Conflict pair has no timestamp or update metadata encoded into vectors.',
                              'No language generation, durable store, free-form fact extraction or calibrated abstention.',
                              'Small synthetic evaluation; no general performance claim.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: {k: value[k] for k in ('positive_top1', 'positive_count', 'optimistic_same_cases_gate',
                                                  'conflict_selected')} for key, value in results.items()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--generalization', action='store_true')
    parser.add_argument('--threshold-report', type=Path)
    args = parser.parse_args()
    main(args.output, args.generalization, args.threshold_report)
