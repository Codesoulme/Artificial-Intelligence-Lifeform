"""Compare frozen-feature joint heads on previously reviewed DuConv replies."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts import deepseek_local_baseline as base
from scripts.audit_p236_duconv import ARCHIVE, ARCHIVE_SHA
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_joint_dialogue_replay import OUT as REPLAY
from scripts.deepseek_spora_joint_span_probe import OUT as PARENT, SpanSelector, evaluate, pack
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate
from scripts.deepseek_spora_natural_span_test_audit import MANIFEST_SHA, reviewed_sample, select_sample
from scripts.deepseek_spora_span_news_replay import extract

OUT = ROOT / 'runs/deepseek-spora-joint-duconv-audit-20261116.json'


def convert(reviewed):
    rows = []
    for row in reviewed:
        text, group, subject = row['text'], row['reviewed_group'], row['subject']
        if group not in ('single', 'none', 'multiple'):
            raise ValueError('Unknown review group')
        spans = []
        if group == 'single':
            if not isinstance(subject, str) or not subject or text.count(subject) != 1:
                raise ValueError('Single subject must appear exactly once')
            start = text.index(subject)
            spans = [(start, start + len(subject))]
        elif subject is not None:
            raise ValueError('Unsupported group cannot have a subject')
        rows.append({'text': text, 'spans': spans, 'group': group,
                     'digest': hashlib.sha256(text.encode('utf-8')).hexdigest()})
    if len({row['digest'] for row in rows}) != len(rows):
        raise ValueError('Duplicated reviewed text')
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'archive': ARCHIVE,
             'parent': PARENT / 'head.pt', 'parent_report': PARENT / 'result.json',
             'replay': REPLAY / 'head.pt', 'replay_report': REPLAY / 'result.json'}
    hashes = {name: base.sha(path) for name, path in paths.items()}
    parent_report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    replay_report = json.loads(paths['replay_report'].read_text(encoding='utf-8'))
    parent = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    replay = torch.load(paths['replay'], map_location='cpu', weights_only=True)
    if (hashes['base'] != base.WEIGHT_SHA or hashes['archive'] != ARCHIVE_SHA
            or hashes['parent'] != parent_report['head_sha256']
            or hashes['replay'] != replay_report['head_sha256']
            or replay['parent_sha256'] != hashes['parent']
            or any(parent['source_sha256'][key] != hashes[key] for key in ('base', 'layer6', 'layer12'))):
        raise ValueError('Candidate provenance mismatch')
    rows = convert(reviewed_sample(select_sample()))
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    model.requires_grad_(False)
    items = extract(model, tokenizer, rows)
    x, mask, _, _ = pack(items)
    results = {}
    with torch.inference_mode():
        for name, saved in (('parent', parent), ('replay', replay)):
            head = SpanSelector(model.config.hidden_size).eval()
            head.load_state_dict(saved['state'], strict=True)
            summary, details = evaluate(items, head(x, mask).softmax(-1), 0.)
            # Multiple-subject labels lack exact spans; do not report their exact score.
            summary['multiple'].pop('exact')
            for detail in details:
                if detail['group'] == 'multiple':
                    detail.pop('exact')
            results[name] = {'summary': summary, 'rows': details}
    if any(base.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'results': results, 'source_sha256': hashes, 'reviewed_manifest_sha256': MANIFEST_SHA,
              'representable_singles': sum(item['representable'] for item in items if item['group'] == 'single'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Previously examined development set, reviewed by one agent only.',
                              'Multiple-person examples lack exact annotations; only selection is measured.',
                              'Source responses are not full conversations or natural write instructions.',
                              'Text processed without chat template; no identity, memory, safety or generation evaluation.',
                              'Dataset or related text may be present in model pretraining.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({name: value['summary'] for name, value in results.items()}), flush=True)


if __name__ == '__main__':
    main()
