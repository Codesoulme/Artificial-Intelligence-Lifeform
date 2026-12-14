"""Read-only audit of span heads on the manually reviewed dialogue sample."""
import json
import hashlib
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from scripts import deepseek_spora_runtime_chat as runtime
from scripts.audit_p236_duconv import ARCHIVE, ARCHIVE_SHA
from scripts.deepseek_spora_duconv_dev_identity_audit import reviewed_sample, select_sample
from scripts.deepseek_spora_general_subject_locator import extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_near_name_replay import score
CONTEXT = ROOT / 'runs/deepseek-spora-context-span-matched-20261117'
from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text
from spora.research_context_span import ContextSpanSelector

OUT = ROOT / 'runs/deepseek-spora-consensus-reviewed-dialogue-20261117.json'


def rows_from_review(reviewed):
    rows = []
    for row in reviewed:
        group = row['reviewed_group']
        spans = []
        if group == 'single':
            left = row['text'].find(row['subject'])
            spans = [(left, left + len(row['subject']))]
        rows.append({'text': row['text'], 'spans': spans, 'group': group,
                     'label': 1 if group == 'single' else None,
                     'left': spans[0][0] if spans else None,
                     'right': spans[0][1] if spans else None,
                     'digest': hashlib.sha256(row['text'].encode('utf-8')).hexdigest()})
    return rows


def chosen(head, item, x_width):
    x, mask, _, _ = pack([item])
    with torch.inference_mode():
        choice = int(head(x, mask).argmax())
    selected = torch.zeros(len(item['mask']), dtype=torch.bool)
    if choice:
        left, right = divmod(choice - 1, x_width)
        if right >= len(selected):
            raise ValueError('Padding selected')
        selected[left:right + 1] = True
    return selected


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    reviewed = reviewed_sample(select_sample())
    rows = rows_from_review(reviewed)
    paths = {**source_paths(), 'archive': ARCHIVE,
             'linear': CONTEXT / 'linear-head.pt',
             'linear_report': CONTEXT / 'result.json',
             'context': CONTEXT / 'head.pt'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    context_data = torch.load(paths['context'], map_location='cpu', weights_only=True)
    linear_data = torch.load(paths['linear'], map_location='cpu', weights_only=True)
    context_report = json.loads(paths['linear_report'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['archive'] != ARCHIVE_SHA
            or hashes['context'] != context_report['head_sha256']
            or any(context_data['source_sha256'][key] != hashes[key] for key in source_paths())
            or any(linear_data['source_sha256'][key] != hashes[key] for key in source_paths())):
        raise ValueError('Source provenance mismatch')
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-reviewed-dialogue-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        items = extract(chat, rows)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected individual file')
    width = items[0]['features'].shape[-1]
    linear = SpanSelector(width).eval()
    linear.load_state_dict(linear_data['state'], strict=True)
    context = ContextSpanSelector(width, rank=context_data['rank']).eval()
    context.load_state_dict(context_data['state'], strict=True)
    heads = {'linear': linear, 'context': context}
    details, summary = [], {}
    for item in items:
        selected = {name: chosen(head, item, max(x.shape[1] for x, _, _, _ in [pack([item])]))
                    for name, head in heads.items()}
        row = item['row']
        expected = row['text'][row['left']:row['right']] if row['group'] == 'single' else None
        output = {'group': row['group'], 'digest': row['digest'], 'predictions': {}}
        for name, mask in selected.items():
            text = selected_text(row['text'], mask, item['offsets'], item['start']) if bool(mask.any()) else None
            output['predictions'][name] = {'selected': text is not None,
                                           'exact': row['group'] == 'single' and text == expected}
        output['predictions']['consensus'] = {'selected': False, 'exact': False}
        if torch.equal(selected['linear'], selected['context']) and bool(selected['linear'].any()):
            text = selected_text(row['text'], selected['linear'], item['offsets'], item['start'])
            output['predictions']['consensus'] = {'selected': text is not None,
                                                   'exact': row['group'] == 'single' and text == expected}
        details.append(output)
    for group in ('single', 'none', 'multiple'):
        subset = [row for row in details if row['group'] == group]
        summary[group] = {'cases': len(subset)}
        for name in ('linear', 'context', 'consensus'):
            summary[group][name] = {'selected': sum(row['predictions'][name]['selected'] for row in subset),
                                    'exact': sum(row['predictions'][name]['exact'] for row in subset)}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'summary': summary, 'rows': details, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Single-turn sample was reviewed by one agent; no second annotator.',
                              'Names and groups are reviewed mentions, not memory intent or identity labels.',
                              'Consensus shares the same base features and only vetoes disagreements.',
                              'No writes, identity binding, history, answer generation or open-domain claim.',
                              'Source and pretraining overlap remain possible; data rights are not independently verified.']}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
