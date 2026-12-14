"""Compare near-name locators on previously sampled weakly labeled DuConv replies."""
import json
import argparse
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts import deepseek_spora_runtime_chat as runtime
from scripts import deepseek_spora_duconv_dev_identity_audit as dev
from scripts import deepseek_spora_natural_span_adaptation as adaptation
from scripts import deepseek_spora_natural_span_test_audit as natural_test
from scripts.audit_p236_duconv import ARCHIVE, ARCHIVE_SHA
from scripts.deepseek_spora_general_subject_locator import extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_duconv_broad_audit import OUT as PRIOR_AUDIT, select
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text
from scripts.deepseek_spora_near_name_replay import OUT as PARENT, TRAIN_NAMES

OUT = ROOT / 'runs/deepseek-spora-near-name-duconv-audit-20261116.json'
DIVERSE = ROOT / 'runs/deepseek-spora-near-name-diverse-20261116'


def convert(rows):
    result = []
    for row in rows:
        group, spans = row['group'], row['spans']
        if group not in ('single', 'multiple', 'none'):
            raise ValueError('Unknown group')
        if group == 'single' and len(spans) != 1:
            raise ValueError('Single group must have one span')
        item = {**row, 'label': 1 if group == 'single' else None}
        if group == 'single':
            item['left'], item['right'] = spans[0]
        result.append(item)
    return result


def boundary_error(actual, expected):
    if actual is None:
        return 'abstained'
    if actual == expected:
        return 'exact'
    if actual in expected:
        return 'partial'
    if expected in actual:
        return 'overextended'
    return 'other'


def main(*, diagnose_boundaries=False):
    output = (ROOT / 'runs/deepseek-spora-near-name-duconv-boundaries-20261116.json'
              if diagnose_boundaries else OUT)
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'archive': ARCHIVE, 'prior_audit': PRIOR_AUDIT,
             'parent': PARENT / 'head.pt', 'parent_report': PARENT / 'result.json',
             'candidate': DIVERSE / 'head.pt', 'candidate_report': DIVERSE / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    parent_report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    candidate_report = json.loads(paths['candidate_report'].read_text(encoding='utf-8'))
    prior = json.loads(paths['prior_audit'].read_text(encoding='utf-8'))
    parent = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    candidate = torch.load(paths['candidate'], map_location='cpu', weights_only=True)
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['archive'] != ARCHIVE_SHA
            or hashes['parent'] != parent_report['head_sha256']
            or hashes['candidate'] != candidate_report['head_sha256']
            or candidate['parent_sha256'] != hashes['parent']
            or any(parent['source_sha256'][name] != hashes[name] for name in source_paths())):
        raise ValueError('Source provenance mismatch')
    reviewed_dev = dev.reviewed_sample(dev.select_sample())
    reviewed_test = natural_test.reviewed_sample(natural_test.select_sample())
    with ZipFile(ARCHIVE) as archive:
        train_lines = list(archive.open('DuConv/train.txt'))
        test_lines = list(archive.open('DuConv/test_1.txt'))
    training = adaptation.build_training(train_lines, reviewed_dev + reviewed_test)
    excluded_docs = {row['doc'] for row in training if row['doc']} | {row['doc'] for row in reviewed_dev + reviewed_test}
    excluded_texts = {row['question'] for row in training} | {row['text'] for row in reviewed_dev + reviewed_test}
    excluded_names = {row['subject'] for row in training if row['subject']}
    excluded_names |= {name for row in reviewed_dev + reviewed_test for name in row['names']}
    excluded_names |= {row['subject'] for row in reviewed_dev + reviewed_test if row['subject']}
    selected = select(test_lines, excluded_docs, excluded_texts, excluded_names)
    previous = prior['results']['prior']['rows']
    if [row['digest'] for row in selected] != [row['digest'] for row in previous]:
        raise ValueError('Existing development sample changed')
    # Do not silently reselect after finding an overlap: retain a count and remove it.
    usable = [row for row in selected if not any(name in row['text'] for name in TRAIN_NAMES)]
    excluded_count = len(selected) - len(usable)
    items_input = convert(usable)
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-near-duconv-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        items = extract(chat, items_input)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected working individual')
    x, mask, _, _ = pack(items)
    details = []
    heads = {}
    for name, saved in (('parent', parent), ('candidate', candidate)):
        head = SpanSelector(x.shape[-1]).eval()
        head.load_state_dict(saved['state'], strict=True)
        heads[name] = head
    with torch.inference_mode():
        choices = {name: head(x, mask).argmax(-1).tolist() for name, head in heads.items()}
    for i, item in enumerate(items):
        row = item['row']
        outcome = {'group': row['group'], 'text_sha256': row['digest'],
                   'representable': item['representable'], 'predictions': {}}
        for name, values in choices.items():
            choice = values[i]
            selected_mask = torch.zeros(len(item['mask']), dtype=torch.bool)
            if choice:
                left, right = divmod(choice - 1, x.shape[1])
                if right >= len(selected_mask):
                    raise ValueError('Selected padding')
                selected_mask[left:right + 1] = True
            actual = selected_text(row['text'], selected_mask, item['offsets'], item['start']) if choice else None
            expected = row['text'][row['left']:row['right']] if row['group'] == 'single' else None
            outcome['predictions'][name] = {'selected': actual is not None,
                                             'exact_single': row['group'] == 'single' and actual == expected}
            if row['group'] == 'single':
                outcome['predictions'][name]['boundary_error'] = boundary_error(actual, expected)
        details.append(outcome)
    summary = {}
    for group in ('single', 'multiple', 'none'):
        subset = [row for row in details if row['group'] == group]
        summary[group] = {'cases': len(subset),
                          **{name: {'selected': sum(row['predictions'][name]['selected'] for row in subset),
                                    'exact_single': sum(row['predictions'][name]['exact_single'] for row in subset)}
                             for name in heads}}
    if diagnose_boundaries:
        for name in heads:
            summary['single'][name]['boundary_errors'] = {
                kind: sum(row['predictions'][name]['boundary_error'] == kind
                          for row in details if row['group'] == 'single')
                for kind in ('exact', 'abstained', 'partial', 'overextended', 'other')}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'summary': summary, 'rows': details, 'excluded_synthetic_name_count': excluded_count,
              'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Previously inspected development sample; base pretraining overlap is unknown.',
                              'Knowledge-derived names can be incomplete or incorrect; group is a weak label.',
                              'One selected mention in a multi-person sentence is not inherently wrong.',
                              'No conversation context, memory routing, writes, history or actual identity evaluation.',
                              'No source text exported; underlying data rights are not independently verified.']}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'summary': summary, 'excluded': excluded_count}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnose-boundaries', action='store_true')
    main(diagnose_boundaries=parser.parse_args().diagnose_boundaries)
