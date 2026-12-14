"""Compare matched span heads on previously inspected weak-label dialogue."""
import json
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
from scripts.deepseek_spora_context_span_pilot import TRAIN_NAMES_2
from scripts.deepseek_spora_general_subject_locator import extract
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_duconv_broad_audit import OUT as PRIOR_AUDIT, select
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_near_name_duconv_audit import convert
from scripts.deepseek_spora_near_name_replay import TRAIN_NAMES
from scripts.deepseek_spora_relation_subject_replay import REL_TRAIN
from scripts.deepseek_spora_runtime_natural_replay import summarize_dialogue
from spora.research_context_span import ContextSpanSelector

DIR = ROOT / 'runs/deepseek-spora-context-span-matched-20261117'
OUT = ROOT / 'runs/deepseek-spora-context-natural-audit-20261117.json'


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'archive': ARCHIVE, 'prior_audit': PRIOR_AUDIT,
             'context': DIR / 'head.pt', 'linear': DIR / 'linear-head.pt', 'report': DIR / 'result.json'}
    hashes = {key: runtime.sha(path) for key, path in paths.items()}
    report = json.loads(paths['report'].read_text(encoding='utf-8'))
    saved = {name: torch.load(paths[name], map_location='cpu', weights_only=True)
             for name in ('context', 'linear')}
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['archive'] != ARCHIVE_SHA
            or hashes['context'] != report['head_sha256']
            or any(saved[name]['source_sha256'][key] != hashes[key]
                   for name in saved for key in source_paths())):
        raise ValueError('Source provenance mismatch')
    reviewed = dev.reviewed_sample(dev.select_sample()) + natural_test.reviewed_sample(natural_test.select_sample())
    with ZipFile(ARCHIVE) as archive:
        train_lines = list(archive.open('DuConv/train.txt'))
        test_lines = list(archive.open('DuConv/test_1.txt'))
    training = adaptation.build_training(train_lines, reviewed)
    excluded_docs = {row['doc'] for row in training if row['doc']} | {row['doc'] for row in reviewed}
    excluded_texts = {row['question'] for row in training} | {row['text'] for row in reviewed}
    excluded_names = {row['subject'] for row in training if row['subject']}
    excluded_names |= {name for row in reviewed for name in row['names']}
    excluded_names |= {row['subject'] for row in reviewed if row['subject']}
    selected = select(test_lines, excluded_docs, excluded_texts, excluded_names)
    prior = json.loads(paths['prior_audit'].read_text(encoding='utf-8'))
    if [row['digest'] for row in selected] != [row['digest'] for row in prior['results']['prior']['rows']]:
        raise ValueError('Development sample changed')
    training_names = set(TRAIN_NAMES) | set(TRAIN_NAMES_2) | set(REL_TRAIN)
    usable = [row for row in selected if not any(name in row['text'] for name in training_names)]
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-context-natural-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        items = extract(chat, convert(usable))
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected individual file')
    width = items[0]['features'].shape[-1]
    heads = {'linear': SpanSelector(width), 'context': ContextSpanSelector(width, rank=saved['context']['rank'])}
    for name, head in heads.items():
        head.load_state_dict(saved[name]['state'], strict=True)
        head.eval()
    results = {name: summarize_dialogue(head, items) for name, head in heads.items()}
    if any(runtime.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected source changed')
    result = {'results': results, 'excluded_training_name_count': len(selected) - len(usable),
              'source_sha256': hashes, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Previously inspected development replies; not an independent test.',
                              'Knowledge-based name labels can be incomplete and are not verified fact subjects.',
                              'Selection on multi-name and no-hint groups is not a measured error rate.',
                              'Exact synthetic training-name exclusion does not eliminate aliases or pretraining overlap.',
                              'No context, identity routing, writes, history or conversation quality tested.',
                              'Linear checkpoint hash recorded here; matched training did not store it in its report.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'results': {name: data['summary'] for name, data in results.items()},
                      'excluded': len(selected) - len(usable)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
