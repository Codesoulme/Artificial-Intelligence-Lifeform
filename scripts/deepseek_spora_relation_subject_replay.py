"""Research-only entity/attribute subject replay on runtime features."""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch.nn import functional as F

from scripts import deepseek_spora_runtime_chat as runtime
from scripts import deepseek_spora_duconv_dev_identity_audit as dev
from scripts import deepseek_spora_natural_span_adaptation as adaptation
from scripts import deepseek_spora_natural_span_test_audit as natural_test
from scripts.audit_p236_duconv import ARCHIVE, ARCHIVE_SHA
from scripts.deepseek_spora_general_subject_locator import extract, pack
from scripts.deepseek_spora_interleaved_natural_transaction import HEADS, SOURCE, source_paths
from scripts.deepseek_spora_joint_duconv_broad_audit import OUT as PRIOR_AUDIT, select
from scripts.deepseek_spora_joint_duconv_replay import convert_training
from scripts.deepseek_spora_joint_span_probe import SpanSelector
from scripts.deepseek_spora_near_name_duconv_audit import convert
from scripts.deepseek_spora_near_name_replay import (TRAIN_NAMES, TRAIN_TEMPLATES, HELD_NAMES,
                                                    HELD_TEMPLATES, paired_rows, score)
from scripts.deepseek_spora_runtime_natural_replay import (OUT as PARENT, check_disjoint,
                                                          summarize_dialogue)

OUT = ROOT / 'runs/deepseek-spora-relation-subject-replay-20261116'
REL_TRAIN = ('小杨', '阿方', '小吴', '阿兰', '小何', '阿华', '小陈', '阿珍')
REL_HELD = ('小唐', '阿白', '小叶', '阿涛')
TRAIN_PATTERNS = (
    ('{a}的同事{b}喜欢喝咖啡。', 'b'),
    ('{a}认识{b}，{b}最喜欢豆浆。', 'b'),
    ('{a}偏爱的饮料是茶，{b}昨天去旅行。', 'a'),
    ('{a}喜欢喝果汁，{b}在旁边读书。', 'a'),
)
HELD_PATTERNS = (
    ('{a}的朋友{b}平时爱喝牛奶。', 'b'),
    ('{a}提到{b}，原来{b}爱喝咖啡。', 'b'),
    ('{a}平常喜欢喝豆浆，{b}会去学校。', 'a'),
    ('{a}最近爱喝茶，而{b}住在广州。', 'a'),
)


def relation_rows(names, patterns):
    rows = []
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError('Expected distinct relation names')
    for index, a in enumerate(names):
        b = names[(index + 1) % len(names)]
        for template, target in patterns:
            if target not in ('a', 'b'):
                raise ValueError('Invalid target')
            text = template.format(a=a, b=b)
            name = a if target == 'a' else b
            # The final mention of the target is the syntactic subject in these cases.
            left = text.rfind(name)
            if left < 0:
                raise ValueError('Missing subject')
            rows.append({'text': text, 'label': 1, 'left': left, 'right': left + len(name),
                         'target': target, 'digest': hashlib.sha256(text.encode('utf-8')).hexdigest()})
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.manual_seed(79341)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {**source_paths(), 'archive': ARCHIVE, 'prior_audit': PRIOR_AUDIT,
             'parent': PARENT / 'head.pt', 'parent_report': PARENT / 'result.json'}
    hashes = {name: runtime.sha(path) for name, path in paths.items()}
    saved = torch.load(paths['parent'], map_location='cpu', weights_only=True)
    report = json.loads(paths['parent_report'].read_text(encoding='utf-8'))
    if (hashes['base'] != runtime.WEIGHT_SHA or hashes['archive'] != ARCHIVE_SHA
            or hashes['parent'] != report['head_sha256']
            or any(saved['source_sha256'][key] != hashes[key] for key in source_paths())):
        raise ValueError('Source provenance mismatch')
    if set(REL_TRAIN) & set(REL_HELD):
        raise ValueError('Overlapping synthetic names')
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
    dialogue_eval = select(test_lines, excluded_docs, excluded_texts, excluded_names)
    prior = json.loads(paths['prior_audit'].read_text(encoding='utf-8'))
    if [row['digest'] for row in dialogue_eval] != [row['digest'] for row in prior['results']['prior']['rows']]:
        raise ValueError('Development sample changed')
    dialogue_eval = convert([row for row in dialogue_eval if not any(name in row['text'] for name in TRAIN_NAMES)])
    dialogue_train = convert(convert_training(training, {row['text'] for row in dialogue_eval}))
    pairs = paired_rows(TRAIN_NAMES, TRAIN_TEMPLATES, diverse=True)
    held = paired_rows(HELD_NAMES, HELD_TEMPLATES, diverse=True, held_variants=True)
    relation_train = relation_rows(REL_TRAIN, TRAIN_PATTERNS)
    relation_held = relation_rows(REL_HELD, HELD_PATTERNS)
    check_disjoint(dialogue_train + pairs + relation_train, dialogue_eval + held + relation_held)
    groups = {'dialogue_train': dialogue_train, 'pairs': pairs, 'relation_train': relation_train,
              'dialogue_eval': dialogue_eval, 'held': held, 'relation_held': relation_held}
    runtime.CHECKPOINT = SOURCE
    with tempfile.TemporaryDirectory(prefix='spora-relation-') as directory:
        runtime.WORKING_CHECKPOINT = Path(directory) / 'not-created.pt'
        chat = runtime.load_chat(natural_write_heads_path=HEADS)
        data = {}
        for name, rows in groups.items():
            data[name] = extract(chat, rows)
            print(json.dumps({'part': name, 'rows': len(rows)}), flush=True)
        if runtime.WORKING_CHECKPOINT.exists():
            raise ValueError('Unexpected individual file')
    matrices = {name: pack(data[name]) for name in ('dialogue_train', 'pairs', 'relation_train')}
    width = matrices['pairs'][0].shape[-1]
    parent = SpanSelector(width).eval()
    parent.load_state_dict(saved['state'], strict=True)
    candidate = SpanSelector(width)
    candidate.load_state_dict(saved['state'], strict=True)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=.00002, weight_decay=.01)
    for _ in range(100):
        losses = []
        for x, mask, target, usable in matrices.values():
            if not bool(usable.any()):
                raise ValueError('Empty training group')
            losses.append(F.cross_entropy(candidate(x[usable], mask[usable]), target[usable]))
        loss = sum(losses) / len(losses)
        if not bool(torch.isfinite(loss)):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    candidate.eval()
    results = {'dialogue': {name: summarize_dialogue(head, data['dialogue_eval'])
                            for name, head in (('parent', parent), ('candidate', candidate))}}
    for group in ('held', 'relation_held'):
        results[group] = {}
        for name, head in (('parent', parent), ('candidate', candidate)):
            rows = score(head, data[group])
            results[group][name] = {'cases': len(rows), 'exact': sum(row['exact'] for row in rows),
                                    'representable': sum(row['representable'] for row in rows),
                                    'abstained': sum(row['selected'] is None for row in rows)}
    if any(runtime.sha(path) != hashes[name] for name, path in paths.items()):
        raise ValueError('Protected source changed')
    OUT.mkdir()
    torch.save({'state': candidate.state_dict(), 'parent_sha256': hashes['parent'],
                'source_sha256': hashes}, OUT / 'head.pt')
    result = {'results': results, 'counts': {name: len(rows) for name, rows in groups.items()},
              'usable': {name: int(value[3].sum()) for name, value in matrices.items()},
              'source_sha256': hashes, 'head_sha256': runtime.sha(OUT / 'head.pt'),
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Synthetic two-person examples use four train and four held patterns.',
                              'Held names and wording differ but share simple construction and may appear in pretraining.',
                              'Natural dialogue labels are weak and previously inspected; no independent human gold.',
                              'No no-target ambiguity training, actual identity, writes, history or language regression measured.',
                              'Candidate remains isolated and must not be treated as open-domain subject resolution.']}
    (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                     encoding='utf-8')
    print(json.dumps({'counts': result['counts'], 'usable': result['usable'],
                      'results': {group: {name: value.get('summary', value) for name, value in heads.items()}
                                  for group, heads in results.items()}}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
