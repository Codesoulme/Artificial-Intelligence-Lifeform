"""Paired exploratory Chinese generation audit for the gated recurrent prototype."""
import sys
sys.dont_write_bytecode = True

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import torch
from scripts.train_spora_evidence_axes import ROOT, digest
from scripts.spora_version_chat import base, local_model
from scripts.audit_spora_chat_backbones import reply
from scripts.audit_spora_gated_recurrent_e2e import construct, installed
from scripts.audit_spora_reply_preservation import REVISIONS, history_for, public_rows, public_checks
from scripts.audit_spora_local_language_boundary import BUDGET, assess


GATE = 0.05
PUBLIC_BUDGET = 128


def main(output):
    started = time.perf_counter()
    research = (ROOT / 'runs/research').resolve()
    output = output.resolve()
    if output == research or output.exists() or not output.is_relative_to(research):
        raise ValueError('Output must be a new directory under runs/research')
    ref = json.loads((research / 'axes-backbone-candidate-150-v1/result.json').read_text(encoding='utf-8'))
    cfg = ref['settings']['reference_settings']
    checkpoint, layers = Path(cfg['checkpoint']), [Path(x) for x in cfg['layers']]
    public_path = research / 'followbench-6278f4c/format_constraints_zh.json'
    sources = [checkpoint, *(p / 'attention.pt' for p in layers), public_path,
               ROOT / 'scripts/audit_spora_reply_preservation.py',
               ROOT / 'scripts/audit_spora_local_language_boundary.py',
               ROOT / 'spora/research_gated_recurrent_attention.py']
    before = {str(p): digest(p) for p in sources}
    if any(before[str(p)] != ref['source_sha256'][str(p)] for p in sources[:3]):
        raise ValueError('Model artifacts differ from reference')
    public = public_rows(public_path)
    # One pre-existing item per topic; all are repeatedly inspected development material.
    selected = [next(row for row in public if row[0] == group) for group in (7, 12, 15, 18, 22, 28)]
    torch.set_num_threads(2)
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    rows = []
    output.mkdir(parents=True, exist_ok=False)

    def save_progress():
        temporary = output / 'progress.tmp'
        temporary.write_text(json.dumps({'sources': before, 'rows': rows}, ensure_ascii=False, indent=2),
                             encoding='utf-8')
        os.replace(temporary, output / 'progress.json')

    with local_model([checkpoint, *layers], attention_mode='parent') as model:
        model.eval().requires_grad_(False)
        wrappers = construct(model, layers, digest(checkpoint))
        settings = {'device': str(model.device), 'deepseek': True, 'eos': [tokenizer.eos_token_id]}

        def generate(history, question, limit, mode):
            with installed(wrappers, mode, GATE if mode != 'parent' else 0.):
                return reply(model, tokenizer, list(history), question, limit=limit, **settings)

        for name, previous, question, required, forbidden in REVISIONS:
            outputs = {}
            for mode in ('parent', 'wrapped'):
                answer = generate(history_for(previous), question, BUDGET, mode)
                checks = assess(answer['answer'], answer['eos'], required, (*forbidden, r'\n|以下'), 65)
                outputs[mode] = {**answer, 'checks': checks, 'passed': checks['pass']}
            rows.append({'split': 'revision', 'group': name, 'previous': previous, 'question': question,
                         'outputs': outputs})
            save_progress()
            print(f'Completed revision {len(rows)}/{len(REVISIONS)}', flush=True)
        for n, (group, level, question) in enumerate(selected, 1):
            outputs = {}
            for mode in ('parent', 'wrapped'):
                answer = generate((), question, PUBLIC_BUDGET, mode)
                checks = public_checks(group, level, answer['answer'])
                outputs[mode] = {**answer, 'checks': checks,
                                 'passed': bool(answer['eos'] and all(checks.values()))}
            rows.append({'split': 'public', 'group': group, 'level': level, 'question': question,
                         'outputs': outputs})
            save_progress()
            print(f'Completed public {n}/{len(selected)}', flush=True)
    if any(digest(Path(path)) != value for path, value in before.items()):
        raise ValueError('A source changed during the comparison')
    totals = {}
    for split in ('revision', 'public'):
        counter = Counter()
        for row in (r for r in rows if r['split'] == split):
            parent, mixed = row['outputs']['parent'], row['outputs']['wrapped']
            counter.update({'cases': 1, 'parent_pass': parent['passed'], 'gated_pass': mixed['passed'],
                            'parent_eos': parent['eos'], 'gated_eos': mixed['eos'],
                            'both_pass': parent['passed'] and mixed['passed'],
                            'lost': parent['passed'] and not mixed['passed'],
                            'gained': mixed['passed'] and not parent['passed'],
                            'same_answer': parent['answer'] == mixed['answer']})
        totals[split] = dict(counter)
    result = {'scope': 'Exploratory paired generation, existing repeatedly inspected cases; no independent holdout or memory writes.',
              'gate': GATE, 'public_budget': PUBLIC_BUDGET, 'revision_budget': BUDGET,
              'sources': before, 'script_sha256': digest(Path(__file__).resolve()),
              'seconds_including_load': time.perf_counter() - started,
              'totals': totals, 'rows': rows}
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(totals, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    main(parser.parse_args().output)
