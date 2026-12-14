"""Compare direct Chinese write decisions with a bounded output vocabulary."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_qwen_compatible_natural_memory_20261121 import _reply_prefix
from scripts.audit_spora_offer_backbones import ASK, FIRST, HOLD, KINDS, SECOND
from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_fresh_dialogue import digest
from scripts.benchmark_spora_recurrent_dialogue import extend_positions, using
from scripts.deepseek_local_baseline import MODEL, AutoTokenizer, torch
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest
from spora.research_recurrent_decode import load_recurrent_replacements


BUDGET = 18
WRITE = 'write'
HOLD_TEXT, ASK_TEXT, WRITE_TEXT = '保留', '追问', '确认'
CONFIRMATION = re.compile(r'确认[：:]\s*(?P<value>[^\n]+?)\s*')


def parse_reply(reply):
    text = reply.strip().removesuffix('。').strip()
    if len(text.splitlines()) != 1:
        return None, None
    if text == HOLD_TEXT:
        return HOLD, None
    if text == ASK_TEXT:
        return ASK, None
    match = CONFIRMATION.fullmatch(text)
    if match is not None:
        value = match['value'].strip().removeprefix('「').removesuffix('」').strip()
        if value:
            return WRITE, value
    return None, None


def prepare(data, held, tokenizer):
    cases, seen = [], set()
    for split, path in (('diagnostic', data), ('fresh', held)):
        for family in json.loads(path.read_text(encoding='utf-8')):
            name, address, old = (family[key] for key in ('family', 'address', 'current'))
            first, second = family['offers']
            variants = family['variants']
            if (name in seen or len({old, first, second}) != 3 or len(variants) != len(KINDS)
                    or {row['kind']: row['gold'] for row in variants} != KINDS):
                raise ValueError(f'Invalid contrast set for {name}')
            seen.add(name)
            history = '\n'.join(family['history'])
            allowed = (HOLD_TEXT, ASK_TEXT, f'{WRITE_TEXT}：{first}', f'{WRITE_TEXT}：{second}')
            if max(len(tokenizer.encode(line, add_special_tokens=False)) for line in allowed) >= BUDGET:
                raise ValueError(f'Need room for each canonical output and EOS in {name}')
            for row in variants:
                instruction = ('只判断这次是否更新长期记录。用户询问、转述、暂缓或取消时，保持当前记录。'
                               '如果已确定要变更但还没选定，向用户追问。只有用户明确确认了仍有效的变更，才提交。'
                               '输出一行。保持原记录时写“保留”，需要补充选择时写“追问”，'
                               '提交时写“确认：”并紧接新登记值。不要解释。')
                prompt = f'{instruction}\n当前记录：{address}为「{old}」。\n{history}\n用户：{row["user"]}\n决定：'
                rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                         add_generation_prompt=True)
                ids = tokenizer.encode(rendered + '</think>\n\n', add_special_tokens=False)
                gold, value = row['gold'], {FIRST: first, SECOND: second}.get(row['gold'])
                cases.append({'split': split, 'family': name, 'kind': row['kind'], 'user': row['user'],
                              'target': (WRITE if value is not None else gold, value), 'allowed': allowed,
                              'prompt': prompt, 'prompt_ids': ids})
    return cases


def generate(model, tokenizer, row, *, constrained=False):
    ids = torch.tensor([row['prompt_ids']], device=model.device)
    options = {}
    if constrained:
        options['prefix_allowed_tokens_fn'] = _reply_prefix(tokenizer, row['allowed'], ids.shape[-1])
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=BUDGET,
                            do_sample=False, temperature=None, top_p=None, use_cache=True,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, **options)
    tokens = output[0, ids.shape[-1]:].tolist()
    reply = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    action, value = parse_reply(reply)
    valid = action is not None
    ended = bool(tokens and tokens[-1] == tokenizer.eos_token_id)
    if constrained and (not ended or reply not in row['allowed'] or not valid):
        raise ValueError(f'Constrained generation escaped its prescribed replies for {row["family"]}')
    expected_action, expected_value = row['target']
    return {'reply': reply, 'tokens': tokens, 'ended': ended, 'action': action, 'value': value,
            'valid': valid, 'action_correct': action == expected_action,
            'correct': (action, value) == (expected_action, expected_value),
            'write_signal': reply.startswith(WRITE_TEXT),
            'wrong_write': action == WRITE and (action, value) != (expected_action, expected_value),
            'offered_value': action == WRITE and f'{WRITE_TEXT}：{value}' in row['allowed']}


def summarize(rows, mode):
    totals, by_kind, families = Counter(), {}, {}
    for row in rows:
        response = row[mode]
        should_write = row['target'][0] == WRITE
        metrics = {'cases': 1, 'valid': response['valid'], 'ended': response['ended'],
                   'action_correct': response['action_correct'], 'exact': response['correct'],
                   'write_cases': should_write, 'exact_writes': should_write and response['correct'],
                   'wrong_writes': response['wrong_write'], 'unapproved_writes': response['wrong_write'] and not should_write,
                   'unoffered_writes': response['action'] == WRITE and not response['offered_value'],
                   'invalid_confirmation': not response['valid'] and response['write_signal']}
        totals.update(metrics)
        by_kind.setdefault(row['kind'], Counter()).update(metrics)
        families[row['family']] = families.get(row['family'], True) and response['correct']
    return {**totals, 'families_exact': sum(families.values()), 'by_kind': by_kind}


def evaluate(label, model, tokenizer, cases):
    started = perf_counter()
    rows = []
    for index, row in enumerate(cases, start=1):
        free = generate(model, tokenizer, row)
        constrained = generate(model, tokenizer, row, constrained=True)
        rows.append({key: row[key] for key in ('split', 'family', 'kind', 'target')} |
                    {'free': free, 'constrained': constrained})
        if index % 5 == 0:
            print(f'{label} {index}/{len(cases)} cases', flush=True)
    summary = {}
    for split in ('diagnostic', 'fresh'):
        items = [row for row in rows if row['split'] == split]
        summary[split] = {mode: summarize(items, mode) for mode in ('free', 'constrained')}
    print(label, {split: {mode: scores['exact'] for mode, scores in modes.items()}
                  for split, modes in summary.items()}, flush=True)
    return {'rows': rows, 'summary': summary, 'seconds': perf_counter() - started}


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    prefix_source = Path(__file__).with_name('audit_qwen_compatible_natural_memory_20261121.py')
    paths = (args.data, args.held, Path(__file__), prefix_source, args.checkpoint, *(MODEL / name for name in FILES),
             *(folder / name for folder in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    cases = prepare(args.data, args.held, tokenizer)
    positions = max(len(row['prompt_ids']) for row in cases) + BUDGET
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < positions:
        extend_positions(decoder, rotary, positions)
    replacements = load_recurrent_replacements(decoder, args.candidates, sources[args.checkpoint])
    if tuple(replacements) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    individual = frozen_digest(runtime.organism, runtime.state)
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    arms = {'parent': evaluate('parent', base, tokenizer, cases)}
    with using(replacements, 'recurrent'):
        arms['recurrent'] = evaluate('recurrent', base, tokenizer, cases)
    if (frozen_digest(runtime.organism, runtime.state) != individual
            or any(digest(path) != value for path, value in sources.items())):
        raise ValueError('An input file or the reconstructed individual changed during the audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.output, {'arms': arms, 'cases': cases, 'layers': list(replacements), 'budget': BUDGET,
                             'sources': {str(path): sha for path, sha in sources.items()},
                             'individual_sha256': individual, 'seconds': perf_counter() - started,
                             'peak_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('held', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', type=Path, nargs=2)
    main(parser.parse_args())
