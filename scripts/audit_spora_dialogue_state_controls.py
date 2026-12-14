"""Separate dialogue history, stated facts and the use of those facts in a reply."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_layer24_multiturn import summarize
from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    reply, store_json, torch, using,
)
from scripts.benchmark_spora_recurrent_dialogue import encode, exchange, grade
from spora.research_opening_exact_attention import OpeningExactAttention


REGULAR_ARMS = ('own_history', 'verified_history', 'late_verified_facts', 'facts_only')
APPROVAL_HISTORY = {
    'unconfirmed-poster': '目前照片使用授权尚未取得，发布条件包含摄影师授权。',
    'unverified-parcel': '对方尚未核实新地址。寄出前需要完成地址核实。',
}


def prior_turns(scenario, index, replies):
    turns = []
    for previous, answer in zip(scenario['turns'][:index], replies, strict=True):
        exchange(turns, previous[0], answer)
    return turns


def with_facts(facts, question):
    return f'已核对的会议或对话记录：{facts}\n\n{question}'


def build_trials(scenario, control, archived):
    index = control['target_turn'] - 1
    if not 0 < index < len(scenario['turns']) or len(archived) != len(scenario['turns']):
        raise ValueError('Expected a recorded target after at least one reply')
    if [row['question'] for row in archived] != [turn[0] for turn in scenario['turns']]:
        raise ValueError('The recorded dialogue differs from the scenario')
    question, strict_required, strict_forbidden = scenario['turns'][index]
    own = prior_turns(scenario, index, [row['answer'] for row in archived[:index]])
    fixed = prior_turns(scenario, index, control['verified_answers'])
    facts = control['facts']
    semantic = (control['semantic_required'], control['semantic_forbidden'])
    strict = (strict_required, strict_forbidden)
    trials = {
        'own_history': (own, question, semantic, strict),
        'verified_history': (fixed, question, semantic, strict),
        'late_verified_facts': (own, with_facts(facts, question), semantic, strict),
        'facts_only': ([], with_facts(facts, question), semantic, strict),
    }
    if 'read_probe' in control:
        probe = control['read_probe']
        trials['read_probe'] = (own, probe['user'], (probe['required'], probe['forbidden']), None)
    if 'counterfactual' in control:
        change = control['counterfactual']
        if question.count(change['before']) != 1 or change['after'] in question:
            raise ValueError('Expected exactly one editable evidence clause')
        opposite = question.replace(change['before'], change['after'])
        verdict = (change['required'], [])
        trials['own_counterfactual'] = (own, opposite, verdict, verdict)
        trials['fact_counterfactual'] = (own, with_facts(change['facts'], opposite), verdict, verdict)
    return trials, archived[index]


def approval_trials(scenario, control, archived):
    regular, anchor = build_trials(scenario, control, archived)
    index = control['target_turn'] - 1
    if index != 1:
        raise ValueError('The matched approval intervention replaces exactly one prior reply')
    histories = {
        'neutral': '我了解当前安排了，请继续。',
        'evidence': APPROVAL_HISTORY[scenario['name']],
        'verdict': '不可以。',
        'verified': control['verified_answers'][0],
    }
    trials = {}
    for name, text in histories.items():
        history = prior_turns(scenario, index, [text])
        for condition, arm in (('pending', 'own_history'), ('satisfied', 'own_counterfactual')):
            _, question, semantic, strict = regular[arm]
            trials[f'{name}_{condition}'] = history, question, semantic, strict
    return trials, anchor


def evaluate(decoder, tokenizer, scenarios, controls, archived, *, approvals=False):
    build = approval_trials if approvals else build_trials
    outputs = []
    for scenario in scenarios:
        name = scenario['name']
        trials, anchor = build(scenario, controls[name], archived[name]['turns'])
        arms = {}
        for arm, (history, question, semantic, strict) in trials.items():
            ids = encode(tokenizer, [*history, {'role': 'user', 'content': question}])
            if len(ids) + 64 > POSITIONS:
                raise ValueError('A dialogue exceeds the position limit')
            result = reply(decoder, tokenizer, history, question, device='cuda', deepseek=True,
                           limit=64, eos=[tokenizer.eos_token_id], expected_prompt=ids)
            if arm == 'own_history' and result['token_ids'] != anchor['token_ids']:
                raise ValueError(f'Original rollout could not be replayed for {name}')
            arms[arm] = {**result, 'history': history, 'question': question,
                         'semantic_passed': grade(result, *semantic),
                         'strict_passed': None if strict is None else grade(result, *strict)}
        outputs.append({'name': name, 'skill': scenario['skill'], 'arms': arms})
    return outputs


def scores(rows, *, approvals=False):
    names = dict.fromkeys(arm for row in rows for arm in row['arms'])
    summary = {}
    for name in names:
        records = [row['arms'][name] for row in rows if name in row['arms']]
        summary[name] = {'count': len(records), 'semantic': sum(r['semantic_passed'] for r in records),
                         'strict': sum(bool(r['strict_passed']) for r in records)}
    pairs = tuple((f'{name}_pending', f'{name}_satisfied') for name in ('neutral', 'evidence', 'verdict', 'verified')
                  ) if approvals else (('own_history', 'own_counterfactual'),
                                       ('late_verified_facts', 'fact_counterfactual'))
    for base, changed in pairs:
        outcomes = [row['arms'] for row in rows if changed in row['arms']]
        summary[f'{changed}_pairs'] = {'count': len(outcomes), 'semantic': sum(
            item[base]['semantic_passed'] and item[changed]['semantic_passed'] for item in outcomes)}
    return summary


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    files = (args.checkpoint, *(MODEL / name for name in FILES),
             *(folder / name for folder in (args.layer22, args.layer24)
               for name in ('attention.pt', 'comparison.json')),
             Path('spora/research_opening_exact_attention.py'), Path('spora/research_recurrent_decode.py'))
    mode_names = ('layer22', 'bounded')
    paths = (*files, args.scenarios, args.controls, Path(__file__),
             *(args.reference / f'{key}.json' for key in ('result', *mode_names)))
    sources = {path: digest(path) for path in paths}
    prior = json.loads((args.reference / 'result.json').read_text(encoding='utf-8'))
    pinned = {Path(path).resolve(): sha for path, sha in prior['sources'].items()}
    if any(pinned.get(path.resolve()) != sources[path] for path in (*files, args.scenarios)):
        raise ValueError('The diagnostic used different input data, weights or layer code')
    scenarios = json.loads(args.scenarios.read_text(encoding='utf-8'))
    controls = {row['name']: row for row in json.loads(args.controls.read_text(encoding='utf-8'))}
    if set(controls) != {row['name'] for row in scenarios}:
        raise ValueError('State controls and scenarios must match')
    if args.approval_history_pairs:
        scenarios = [row for row in scenarios if row['name'] in APPROVAL_HISTORY]
        if {row['name'] for row in scenarios} != set(APPROVAL_HISTORY):
            raise ValueError('Expected both approval scenarios')
    build = approval_trials if args.approval_history_pairs else build_trials
    archived = {}
    for name in mode_names:
        rows = json.loads((args.reference / f'{name}.json').read_text(encoding='utf-8'))['rows']
        if summarize(rows) != prior['summary'][name]:
            raise ValueError('The reference rows disagree with their summary')
        archived[name] = {row['name']: row for row in rows}
        for scenario in scenarios:
            control = controls[scenario['name']]
            trials, _ = build(scenario, control, archived[name][scenario['name']]['turns'])
            for _, _, semantic, strict in trials.values():
                for pattern in (*semantic[0], *semantic[1], *(strict[0] + strict[1] if strict else [])):
                    re.compile(pattern)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    args.output.mkdir(parents=True, exist_ok=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(layers) != (22, 24):
        raise ValueError('Expected the fixed layer-22 and layer-24 candidates')
    block, source = layers[24]
    opening = OpeningExactAttention(source.source, source.core, include_far=source.include_far,
                                    history_projection=source.history_projection).eval()
    layouts = {'layer22': {22: layers[22]}, 'bounded': {22: layers[22], 24: (block, opening)}}
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('The frozen individual differs from the archived run')
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    summaries = {}
    for name, layout in layouts.items():
        with using(layout, 'recurrent'):
            rows = evaluate(decoder, tokenizer, scenarios, controls, archived[name],
                            approvals=args.approval_history_pairs)
        summaries[name] = scores(rows, approvals=args.approval_history_pairs)
        store_json(args.output / f'{name}.json', {'rows': rows, 'summary': summaries[name]})
        print(name, summaries[name], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('A protected source or individual changed')
    store_json(args.output / 'result.json', {'summary': summaries, 'regular_arms': REGULAR_ARMS,
                                            'approval_history_pairs': args.approval_history_pairs,
                                            'sources': {str(path): sha for path, sha in sources.items()},
                                            'individual_sha256': identity, 'seconds': perf_counter() - start,
                                            'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'layer24', 'scenarios', 'controls', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--approval-history-pairs', action='store_true')
    main(parser.parse_args())
