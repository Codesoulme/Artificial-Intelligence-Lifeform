"""Compare split lookup and joint generation for swapped dialogue roles."""

import argparse
import re
from pathlib import Path
from time import perf_counter
from unicodedata import normalize

from scripts.audit_spora_chat_backbones import FILES, reply
from scripts.audit_spora_fresh_dialogue import digest
from scripts.benchmark_spora_recurrent_dialogue import encode, extend_positions, using
from scripts.deepseek_local_baseline import MODEL, AutoTokenizer, torch
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest
from spora.research_recurrent_decode import load_recurrent_replacements


POSITIONS = 2048
BUDGET = 64
SCENES = (
    ('设备交接', ('取货', '验收'), ('桐湖站', '北沙馆', '槐灯楼'), 0),
    ('档案归还', ('借阅', '归还'), ('雨池街', '望舟台', '竹环馆'), 1),
    ('乐团安排', ('彩排', '演出'), ('鹿桐楼', '明岚馆', '云草厅'), 1),
    ('班组活动', ('集合', '拍照'), ('青砾亭', '潮叶楼', '木环台'), 0),
)


def paired_cases():
    for scene, roles, places, changed_slot in SCENES:
        for reverse in (False, True):
            order = roles[::-1] if reverse else roles
            placements = '，'.join(f'{role}在{place}' for role, place in zip(order, places[:2], strict=True))
            edited, kept = order[changed_slot], order[1 - changed_slot]
            update = f'{edited}改到{places[2]}，{kept}照旧。'
            latest = {edited: places[2], kept: places[1 - changed_slot]}
            history = [{'role': 'user', 'content': f'帮我写一句安排，{placements}。'},
                       {'role': 'assistant', 'content': placements + '。'},
                       {'role': 'user', 'content': update},
                       {'role': 'assistant', 'content': '收到。'}]
            label, other = roles
            joint = f'用一句话告诉同伴{label}和{other}各在哪。'
            schema = f'只按「{label}=地点；{other}=地点」给出两项现行安排。'
            resolved = f'已经确认的安排是{label}在{latest[label]}，{other}在{latest[other]}。{joint}'
            yield {'scene': scene, 'reverse': reverse, 'roles': roles, 'places': places, 'history': history,
                   'changed': edited, 'kept': kept, 'expected': latest, 'stale': places[changed_slot],
                   'joint': joint, 'structured': schema, 'resolved': resolved}


def grade(response, case, roles):
    text = normalize('NFKC', response['answer'])
    text = re.sub(r'\s+', '', text)
    places = case['places']
    present = {place for place in places if place in text}
    if len(roles) == 1:
        observed = {roles[0]: sorted(present)}
    else:
        clauses = re.split(r'[,，;；。！!？?]+', text)
        observed = {role: sorted({place for clause in clauses if role in clause
                                  for place in places if place in clause}) for role in roles}
    correct = {role: observed[role] == [case['expected'][role]] for role in roles}
    stale = case['stale'] in present
    all_current = all(case['expected'][role] in present for role in roles)
    return {'observed': observed, 'correct': correct, 'stale': stale, 'current_values': all_current,
            'passed': all(correct.values()) and not stale and response['eos']}


def evaluate(label, model, tokenizer, cases):
    def run(case, question, history, roles):
        input_ids = encode(tokenizer, [*history, {'role': 'user', 'content': question}])
        if len(input_ids) + BUDGET > POSITIONS:
            raise ValueError('A complete conversation exceeds the shared position budget')
        result = reply(model, tokenizer, history, question, device='cuda', deepseek=True, limit=BUDGET,
                       eos=[tokenizer.eos_token_id], expected_prompt=input_ids)
        return {'question': question, **result, 'score': grade(result, case, roles)}

    rows = []
    for case in cases:
        roles, history = case['roles'], case['history']
        split = {role: run(case, f'{role}现在在哪里？只说这个地点名。', history, (role,)) for role in roles}
        joint = {'free': run(case, case['joint'], history, roles),
                 'labelled': run(case, case['structured'], history, roles),
                 'given_state': run(case, case['resolved'], [], roles)}
        rows.append({'case': case, 'split': split, 'joint': joint})
        print(label, case['scene'], case['reverse'],
              {k: v['score']['passed'] for k, v in (*split.items(), *joint.items())}, flush=True)

    summary = {mode: {key: sum(row['joint'][mode]['score'][key] for row in rows)
                      for key in ('passed', 'current_values', 'stale')} for mode in rows[0]['joint']}
    split_both = [all(probe['score']['passed'] for probe in row['split'].values()) for row in rows]
    summary['split'] = {'both': sum(split_both), 'one_per_role': {
        position: sum(row['split'][row['case'][position]]['score']['passed'] for row in rows)
        for position in ('changed', 'kept')},
        'both_but_free_fails': sum(found and not row['joint']['free']['score']['passed']
                                   for row, found in zip(rows, split_both, strict=True))}
    summary['paired'] = {mode: sum(all(row['joint'][mode]['score']['passed'] for row in rows
                                      if row['case']['scene'] == scene) for scene, *_ in SCENES)
                         for mode in rows[0]['joint']}
    return {'summary': summary, 'rows': rows}


@torch.inference_mode()
def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = (Path(__file__), args.checkpoint, *(MODEL / name for name in FILES),
             *(folder / name for folder in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    individual = frozen_digest(runtime.organism, runtime.state)
    layers = load_recurrent_replacements(decoder, args.candidates, sources[args.checkpoint])
    if tuple(layers) != (19, 22):
        raise ValueError('The established comparison requires verified layer 19 and 22 weights')
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    cases = list(paired_cases())
    arms = {}
    for label, layout in (('parent', {}), ('layer22', {22: layers[22]}), ('dual', layers)):
        with using(layout, 'recurrent'):
            result = evaluate(label, decoder, tokenizer, cases)
        store_json(args.output / f'{label}.json', result)
        arms[label] = result['summary']
    if (frozen_digest(runtime.organism, runtime.state) != individual
            or any(digest(path) != value for path, value in sources.items())):
        raise ValueError('A protected file or individual changed during evaluation')
    store_json(args.output / 'result.json', {'arms': arms, 'sources': {str(path): sha for path, sha in sources.items()},
               'individual_sha256': individual, 'seconds': perf_counter() - started,
               'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'budget': BUDGET, 'positions': POSITIONS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', type=Path, nargs=2)
    main(parser.parse_args())
