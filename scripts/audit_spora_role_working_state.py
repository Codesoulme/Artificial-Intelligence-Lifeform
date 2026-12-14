"""Test whether swapping fast weights can change two role assignments without changing the prompt."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_composition_training import encode as encode_actions
from scripts.audit_spora_dual_version_reply import fit_from_features, reply
from scripts.audit_spora_fast_weight_lexical_write import SOURCE, compress_dimension, tokens
from scripts.audit_spora_revision_slot_binding import (
    MODEL, AutoTokenizer, digest, extend_positions, frozen_digest, grade, load_full_streamed, load_integrated_runtime,
    load_recurrent_replacements, paired_cases, torch, using,
)
from scripts.audit_spora_version_coverage import write_fresh
from scripts.audit_spora_versioned_memory_generation import frozen_features, read_versions
from scripts.train_qwen_counterfactual_reply_20261122 import HELD, evaluate as read_persistent, records
from scripts.train_spora_recurrent_counterfactual import store_json
from scripts.train_spora_revision_roles import counterbalance
from scripts.train_spora_revision_slot_binding import TRAIN_SCENES, QUESTIONS
from spora.language_training import atomic_save
from spora.research_role_working_state import RoleDescriptorEmbedding, RoleWorkingState
from spora.research_ttt_ntp import LowRankFastWeight
from spora.research_versioned_memory_pointer import VersionReplyActions


BUDGET = 48
SEED = 42206
UNRELATED = ('换个话题，只说太阳从哪边升起。', '用一句话说怎样把纸箱保持干燥。')


def supervise(tokenizer, held, *, copy_role):
    held_words = {word for case in held for word in (*case['roles'], *case['places'])}
    rows, pairs = [], []
    for roles, locations, _ in TRAIN_SCENES:
        if held_words.intersection((*roles, *locations)):
            raise ValueError('A held role or place reappeared in training')
        first, second = roles
        for question in QUESTIONS:
            prompt = question.format(a=first, b=second)
            for pair in (locations[:2], locations[1:]):
                if copy_role:
                    bindings = tuple(f'{role}在{value}' for role, value in zip(roles, pair, strict=True))
                    rows.append(encode_actions(tokenizer, prompt, (0, '，', 1, '。'), bindings, '', max_copy_tokens=12))
                else:
                    rows.append(encode_actions(tokenizer, prompt, (first + '在', 0, '，' + second + '在', 1, '。'), pair, ''))
                pairs.append(roles)
    return rows, pairs


def make_head(model, tokenizer, scaffold, role_order):
    embedding = model.get_input_embeddings().weight.detach()
    vectors = torch.stack([embedding[tokens(tokenizer, role)].float().mean(dim=0) for role in role_order]).cpu()
    head = VersionReplyActions(model.config.hidden_size, scaffold, slots=2,
                               field_count=len(role_order), shared_role_pointer=True)
    head.fields = RoleDescriptorEmbedding(vectors)
    return head


def encode_locations(model, tokenizer, columns, settings, places):
    events = {'site': tuple((place, place) for place in places)}
    bank = write_fresh(model, tokenizer, columns, layer=settings['layers'][0], eta=settings['eta'],
                       ridge=settings['ridge'], events=events, facts={'site': '\n{value}'}, minimum_tokens=1)
    return {place: LowRankFastWeight(*bank[place][0]) for place in places}


def generate(model, tokenizer, head, question, state, role_order, codebook, *, copy_role, history=()):
    entries = dict(state.entries)
    roles = tuple(entries)
    if not entries:
        return reply(model, tokenizer, head, question, (None, None), max_new_tokens=BUDGET, history=history)
    values = read_versions({role: [(value.keys, value.values)] for role, value in entries.items()}, codebook)
    indices = torch.tensor([role_order.index(role) for role in roles], device=model.device)
    if copy_role:
        for role in roles:
            binding = f'{role}在{tokenizer.decode(values[role][0].tolist())}'
            values[role] = [torch.tensor(tokens(tokenizer, binding), device=model.device)]
    return reply(model, tokenizer, head, question, tuple(values[role][0] for role in roles), field_ids=indices,
                 max_new_tokens=BUDGET, history=history)


def audit(model, tokenizer, head, cases, role_order, writer, *, copy_role):
    embedding = model.get_input_embeddings().weight.detach()
    columns = compress_dimension(embedding.shape[1]).to(model.device)
    codebook = F.normalize(embedding.index_select(1, columns).float(), dim=-1)
    basis = encode_locations(model, tokenizer, columns, writer, sorted({place for c in cases for place in c['places']}))
    tensors = read_versions({name: [(w.keys, w.values)] for name, w in basis.items()}, codebook)
    if any(tokenizer.decode(value[0].tolist()) != name for name, value in tensors.items()):
        raise ValueError('A low-rank write did not exactly recover its location')
    out = []
    for case in cases:
        a, b = case['roles']
        expected = case['expected']
        changed = case['changed']
        original = RoleWorkingState().update({role: basis[case['stale'] if role == changed else place]
                                             for role, place in expected.items()})
        current = original.update({changed: basis[expected[changed]]})
        if dict(current.entries)[case['kept']] is not dict(original.entries)[case['kept']]:
            raise ValueError('An isolated revision changed the other role')
        swaps = {a: expected[b], b: expected[a]}
        swapped = current.update({role: basis[place] for role, place in swaps.items()})
        reverse = RoleWorkingState(tuple(reversed(current.entries)))
        conditions = {'correct': (current, (), expected), 'swapped': (swapped, (), swaps),
                      'reordered': (reverse, (), expected), 'cleared': (RoleWorkingState(), (), expected),
                      'with_history': (current, case['history'], expected)}
        outputs = {}
        if any(place in case['joint'] for place in case['places']):
            raise ValueError('A held location leaked into the bare prompt')
        for label, (state, history, target) in conditions.items():
            reply_out = generate(model, tokenizer, head, case['joint'], state, role_order, codebook,
                                 copy_role=copy_role, history=history)
            reply_out['eos'] = reply_out['token_ids'][-1:] == [tokenizer.eos_token_id]
            used = grade(reply_out, {**case, 'expected': target}, case['roles'])
            outputs[label] = {**reply_out, 'score': used}
        out.append({'case': case, 'outputs': outputs})
        print(case['scene'], case['reverse'], {k: v['score']['passed'] for k, v in outputs.items()}, flush=True)
    unrelated = []
    for question in UNRELATED:
        direct = reply(model, tokenizer, head, question, (None, None), max_new_tokens=BUDGET)
        absent = generate(model, tokenizer, head, question, RoleWorkingState(), role_order, codebook, copy_role=copy_role)
        unrelated.append({'question': question, 'direct': direct, 'cleared': absent, 'same': direct == absent})
    scores = {mode: sum(row['outputs'][mode]['score']['passed'] for row in out) for mode in conditions}
    scores['state_swap_both_correct'] = sum(all(row['outputs'][key]['score']['passed'] for key in ('correct', 'swapped'))
                                            for row in out)
    scores['state_swap_changes_output'] = sum(row['outputs']['correct']['token_ids'] != row['outputs']['swapped']['token_ids']
                                              for row in out)
    scores['reorder_same_output'] = sum(row['outputs']['correct']['token_ids'] == row['outputs']['reordered']['token_ids']
                                       for row in out)
    scores['cleared_recovers_held_place'] = sum(any(place in row['outputs']['cleared']['answer']
                                                   for place in row['case']['places']) for row in out)
    return {'scores': scores, 'rows': out, 'unrelated': unrelated, 'verified_writes': len(basis)}


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    writer_path = SOURCE / 'adapters.pt'
    paths = (Path(__file__), Path(__file__).parents[1] / 'spora/research_role_working_state.py',
             Path(__file__).with_name('audit_spora_composition_training.py'),
             args.checkpoint, writer_path, *(MODEL / name for name in FILES),
             *(args.layer22 / name for name in ('attention.pt', 'comparison.json')))
    sources = {str(path): digest(path) for path in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    cases = list(paired_cases())
    rows, roles = supervise(tokenizer, cases, copy_role=args.copy_role)
    role_order = tuple(sorted({role for pair in roles for role in pair} | {role for row in cases for role in row['roles']}))
    scaffold = sorted({token for _, _, actions, _ in rows for kind, token in actions if kind == 'text'})
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, model, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    identity = frozen_digest(runtime.organism, runtime.state)
    layer = load_recurrent_replacements(decoder, (args.layer22,), sources[str(args.checkpoint)])
    if tuple(layer) != (22,):
        raise ValueError('Expected the established single-layer candidate')
    writer = torch.load(writer_path, map_location='cpu', weights_only=True)
    torch.cuda.empty_cache()
    model.lm_head.to(model.device)
    torch.cuda.reset_peak_memory_stats()
    with using(layer, 'recurrent'):
        memory = records(runtime.organism, HELD)
        before = read_persistent(decoder, tokenizer, runtime.organism, memory)
        features, lengths = frozen_features(model, tokenizer, rows)
        expanded, ordered_roles, features, lengths = counterbalance(rows, roles, features, lengths)
        field_ids = torch.tensor([[role_order.index(role) for role in pair] for pair in ordered_roles])
        head = make_head(model, tokenizer, scaffold, role_order)
        fit_from_features(head, expanded, args.steps, features, lengths, field_ids=field_ids)
        weights = args.output / 'head.pt'
        atomic_save({'weights': head.state_dict(), 'sources': sources, 'individual_sha256': identity,
                     'copy_role': args.copy_role}, weights)
        loaded = make_head(model, tokenizer, scaffold, role_order)
        loaded.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True)['weights'], strict=True)
        loaded.to(model.device).eval().requires_grad_(False)
        with torch.inference_mode():
            results = audit(model, tokenizer, loaded, cases, role_order, writer, copy_role=args.copy_role)
            after = read_persistent(decoder, tokenizer, runtime.organism, memory)
    if (identity != frozen_digest(runtime.organism, runtime.state)
            or any(digest(path) != sources[str(path)] for path in paths)):
        raise ValueError('The research work changed an input or the existing individual')
    store_json(args.output / 'result.json', {**results, 'training_views': len(expanded), 'steps': args.steps,
               'copy_role': args.copy_role,
               'persistent_before': before, 'persistent_after': after, 'persistent_unchanged': before == after,
               'head_sha256': digest(weights), 'sources': sources, 'individual_sha256': identity,
               'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})
    print(results['scores'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint', 'layer22', 'output'):
        cli.add_argument(argument, type=Path)
    cli.add_argument('--steps', type=int, default=240)
    cli.add_argument('--copy-role', action='store_true', help='Copy each complete role-place binding as one action')
    main(cli.parse_args())
