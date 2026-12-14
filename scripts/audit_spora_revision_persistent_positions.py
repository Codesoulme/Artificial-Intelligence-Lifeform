"""Test if paired persistent fields repair placement-dependent revision failures."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_revision_evidence_positions import POSITIONS, build_prompts
from scripts.audit_spora_revision_version_state import (
    FIELDS, OLD_DAY, SLOT_TYPES, WRITER_SOURCE, VersionQuery, VersionReplyActions, VersionStore,
    WorkingTurnState, compress_dimension, effective_state, generate_versions,
)
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, AutoTokenizer, encode, extend_positions, frozen_digest, load_full_streamed, load_integrated_runtime,
    settings_for, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from scripts.train_spora_revision_composition import factual_roles_correct, grade_use
from spora.research_recurrent_decode import load_recurrent_replacements


VERSIONS = {'current': 'new', 'old': 'old'}


def protect_prior_inputs(prior):
    for name, digest in prior['sources'].items():
        if sha(Path(name)) != digest:
            raise ValueError(f'Previous positions result uses different inputs: {name}')


def key(row):
    placement = row['placement']
    return row['case'], row['variant'], placement['new'], placement['keep']


def paired_cases(tokenizer, prior):
    rows = [row for row in build_prompts(tokenizer) if row['key'] == 'both'
            and len(set(FIELDS[row['case']])) == 2]
    for source in prior['arms'].values():
        expected = {key(row): row for row in source['rows'] if row['key'] == 'both'}
        for row in rows:
            old = expected[key(row)]
            if (old['question'] != row['question'] or old['values'] != row['values']
                    or old['distance'] != row['distance'] or old['prompt_tokens'] != len(row['ids'])):
                raise ValueError('A matched context changed from the previous run')
    return rows


def decode_states(store, tokenizer, codebook, cases):
    banks = {}
    catalog = store.catalog()
    for case in cases:
        identity = case['case'], case['variant']
        if identity in banks:
            continue
        states = {
            'current': effective_state(store, catalog, codebook, case, VersionQuery('current')),
            'old': effective_state(store, catalog, codebook, case, VersionQuery('as_of', OLD_DAY)),
            'empty': WorkingTurnState(),
        }
        rendered = {version: [tokenizer.decode(states[version].slots[SLOT_TYPES.index(field)])
                              for field in FIELDS[case['case']]] for version in VERSIONS}
        for version, field in VERSIONS.items():
            if rendered[version] != [case['values'][field], case['values']['keep']]:
                raise ValueError(f'Unexpected reconstructed state for {identity} {version}')
        banks[identity] = states, rendered
    return banks


def masked(tokenizer, case):
    history = []
    for turn in case['history']:
        text = turn['content']
        for value in case['values'].values():
            text = text.replace(value, '〔略〕')
        history.append({**turn, 'content': text})
    ids = encode(tokenizer, [*history, {'role': 'user', 'content': case['question']}])
    if any(value in tokenizer.decode(ids) for value in case['values'].values()):
        raise ValueError('A stored value remains in the visible prompt')
    return {**case, 'history': history, 'ids': ids}


def evaluate_layout(decoder, tokenizer, reader, selected, banks, baseline):
    settings = settings_for(decoder, tokenizer, 48) | dict(require_coverage=True, complete_on_eos=True,
                                                           question_only=False)
    counts, rows = {}, []
    for label, original in selected:
        case = masked(tokenizer, original) if label == 'masked' else original
        states, reconstructed = banks[case['case'], case['variant']]
        answers = generate_versions(decoder, tokenizer, settings, reader, states, case)
        grade_use(case, answers)
        empty = answers['empty']
        empty['use'] = factual_roles_correct(case, case['values']['new'], empty)
        if empty['copied'] or (label == 'visible' and empty['token_ids'] != baseline[key(case)]['token_ids']):
            raise ValueError('Empty state differs from the matched ordinary dialogue baseline')
        group = 'masked_far' if label == 'masked' else '/'.join(key(case)[2:])
        count = counts.setdefault(group, Counter())
        count.update(cases=1, empty_current_roles=empty['use'], empty_current_values=empty['passed'],
                     empty_any_value=any(empty['mentions'].values()),
                     both_version_roles=all(answers[v]['use'] for v in VERSIONS))
        for version, field in VERSIONS.items():
            result = answers[version]
            count.update({f'{version}_roles': result['use'], f'{version}_values': result['passed'],
                          f'{version}_eos': result['eos'], f'{version}_foil': result['mentions']['old' if field == 'new' else 'new'],
                          f'{version}_both_copied': {entry['slot'] for entry in result['copied']} == {0, 1}})
        rows.append({'case': case['case'], 'variant': case['variant'], 'group': group, 'question': case['question'],
                     'prompt_tokens': len(case['ids']), 'values': case['values'], 'reconstructed': reconstructed,
                     'answers': answers})
        if len(rows) % 4 == 0:
            print(f'Scored {len(rows)}/{len(selected)} pairs', flush=True)
    return {'rows': rows, 'summary': counts}


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    torch.set_num_threads(2)
    prior = json.loads(args.positions.read_text(encoding='utf-8'))
    protect_prior_inputs(prior)
    archive = args.archive / 'versions.sqlite'
    writer = WRITER_SOURCE / 'adapters.pt'
    recipe, head_path = args.composer / 'result.json', args.composer / 'short.pt'
    archive_report = args.archive / 'result.json'
    paths = (Path(__file__), args.positions, archive_report, archive, writer, recipe, head_path, args.checkpoint,
             *(MODEL / filename for filename in FILES),
             *(directory / name for directory in args.layers for name in ('attention.pt', 'comparison.json')))
    sources = {str(path.resolve()): sha(path) for path in paths}
    lookup = lambda path: sources[str(path.resolve())]
    composer = json.loads(recipe.read_text(encoding='utf-8'))
    original = json.loads(archive_report.read_text(encoding='utf-8'))
    archive_links = {Path(path).resolve(): digest for path, digest in composer['sources'].items()}
    if (composer['results']['short']['head_sha256'] != lookup(head_path)
            or any(archive_links[path.resolve()] != lookup(path) for path in (args.checkpoint, archive, writer))):
        raise ValueError('Archive, writer, parent weights or composer differ from the training report')
    expected = {Path(path).resolve(): digest for path, digest in prior['sources'].items()}
    if any(expected.get(path.resolve()) != lookup(path) for path in (args.checkpoint,
           *(directory / 'attention.pt' for directory in args.layers))):
        raise ValueError('Layer artifacts differ from the paired ordinary dialogue comparison')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    cases = paired_cases(tokenizer, prior)
    if len(cases) != 32:
        raise ValueError('Expected eight supported dialogues across all four placements')
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    base.lm_head.to(base.device)
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(report['individual_sha256'] != identity for report in (prior, composer, original)):
        raise ValueError('The version and dialogue controls must use the same individual')
    replacements = load_recurrent_replacements(decoder, args.layers, lookup(args.checkpoint))
    if tuple(replacements) != (19, 22, 24):
        raise ValueError('Expected the same two layouts as the positions comparison')
    weights = torch.load(head_path, weights_only=True, map_location='cpu')
    reader = VersionReplyActions(base.config.hidden_size, weights['scaffold_tokens'], slots=2)
    reader.load_state_dict(weights, strict=True)
    reader.to(base.device).eval().requires_grad_(False)
    embedding = base.get_input_embeddings().weight.detach()
    columns = compress_dimension(embedding.shape[1]).to(embedding.device)
    codebook = F.normalize(embedding.index_select(1, columns).float(), dim=-1)
    binding = sha256(json.dumps((identity, lookup(writer), lookup(args.checkpoint))).encode()).hexdigest()
    with TemporaryDirectory(prefix='spora-version-positions-') as stage:
        snapshot = Path(stage) / 'versions.sqlite'
        with closing(sqlite3.connect(archive.resolve().as_uri() + '?mode=ro', uri=True)) as source, \
                closing(sqlite3.connect(snapshot)) as target:
            source.backup(target)
        with VersionStore(snapshot, binding) as store:
            banks = decode_states(store, tokenizer, codebook, cases)
    del codebook
    torch.cuda.empty_cache()
    fixed = [(name, case) for name in ('visible', 'masked') for case in cases
             if name == 'visible' or key(case)[2:] == ('far', 'far')]
    far_retained = [('visible', case) for case in cases if case['placement']['keep'] == 'far']
    results = {}
    torch.cuda.reset_peak_memory_stats()
    for name, layout, prompts in (('two_layers', {i: replacements[i] for i in (19, 22)}, fixed),
                                  ('three_layers', replacements, far_retained)):
        begin = perf_counter()
        baseline = {key(row): row for row in prior['arms'][name]['rows'] if row['key'] == 'both'}
        print(f'Evaluating {name}', flush=True)
        with using(layout, 'recurrent'):
            results[name] = evaluate_layout(decoder, tokenizer, reader, prompts, banks, baseline)
        results[name]['seconds'] = perf_counter() - begin
        print(name, results[name]['summary'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(sha(Path(path)) != val for path, val in sources.items()):
        raise ValueError('An input or the source individual changed during the audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.output, {'arms': results, 'individual_sha256': identity, 'sources': sources,
                             'seconds': perf_counter() - started, 'peak_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('positions', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('composer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=3)
    main(parser.parse_args())
