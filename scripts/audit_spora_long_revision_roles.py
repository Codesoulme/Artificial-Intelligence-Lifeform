"""Ablate role labels on matched long dialogue and versioned tensor values."""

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
from scripts.audit_spora_dual_version_reply import reply
from scripts.audit_spora_revision_persistent_positions import decode_states, key, masked, paired_cases, protect_prior_inputs
from scripts.audit_spora_revision_version_state import FIELDS, SLOT_TYPES, WRITER_SOURCE, VersionReplyActions, VersionStore
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, AutoTokenizer, extend_positions, frozen_digest, load_full_streamed,
    load_integrated_runtime, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from scripts.train_spora_revision_roles import ROLES, SCENES, compress_dimension, descriptors, score_answer
from spora.research_recurrent_decode import load_recurrent_replacements


CONDITIONS = ('correct', 'missing', 'swapped')


def measure(model, tokenizer, head, prompts, banks):
    rows, summary = [], {}
    for index, (group, case) in enumerate(prompts, start=1):
        names = SCENES[case['case']]
        fields = FIELDS[case['case']]
        if tuple(ROLES[name] for name in names) != fields:
            raise ValueError('The experimental roles do not match the archived field types')
        states, versions = banks[case['case'], case['variant']]
        correct = descriptors('shared', names)
        labels = {'correct': correct, 'missing': [0, 0], 'swapped': correct[::-1]}
        outcomes = {}
        for version in ('current', 'old'):
            state = states[version]
            tokens = tuple(torch.tensor(state.slots[SLOT_TYPES.index(field)], device=model.device)
                           for field in fields)
            answers = {}
            for condition in CONDITIONS:
                ids = torch.tensor(labels[condition], device=model.device)
                output = reply(model, tokenizer, head, case['question'], tokens, history=case['history'],
                               require_coverage=False, max_new_tokens=48, field_ids=ids)
                result = score_answer(case, version, output, tokenizer.eos_token_id)
                answers[condition] = {**result, 'field_ids': labels[condition]}
            ref = answers['correct']
            counts = summary.setdefault(group, {}).setdefault(version, {})
            for condition, answer in answers.items():
                counts.setdefault(condition, Counter()).update(
                    cases=1, passed=answer['passed'], roles=answer['use'], ended=answer['eos'],
                    same_tokens=answer['token_ids'] == ref['token_ids'],
                    both_copied={item['slot'] for item in answer['copied']} == {0, 1})
            outcomes[version] = answers
        rows.append({'case': case['case'], 'variant': case['variant'], 'group': group,
                     'roles': names, 'values': case['values'], 'versions': versions, 'answers': outcomes})
        print(f'Completed {index}/{len(prompts)} fixed contexts', flush=True)
    return rows, summary


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    torch.set_num_threads(2)
    head_path, manifest_path = args.composer / 'shared.pt', args.composer / 'result.json'
    archive = args.archive / 'versions.sqlite'
    writer = WRITER_SOURCE / 'adapters.pt'
    prior = json.loads(args.positions.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    protect_prior_inputs(prior)
    protected = {str(path.resolve()): sha(path) for path in (Path(__file__), args.checkpoint, args.positions,
        archive, head_path, manifest_path, writer, *(MODEL / name for name in FILES),
        *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))}
    trained = {Path(name).resolve(): digest for name, digest in manifest['sources'].items()}
    paired = {Path(name).resolve(): digest for name, digest in prior['sources'].items()}
    if (manifest['results']['shared']['head_sha256'] != protected[str(head_path.resolve())]
            or tuple(manifest['roles'].items()) != tuple(ROLES.items())
            or any(trained.get(path.resolve()) != protected[str(path.resolve())] for path in (args.checkpoint, archive, writer))
            or any(paired.get((path / 'attention.pt').resolve()) != protected[str((path / 'attention.pt').resolve())]
                   for path in args.layers)):
        raise ValueError('Archive, role labels or model differ from the recorded source artifacts')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    cases = [case for case in paired_cases(tokenizer, prior) if key(case)[2:] == ('far', 'far')]
    if len(cases) != 8:
        raise ValueError('Expected all eight supported far/far cases')
    prompts = [('visible', case) for case in cases] + [('masked', masked(tokenizer, case)) for case in cases]
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < 2048:
        extend_positions(decoder, rotary, 2048)
    base.lm_head.to(base.device)
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(report['individual_sha256'] != identity for report in (manifest, prior)):
        raise ValueError('The experiment loaded a different individual')
    replacements = load_recurrent_replacements(decoder, args.layers, protected[str(args.checkpoint.resolve())])
    if tuple(replacements) != (19, 22):
        raise ValueError('Expected the same two-layer layout as the long dialogue control')
    weights = torch.load(head_path, weights_only=True, map_location='cpu')
    head = VersionReplyActions(base.config.hidden_size, weights['scaffold_tokens'], slots=2,
                               field_count=1 + len(ROLES), shared_role_pointer=True)
    head.load_state_dict(weights, strict=True)
    # IDs for known roles start at 1. Missing metadata removes the role contribution.
    head.fields.weight[0].zero_()
    head.to(base.device).eval().requires_grad_(False)
    embedding = base.get_input_embeddings().weight.detach()
    columns = compress_dimension(embedding.shape[1]).to(embedding.device)
    codebook = F.normalize(embedding.index_select(1, columns).float(), dim=-1)
    binding = sha256(json.dumps((identity, protected[str(writer.resolve())],
                                 protected[str(args.checkpoint.resolve())])).encode()).hexdigest()
    with TemporaryDirectory(prefix='spora-long-revision-roles-') as temp:
        snapshot = Path(temp) / 'versions.sqlite'
        with closing(sqlite3.connect(archive.resolve().as_uri() + '?mode=ro', uri=True)) as source, \
                closing(sqlite3.connect(snapshot)) as target:
            source.backup(target)
        with VersionStore(snapshot, binding) as store:
            states = decode_states(store, tokenizer, codebook, cases)
    del codebook
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with using(replacements, 'recurrent'):
        rows, summary = measure(base, tokenizer, head, prompts, states)
    if (frozen_digest(runtime.organism, runtime.state) != identity
            or any(sha(Path(path)) != digest for path, digest in protected.items())):
        raise ValueError('The original individual or an input changed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.output, {'rows': rows, 'summary': summary, 'sources': protected, 'individual_sha256': identity,
                             'seconds': perf_counter() - started, 'peak_bytes': torch.cuda.max_memory_allocated()})
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('positions', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('composer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    main(parser.parse_args())
