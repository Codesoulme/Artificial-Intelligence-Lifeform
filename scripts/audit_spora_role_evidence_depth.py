"""Compare terminal and pooled role evidence from the migrated decoder's final layer."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_persistent_role_evidence import evaluate
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, AutoTokenizer, encode, frozen_digest, load_full_streamed, load_integrated_runtime, sha, torch, using,
)
from scripts.audit_spora_fast_weight_lexical_write import compress_dimension
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_recurrent_decode import load_recurrent_replacements


QUERY = '这条记录中，刚才登记的值对应什么用途？只判断关系。'


@torch.inference_mode()
def capture(decoder, tokenizer, rows):
    model = decoder.base
    columns = compress_dimension(model.config.hidden_size).to(model.device)
    representations = {'deep_terminal': [], 'deep_pooled': [], 'deep_requested': []}
    for i, row in enumerate(rows, 1):
        ids = tokenizer.encode(row['sentence'], add_special_tokens=False)
        selected = encode(tokenizer, [{'role': 'user', 'content': row['sentence'] + '\n' + QUERY}])
        direct = model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=True).last_hidden_state[0]
        asked = model.model(input_ids=torch.tensor([selected], device=model.device), use_cache=True).last_hidden_state[0, -1]
        direct = direct.index_select(-1, columns).float()
        vectors = (direct[-1], direct.mean(0), asked.index_select(-1, columns).float())
        for name, vector in zip(representations, vectors, strict=True):
            representations[name].append(F.normalize(vector, dim=-1).cpu())
        if i % 36 == 0:
            print(f'Final-layer evidence {i}/{len(rows)}', flush=True)
    return {name: torch.stack(values) for name, values in representations.items()}


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    arg_files = (args.reference, args.checkpoint, Path(__file__), Path(__file__).with_name('audit_spora_persistent_role_evidence.py'),
                 *(MODEL / filename for filename in FILES),
                 *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))
    sources = {path: sha(path) for path in arg_files}
    prior = json.loads(args.reference.read_text(encoding='utf-8'))
    lookup = {Path(name).resolve(): digest for name, digest in prior['sources'].items()}
    for path in (args.checkpoint, *(MODEL / name for name in FILES)):
        if lookup.get(path.resolve()) != sources[path]:
            raise ValueError('The base checkpoint or tokenizer differs from the write-key comparison')
    rows = prior['records']
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    frozen = frozen_digest(runtime.organism, runtime.state)
    if frozen != prior['individual_sha256']:
        raise ValueError('Individual changed from the write-key comparison')
    replacements = load_recurrent_replacements(decoder, args.layers, sources[args.checkpoint])
    if tuple(replacements) != (19, 22):
        raise ValueError('Expected the established two-layer layout')
    args.output.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    with using(replacements, 'recurrent'):
        features = capture(decoder, tokenizer, rows)
    saved = args.output / 'deep-features.pt'
    atomic_save(features, saved)
    reloaded = torch.load(saved, map_location='cpu', weights_only=True)
    if any(not torch.equal(reloaded[name], matrix) for name, matrix in features.items()):
        raise ValueError('Final-layer evidence changed after reload')
    results = evaluate(reloaded, rows)
    for name, group in results.items():
        path = args.output / f'{name}.pt'
        atomic_save(group.pop('weights'), path)
        group['head_sha256'] = sha(path)
        print(name, {name: count for name, count in group['counts'].items() if name.startswith('held')}, flush=True)
    if (frozen_digest(runtime.organism, runtime.state) != frozen
            or any(sha(path) != digest for path, digest in sources.items())):
        raise ValueError('A source or individual changed')
    store_json(args.output / 'result.json', dict(arms=results, sources={str(path): val for path, val in sources.items()},
               readout_query=QUERY, layer=base.config.num_hidden_layers - 1, layers=list(replacements),
               individual_sha256=frozen, evidence_sha256=sha(saved), peak_bytes=torch.cuda.max_memory_allocated(),
               seconds=perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', nargs=2, type=Path)
    main(parser.parse_args())
