"""Check full-pass suffix likelihoods against incremental decoding on the same inputs."""
import argparse
from pathlib import Path

from scripts import score_spora_role_completion as score

torch, audit, study = score.torch, score.audit, score.study
PIN = 'a7b00f31718a67ada2bd5a1c599d84f6966e4659c6932dc64bc18cdd13b867fc'


@torch.inference_mode()
def incremental(model, ids, suffixes):
    logs, first = [], []
    for suffix in suffixes:
        prefix = torch.tensor([ids], device='cuda')
        cache = None
        steps = []
        for token in suffix:
            out = model(input_ids=prefix, past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[0, -1]
            if not steps:
                first.append(int(logits.argmax()))
            steps.append(float(logits.float().log_softmax(-1)[token]))
            cache = out.past_key_values
            prefix = torch.tensor([[token]], device='cuda')
        logs.append(steps)
    return dict(logs=logs, first=first)


def compare(original, rows, suffixes, sequences):
    prior = score.summarize(original, suffixes, sequences)
    replay = score.summarize(rows, suffixes, sequences)
    if replay['first_match'] != len(sequences):
        raise ValueError('Incremental first token diverged')
    changes = [i for i, (a,b) in enumerate(zip(prior['decisions'], replay['decisions'], strict=True)) if a != b]
    differences = [abs(sum(x)-sum(y)) for a,b in zip(original, rows, strict=True)
                   for x,y in zip(a['logs'], b['logs'], strict=True)]
    return dict(replay=replay, changes=changes, maximum_log_difference=max(differences))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    cli.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    audit.check_files()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, inputs, sequences = score.prepare(tok)
    old = audit.pinned_json(score.ROOT/'likelihood.json', PIN)
    if plan != old['plan'] or score.summarize(old['rows'], plan['suffixes'], sequences) != old['report']:
        raise ValueError('Prior scoring mismatch')
    script = audit.sha(Path(__file__))
    if args.verify:
        saved = audit.pinned_json(args.path, args.verify)
        rows, peak = saved['rows'], saved['peak']
    else:
        if args.path.exists():
            raise FileExistsError(args.path)
        model = score.base.runner.load_model()
        rows = [incremental(model, ids, plan['suffixes']) for ids in inputs]
        peak = torch.cuda.max_memory_allocated()
    if not 0 < peak <= score.base.runner.CAP or script != audit.sha(Path(__file__)):
        raise ValueError('Budget or source mismatch')
    report = compare(old['rows'], rows, plan['suffixes'], sequences)
    result = dict(parent=PIN, script=script, rows=rows, peak=peak, report=report)
    if args.verify:
        if result != saved:
            raise ValueError('Changed replay')
    else:
        study.save(args.path, result)
    print(audit.sha(args.path), peak, report)


if __name__ == '__main__':
    main()
