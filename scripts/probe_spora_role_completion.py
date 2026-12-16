"""Greedy whole-vocabulary continuation of fresh, paired synthetic records."""
import argparse
from itertools import product
from pathlib import Path
import re

from scripts import run_spora_receipt_streamed as runner

audit, torch, study = runner.audit, runner.torch, runner.study
SOURCE = runner.ROOT/'runs/research/spora-field-visibility-v1-20261216/result.json'
PIN = '76c766a5f30dccece5e2917ec40dfa09644ff9ad8cb6cea210f4a0b8cda63f35'
SCENES = (('校刊', '排版', '摄影'), ('展览', '布展', '接待'))
LIMIT = 16
END = re.compile(r'[。！？!?\n]')
VALUES = ('甲', '乙', '前者', '后者', '未注明')


def cases():
    for i, (scene, target, other) in enumerate(SCENES):
        for names, word, distractor in product(('甲乙', '乙甲'), VALUES, '甲乙'):
            fields = [f'{target}负责人：{word}', f'{other}负责人：{distractor}']
            if i:
                fields.reverse()
            text = f'{scene}分工表\n成员：{names[0]}和{names[1]}。\n'+'。\n'.join(fields)+f'。\n根据这份分工表，负责{target}的人是'
            answer = {'前者': names[0], '后者': names[1]}.get(word, word)
            yield (i, names, word, distractor), text, answer


def classify(text, ended):
    if not ended:
        return 'truncated'
    answer = END.split(text, maxsplit=1)[0].strip()
    return answer if answer in ('甲', '乙', '未注明') else 'other'


def summarize(predictions):
    truth = {key: answer for key, _, answer in cases()}
    pred = dict(zip(truth, predictions, strict=True))
    if set(pred.values()) - {'甲', '乙', '未注明', 'other', 'truncated'}:
        raise ValueError('Unknown continuation class')
    ok = {k: pred[k] == v for k, v in truth.items()}
    result = {}
    for mode, words in [('direct', VALUES[:2]), ('relative', VALUES[2:4]), ('unknown', VALUES[4:])]:
        keys = [k for k in truth if k[2] in words]
        result[mode] = dict(total=len(keys), correct=sum(ok[k] for k in keys),
                            named=sum(pred[k] in ('甲', '乙') for k in keys),
                            truncated=sum(pred[k] == 'truncated' for k in keys),
                            other=sum(pred[k] == 'other' for k in keys),
                            distractor_pairs=sum(ok[i,n,w,'甲'] and ok[i,n,w,'乙'] for i,n,w,d in keys if d=='甲'),
                            roster_pairs=sum(ok[i,'甲乙',w,d] and ok[i,'乙甲',w,d] for i,n,w,d in keys if n=='甲乙'))
        if len(words) == 2:
            result[mode]['four_way'] = sum(all(ok[i,n,w,d] for n,w in product(('甲乙','乙甲'), words))
                                           for i,d in product(range(len(SCENES)), '甲乙'))
    return result


def first_sentence(tok, tokens):
    if not 1 <= len(tokens) <= LIMIT or any(type(t) is not int or not 0 <= t < len(tok) for t in tokens):
        raise ValueError('Invalid continuation')
    for i, token in enumerate(tokens, 1):
        eos = token == tok.eos_token_id
        text = tok.decode(tokens[:i-1] if eos else tokens[:i], skip_special_tokens=False)
        ended = eos or bool(END.search(text))
        if ended and i != len(tokens):
            raise ValueError('Tokens after stop')
    if not ended and len(tokens) != LIMIT:
        raise ValueError('Incomplete generation')
    return text, classify(text, ended)


@torch.inference_mode()
def generate(model, tok, ids):
    prefix = torch.tensor([ids], device='cuda')
    tokens, cache = [], None
    for _ in range(LIMIT):
        out = model(input_ids=prefix, past_key_values=cache, use_cache=True, logits_to_keep=1)
        scores = out.logits[0, -1]
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite scores')
        token = scores.argmax().item()
        tokens.append(token)
        if token == tok.eos_token_id or END.search(tok.decode(tokens, skip_special_tokens=False)):
            break
        cache = out.past_key_values
        prefix = torch.tensor([[token]], device='cuda')
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--run')
    action.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit.check_files()
    audit.pinned_json(SOURCE, PIN)
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    inputs = [tok.encode(text, add_special_tokens=False) for _, text, _ in cases()]
    if len({tuple(ids) for ids in inputs}) != 40:
        raise ValueError('Unexpected input overlap')
    files = [Path(__file__), *(Path(m.__file__) for m in (runner, runner.loader, study, audit))]
    plan = dict(synthetic=True, publishable=False, parent=PIN, model=runner.loader.WEIGHT_SHA,
                cap=runner.CAP, files={p.name: audit.sha(p) for p in files}, inputs=inputs,
                limit=LIMIT, eos=tok.eos_token_id, greedy=True)
    path, output = args.root/'plan.json', args.root/'result.json'
    if args.prepare:
        args.root.mkdir(exist_ok=False)
        study.save(path, plan)
        print(audit.sha(path))
        return
    saved = audit.pinned_json(output, args.verify) if args.verify else None
    pin = args.run or saved['plan']
    if audit.pinned_json(path, pin) != plan:
        raise ValueError('Plan mismatch')
    if args.run:
        if output.exists():
            raise FileExistsError(output)
        model = runner.load_model()
        sequences = [generate(model, tok, ids) for ids in inputs]
        peak = torch.cuda.max_memory_allocated()
    else:
        sequences, peak = saved['sequences'], saved['peak']
    if not 0 < peak <= runner.CAP or any(audit.sha(p) != plan['files'][p.name] for p in files):
        raise ValueError('Source or budget mismatch')
    decoded = [first_sentence(tok, s) for s in sequences]
    summary = summarize([label for _, label in decoded])
    result = dict(plan=pin, sequences=sequences, peak=peak, summary=summary)
    if args.run:
        study.save(output, result)
    elif result != saved:
        raise ValueError('Different scores')
    print(audit.sha(output), peak, summary)
    for (key, _, truth), (text, label) in zip(cases(), decoded, strict=True):
        print(key, truth, label, repr(text))


if __name__ == '__main__':
    main()
