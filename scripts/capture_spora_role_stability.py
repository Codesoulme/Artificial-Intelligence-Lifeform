"""Freeze disjoint selection and evaluation features without loading the vocabulary head on CUDA."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_grounded_roles as prior
from scripts import run_spora_receipt_streamed as stream

torch, audit, receipt = prior.torch, prior.audit, prior.receipt
CAP = 3100 * stream.MIB
SCENES = {
    'guard': [('小戴', '信封', '个', '17'), ('小袁', '水壶', '把', '93'),
              ('小詹', '胶带', '卷', '25'), ('小董', '耳机', '副', '86')],
    'first': [('小许', '剪刀', '把', '19'), ('小孔', '坐垫', '块', '85'),
              ('小顾', '围巾', '条', '24'), ('小陆', '花盆', '个', '63')],
    'second': [('小秦', '蜡烛', '支', '18'), ('小孟', '茶杯', '只', '94'),
               ('小蒋', '画册', '本', '26'), ('小郭', '雨衣', '件', '74')],
}


def cases():
    rows = []
    for group, scenes in SCENES.items():
        for person, item, unit, digits in scenes:
            for pair in (digits, digits[::-1], digits[0]*2):
                for reverse, noisy in ((False, False), (True, False), (False, True), (True, True)):
                    for label in range(3):
                        facts = []
                        for day, n in zip(receipt.WHEN, pair, strict=True):
                            if group == 'guard':
                                field = (f'货号为{n}', f'共{n}{unit}', f'一格写了{n}')[label]
                                facts.append(f'{day}{person}领用的{item}{field}。')
                            elif group == 'first':
                                field = (f'序列号是{n}', f'共计有{n}{unit}', f'一栏记作{n}')[label]
                                facts.append(f'{day}{person}领取的{item}{field}。')
                            else:
                                field = (f'款号：{n}', f'实收：{n}{unit}', f'无表头栏：{n}')[label]
                                facts.append(f'{day}的{item}签收单（{person}），{field}。')
                        question = {'guard': f'据此，{person}今天领用的{item}数量比昨天有什么变化？',
                                    'first': f'和昨天相比，{person}今天领取的{item}数量有何不同？',
                                    'second': f'{person}昨天和今天签收的{item}，哪天数量更多？'}[group]
                        text = ('发放点在5号楼。' if noisy else '') + ''.join(facts[::-1] if reverse else facts)
                        rows.append(dict(group=group, person=person, item=item, pair=pair, reverse=reverse,
                                         noisy=noisy, question=text+question, label=label))
    return rows


def prepare(tok, old):
    rows = cases()
    inputs = list(receipt.prompts(tok, old+rows, True))
    if len(set(map(tuple, inputs))) != len(inputs) or len(rows) != 432 or max(map(len, inputs)) > 96:
        raise ValueError('Unexpected or repeated prompt')
    paths = [Path(__file__), Path(stream.__file__), Path(stream.loader.__file__), Path(prior.__file__)]
    return dict(sources={p.name: audit.digest(p.read_bytes().replace(b'\r\n', b'\n')) for p in paths},
                previous=prior.prior.PIN, model=audit.WEIGHT_SHA, synthetic=True, publishable=False,
                rows=rows, inputs=audit.digest(audit.canonical(inputs).encode('utf-8')), cap=CAP), inputs


@torch.inference_mode()
def capture(tok, inputs):
    audit.configure_cuda_reduction_precision()
    free, total = torch.cuda.mem_get_info()
    if free < CAP + 256 * stream.MIB:
        raise MemoryError('Insufficient headroom for frozen feature extraction')
    torch.cuda.set_per_process_memory_fraction(CAP/total)
    model = stream.loader.load_full_streamed(stage_embeddings=True).model
    model.embed_tokens = stream.HostLookup(model.embed_tokens)
    torch.cuda.empty_cache()
    if any(p.device.type != 'cuda' or p.requires_grad or p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError('Unexpected feature partition')
    features = []
    for offset in range(0, len(inputs), 8):
        ids, mask = receipt.readout.batch(inputs[offset:offset+8], tok.eos_token_id, 'cuda')
        hidden = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1)-1).clamp_min(0),
                       use_cache=False).last_hidden_state[:, -1]
        features.append(torch.nn.functional.normalize(hidden.float().cpu(), dim=-1))
    return torch.cat(features)


def load(root, pin, old, vectors):
    report = audit.pinned_json(root/'features.json', pin)
    plan = audit.pinned_json(root/'plan.json', report['plan'])
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    path = root/'features.pt'
    if plan != prepare(tok, old)[0] or audit.sha(path) != report['features']:
        raise ValueError('Changed feature experiment')
    features = torch.load(path, weights_only=True, map_location='cpu')
    if (features.shape != (len(old)+len(plan['rows']), vectors.shape[1]) or features.dtype != torch.float32
            or not torch.equal(features[:len(old)], vectors)
            or not torch.allclose(features.norm(dim=1), torch.ones(len(features)), atol=1e-5)):
        raise ValueError('Reference or feature mismatch')
    return plan['rows'], features[len(old):]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    started = time.perf_counter()
    audit.check_files()
    old, vectors, _ = prior.restore()
    tok = audit.transformers.AutoTokenizer.from_pretrained(audit.MODEL, local_files_only=True, trust_remote_code=False)
    plan, inputs = prepare(tok, old)
    args.root.mkdir(exist_ok=False)
    manifest, path, result = (args.root/f for f in ('plan.json', 'features.pt', 'features.json'))
    receipt.readout.short.save(manifest, plan)
    pin = audit.sha(manifest)
    print('plan', pin, flush=True)
    features = capture(tok, inputs)
    audit.check_files()
    if not torch.equal(features[:len(old)], vectors) or audit.sha(manifest) != pin or prepare(tok, old)[0] != plan:
        raise ValueError('Source or historical feature drift')
    torch.save(features, path)
    receipt.readout.short.save(result, dict(plan=pin, features=audit.sha(path), seconds=time.perf_counter()-started,
                                           peak=torch.cuda.max_memory_allocated()))
    print('features', audit.sha(result), 'reference', len(old), 'new', len(features)-len(old))


if __name__ == '__main__':
    main()
