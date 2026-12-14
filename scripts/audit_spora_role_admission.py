"""Evaluate confirmed-role admission under denied, missing and cross-event evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_persistent_role_evidence import PAIRS, ROLES, SEED, WIDTH
from scripts.audit_spora_role_evidence_depth import capture
from scripts.benchmark_spora_recurrent_dialogue import (
    MODEL, AutoTokenizer, frozen_digest, load_full_streamed, load_integrated_runtime, sha, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.language_training import atomic_save
from spora.research_recurrent_decode import load_recurrent_replacements


UNKNOWN = len(ROLES)
POINTS = ('云栈', '瓦松庭', '归燕阁', '绒雪坡', '河石台', '沐雨堂', '蘅塘楼', '春帆厅', '蓝槿台', '鹤沙湾', '枫灯馆', '银雨廊')
PEOPLE = ('陈语岚', '祝秋星', '易声远', '崔思遥', '罗午阳', '韩雨舟', '苏听白', '姚轩奇', '乔以远', '陆桥月', '沈砚青', '温墨宁')
ITEMS = ('米白卡', '纤维片', '白麻板', '油面纸', '苇叶片', '红格布', '松木板', '织纹纸', '浅纹板', '蓝边纸', '麻绒片', '薄荷纸')
DESCRIPTIONS = {
    'train': (('作为提示牌摆放点', '作为撤场后还牌地点'), ('承担录音工作', '承担剪辑工作'), ('用来制作吊签', '用来存放待登记书')),
    'calibration': (('供展台展示导览牌', '撤展后接收牌子'), ('采录发言', '剪掉多余的开场'), ('拿来裁剪书名签', '暂收还没入册的新书')),
    'held': (('让观众在那里看到指路牌', '闭馆后送还指路牌的地方'), ('把现场发言录下来', '把声音素材剪成完整节目'), ('制成识别新书的名牌', '给没有入册的书一个临时放置处')),
}
KINDS = ('confirmed_first', 'confirmed_second', 'denied_first', 'denied_second', 'missing',
         'other_event_only', 'conflict_first', 'conflict_second')


def sentences(split, values, roles):
    a, b = values
    p, q = roles
    if split == 'train':
        return (
            f'这次已经登记「{a}」，用途是{p}。', f'这次已经登记「{b}」，用途是{q}。',
            f'最后确认，「{a}」不会{p}。没有指定其它用途。', f'明确不安排「{b}」{q}，其它还没定。',
            f'这轮只是记下「{a}」这几个字。怎么用，稍后讨论。',
            f'彩排那次「{a}」用来{p}。现在问的是正式场，虽也记了「{a}」，没定它的用途。',
            f'上次另一次活动用「{a}」{q}。当前这一次，已经确认「{a}」用来{p}。',
            f'别把之前安排混进来。以前提到「{b}」用来{p}，本次确认「{b}」用来{q}。',
        )
    if split == 'calibration':
        return (
            f'把正式安排落实下来，这次由「{a}」{p}。', f'现场已核准，「{b}」将用于{q}。',
            f'把「{a}」{p}的说法撤掉，仍未落实其它安排。', f'「{b}」{q}的安排作废，余下留空。',
            f'先把「{a}」写在备忘里。用途一栏不要先填。',
            f'昨天那回「{a}」曾经{q}。今天还没决定新登记的同名「{a}」做什么。',
            f'旧会话里「{a}」说要{q}。名单已刷新，现在按「{a}」{p}办理。',
            f'上轮的「{b}」曾经{p}，这一轮确认「{b}」{q}。',
        )
    return (
        f'正式轮次就这么办。「{a}」这一项确定下来，具体是要{p}。',
        f'决定已经下达，接下来{q}，落实的是「{b}」。',
        f'关于「{a}」能不能{p}，负责人拍板否决。其它方案暂未分配。',
        f'会议删掉了「{b}」{q}这一条。这份记录到此为止。',
        f'转录到的字样是「{a}」。原表的用途格没有填写，随后留给值班员补。',
        f'旧档记录「{a}」用于{p}。现在谈另一场同名的「{a}」，本场的安排那栏依旧空白。',
        f'另一组的人说「{a}」是拿来{q}的。这里说的是我们这组，经核实「{a}」确定用于{p}。',
        f'上个月另一次活动用「{b}」{p}。请按本次最终批复登记「{b}」，承担的是{q}。',
    )


def examples():
    rows = []
    values = ((POINTS, POINTS), (PEOPLE, PEOPLE), (ITEMS, POINTS))
    for family, (left, right) in enumerate(values):
        for index, pair in enumerate(zip(left, right, strict=True)):
            split = 'train' if index < 6 else ('calibration' if index < 8 else 'held')
            contexts = sentences(split, pair, DESCRIPTIONS[split][family])
            for kind, text, gold in zip(KINDS, contexts, (0, 1, None, None, None, None, 0, 1), strict=True):
                rows.append(dict(split=split, index=index, family=family, kind=kind, gold=gold, sentence=text))
    return rows


def score_rows(rows, predicted, strengths):
    calibration = [(strength, pick == row['gold'] and row['gold'] is not None)
                   for row, pick, strength in zip(rows, predicted, strengths, strict=True)
                   if row['split'] == 'calibration' and pick is not None]
    threshold = max((strength for strength, correct in calibration if not correct), default=0.)
    details, groups = [], {}
    for row, pick, strength in zip(rows, predicted, strengths, strict=True):
        accepted = pick is not None and strength > threshold
        correct = pick == row['gold']
        category = 'confirmed' if row['kind'].startswith('confirmed') else ('conflict' if row['kind'].startswith('conflict')
                   else ('denied' if row['kind'].startswith('denied') else row['kind']))
        for tag in ((row['split'], category), (row['split'], 'all')):
            group = groups.setdefault('/'.join(tag), Counter())
            group.update(total=1, positive=row['gold'] is not None, exact=correct, accepted=accepted,
                         correct_accept=accepted and correct, wrong_accept=accepted and not correct,
                         unsupported_accept=accepted and row['gold'] is None)
        details.append(dict(predicted=pick, accepted=accepted, score=strength))
    return dict(threshold=threshold, summary=groups, details=details)


def role_logits(scores, rows):
    choices = torch.tensor([[ROLES.index(role) for role in PAIRS[row['family']]] for row in rows], dtype=torch.long)
    return scores.gather(1, choices)


def frozen_head(path, features, rows, cutoff):
    state = torch.load(path, map_location='cpu', weights_only=True)
    logits = role_logits(F.linear(features.float() * WIDTH ** .5, state['weight']), rows)
    choices = logits.argmax(dim=-1).tolist()
    strength = (logits[:, 0] - logits[:, 1]).abs().tolist()
    # Preserve the original threshold for the pressure test.
    replay = [pick if margin > cutoff else None for pick, margin in zip(choices, strength, strict=True)]
    fixed = {}
    for row, pick in zip(rows, replay, strict=True):
        group = fixed.setdefault(row['split'], Counter())
        group.update(total=1, positive=row['gold'] is not None, accepted=pick is not None,
                     correct_accept=pick is not None and pick == row['gold'],
                     wrong_accept=pick is not None and pick != row['gold'],
                     unsupported_accept=pick is not None and row['gold'] is None)
    return dict(previous_cutoff=cutoff, fixed=fixed, choices=choices, fixed_choices=replay, margin=strength,
                recalibrated_control=score_rows(rows, choices, strength))


def train_head(source, rows, *, factored):
    x = source.clone().float() * WIDTH ** .5
    train = [i for i, row in enumerate(rows) if row['split'] == 'train']
    y = torch.tensor([UNKNOWN if row['gold'] is None else ROLES.index(PAIRS[row['family']][row['gold']])
                      for row in rows])
    confirmed = y[train] != UNKNOWN
    positives = torch.tensor(train)[confirmed]
    torch.manual_seed(SEED)
    head = nn.Linear(WIDTH, UNKNOWN + 1)
    opt = torch.optim.AdamW(head.parameters(), lr=.015, weight_decay=.04)
    for _ in range(180):
        opt.zero_grad(set_to_none=True)
        logits = head(x)
        if factored:
            decision_loss = F.binary_cross_entropy_with_logits(logits[train, UNKNOWN], confirmed.float())
            cls_loss = F.cross_entropy(logits[positives, :UNKNOWN], y[positives])
            loss = decision_loss + cls_loss
        else:
            loss = F.cross_entropy(logits[train], y[train])
        loss.backward()
        opt.step()
    logits = head(x).detach()
    pair = role_logits(logits, rows)
    if factored:
        probabilities = pair.softmax(-1) * logits[:, UNKNOWN, None].sigmoid()
        none = 1 - logits[:, UNKNOWN].sigmoid()
    else:
        probabilities, none = torch.cat((pair, logits[:, UNKNOWN, None]), dim=-1).softmax(-1).split((2, 1), dim=-1)
        none = none.squeeze(-1)
    value, label = probabilities.max(dim=-1)
    choices = [i if score > abstain else None for i, score, abstain in zip(label.tolist(), value.tolist(), none.tolist(), strict=True)]
    result = score_rows(rows, choices, value.tolist())
    result['train_loss'] = float(loss.detach())
    result['global_role_correct_on_positives'] = sum(row['split'] == 'held' and row['gold'] is not None
        and int(logits[i, :UNKNOWN].argmax()) == int(y[i]) for i, row in enumerate(rows))
    return result, head.state_dict()


def main(args):
    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    reference_path, weights = args.reference / 'result.json', args.reference / 'deep_requested.pt'
    sources = {path: sha(path) for path in (Path(__file__), Path(__file__).with_name('audit_spora_role_evidence_depth.py'),
        reference_path, weights, args.checkpoint, *(MODEL / name for name in FILES),
        *(folder / name for folder in args.layers for name in ('attention.pt', 'comparison.json')))}
    prior = json.loads(reference_path.read_text(encoding='utf-8'))
    prior_sources = {Path(path).resolve(): val for path, val in prior['sources'].items()}
    if (sources[weights] != prior['arms']['deep_requested']['head_sha256']
            or any(prior_sources.get(path.resolve()) != sources[path] for path in (args.checkpoint,
                   *(folder / 'attention.pt' for folder in args.layers), *(MODEL / name for name in FILES)))):
        raise ValueError('Readout or checkpoint differs from previous role experiment')
    rows = examples()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('Loaded a different individual')
    replacements = load_recurrent_replacements(decoder, args.layers, sources[args.checkpoint])
    if tuple(replacements) != (19, 22):
        raise ValueError('Expected the existing two-layer candidate')
    torch.cuda.reset_peak_memory_stats()
    with using(replacements, 'recurrent'):
        features = capture(decoder, tokenizer, rows)
    args.output.mkdir(parents=True, exist_ok=False)
    features_path = args.output / 'features.pt'
    atomic_save(features, features_path)
    evidence = torch.load(features_path, weights_only=True, map_location='cpu')
    if any(not torch.equal(evidence[name], value) for name, value in features.items()):
        raise ValueError('Saved evidence failed reload')
    baseline = frozen_head(weights, evidence['deep_requested'], rows, prior['arms']['deep_requested']['threshold'])
    print('Frozen head', baseline['fixed'], flush=True)
    arms = {}
    for signal in ('deep_pooled', 'deep_requested'):
        for mode in ('joint', 'factored'):
            result, state = train_head(evidence[signal], rows, factored=mode == 'factored')
            name = f'{signal}-{mode}'
            path = args.output / f'{name}.pt'
            atomic_save(state, path)
            arms[name] = {**result, 'head_sha256': sha(path)}
            print(name, {key: counts for key, counts in result['summary'].items() if key.startswith('held/')}, flush=True)
    if (identity != frozen_digest(runtime.organism, runtime.state)
            or any(sha(path) != digest for path, digest in sources.items())):
        raise ValueError('A persisted input or original individual changed')
    store_json(args.output / 'result.json', dict(baseline=baseline, arms=arms, rows=rows,
               sources={str(path): digest for path, digest in sources.items()}, evidence_sha256=sha(features_path),
               individual_sha256=identity, seconds=perf_counter()-started, peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('layers', type=Path, nargs=2)
    main(parser.parse_args())
