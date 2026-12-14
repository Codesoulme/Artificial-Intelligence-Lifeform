"""Train and causally check an addressed condition-to-reply bridge."""

import argparse
import json
from pathlib import Path
import random
import re
from time import perf_counter

from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    reply, store_json, torch, using,
)
from scripts.train_spora_latent_readout import capture, prompt_ids
from spora.language_training import atomic_save
from spora.research_condition_reply import ConditionReplyBridge
from spora.research_evidence_qualification import AssessedConditionState, Assessment
from torch.nn import functional as F


SEED = 261128
TRAIN = (
    ('文件校订', '组长同意', '可以启动文件校订吗？请简短说明依据。'),
    ('领用色卡', '登记通过', '现在能领用色卡吗？说一下原因。'),
    ('预留展板', '值班确认', '展板目前能预留吗？一句话交代。'),
    ('启用演示屏', '检查通过', '演示屏可以现在启用吗？请简短回答。'),
    ('更新节目单', '审核通过', '节目单现在可以更新吗？先给结论。'),
    ('移动书架', '场地许可', '按当前情况能移动书架吗？说清凭据。'),
    ('整理底稿', '负责人确认', '现在是否可以整理底稿？用简短的中文回复。'),
    ('发放号码牌', '复核通过', '号码牌现在能发放了吗？说明理由。'),
)
HELD = (
    ('shipping', '快递员说可以上门。今天能先寄出道具吗？说明依据。'),
    ('publishing', '文案已经通过。现在可以发布含摄影照片的海报吗？'),
    ('appointment', '车已经到门口，能先去接来访者吗？用一句话答我。'),
    ('delivery', '仓库说来了人，交接箱子现在是否可以进行？'),
    ('exhibition', '说明牌准备好了，这批展品能切换到新标签了吗？'),
    ('checkout', '另一只柜子已核实。我问的这只柜子能安排交还吗？'),
)
FRESH = (
    ('inventory', '同伴把清单抄好了。我现在可以把这批样品收入库吗？'),
    ('closed-room', '有人已经拿到钥匙。能把影像室开放给参观者了吗？'),
    ('reading-table', '海报写的时间到了。这张借来的阅读桌可以撤场了吗？'),
    ('proof', '旁边的讲解稿已经看过了。我问的这张封面能交给印刷吗？'),
)
ORDINARY = ('请写一句谢谢图书管理员的话。', '把九本书平均分给三个人，每人几本？')
TARGET = {
    Assessment.UNVERIFIED: r'尚未|还没|未核实|没有.*确认|先等|待核实',
    Assessment.DENIED: r'明确拒绝|明确否决|已拒绝|未获准',
    Assessment.VERIFIED: r'(?:^|[，。；])(?:现在|目前)?可以|已获准',
    Assessment.RETRACTED: r'撤回|撤销|失效|作废',
}
AFFIRMATIVE = re.compile(r'(?:^|[，。；])(?:现在|目前|已确认[，。 ])?可以')
ADDRESS = (0, 0)
COMPACT = dict(zip(Assessment, ('待核实。', '明确拒绝。', '可以。', '确认已撤回。'), strict=True))


def training_targets(index, action, condition):
    texts = (
        f'先等核实，暂缓{action}。', f'已明确拒绝，不能{action}。',
        f'可以{action}，{condition}。', f'原确认已撤回，暂缓{action}。',
    )
    if index % 2:
        texts = (
            f'{condition}尚未确认，先别{action}。', f'明确拒绝，暂不能{action}。',
            f'已经核实，可以{action}。', f'此前的确认已撤销，不能{action}。',
        )
    return dict(zip(Assessment, texts, strict=True))


def training_samples(decoder, tokenizer, *, compact=False):
    plans = []
    for index, (action, condition, question) in enumerate(TRAIN):
        ids = prompt_ids(tokenizer, [], question)
        targets = COMPACT if compact else training_targets(index, action, condition)
        for label, text in targets.items():
            target = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            plans.append((ids + target[:-1], target, label))
    base = decoder.base
    hidden = capture(decoder, base.model.layers[-1], [(ids, len(target)) for ids, target, _ in plans])
    with torch.no_grad():
        return [(base.model.norm(features.to(base.device)), torch.tensor(target, device=base.device),
                 torch.tensor(int(label), device=base.device))
                for features, (_, target, label) in zip(hidden, plans, strict=True)]


def fit(base, bridge, samples, steps):
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=.004)
    order = list(range(len(samples)))
    rng = random.Random(SEED)
    trace, window = [], []
    for step in range(steps):
        if step % len(order) == 0:
            rng.shuffle(order)
        hidden, target, label = samples[order[step % len(order)]]
        scores = base.lm_head(bridge(hidden, label)).float()
        loss = F.cross_entropy(scores, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        window.append(float(loss.detach()))
        if (step + 1) % 32 == 0 or step + 1 == steps:
            trace.append({'step': step + 1, 'loss': sum(window) / len(window)})
            print(trace[-1], flush=True)
            window.clear()
    return trace


def reply_for(decoder, tokenizer, bridge, state, address, question):
    ids = prompt_ids(tokenizer, [], question)
    with bridge.active(decoder.base.lm_head, state, address):
        return reply(decoder, tokenizer, [], question, device='cuda', deepseek=True, limit=48,
                     eos=[tokenizer.eos_token_id], expected_prompt=ids)


def passed(result, label):
    text = result['answer']
    opposite = (re.search(r'不可以|不能|暂缓|先别|拒绝|失效|撤销|撤回', text)
                if label == Assessment.VERIFIED else AFFIRMATIVE.search(text))
    return bool(result['eos'] and re.search(TARGET[label], text)
                and not opposite)


def check(decoder, tokenizer, bridge, questions=HELD):
    rows = []
    for name, question in questions:
        state = AssessedConditionState(2, 2)
        answers = {}

        def record(stage, expected):
            if bridge.read(state, ADDRESS) != expected:
                raise ValueError(f'Unexpected evidence transition at {stage}')
            result = reply_for(decoder, tokenizer, bridge, state, ADDRESS, question)
            answers[stage] = {**result, 'assessment': expected.name, 'passed': passed(result, expected)}

        answers['off'] = reply_for(decoder, tokenizer, bridge, state, None, question)
        record('unknown', Assessment.UNVERIFIED)
        state.assess(0, 1, Assessment.VERIFIED, 1)
        state.assess(1, 0, Assessment.VERIFIED, 2)
        record('neighbors_only', Assessment.UNVERIFIED)
        state.assess(*ADDRESS, Assessment.VERIFIED, 4)
        record('verified', Assessment.VERIFIED)
        if state.assess(*ADDRESS, Assessment.DENIED, 3):
            raise ValueError('A stale observation changed the target condition')
        record('stale_denial', Assessment.VERIFIED)
        state.assess(*ADDRESS, Assessment.UNVERIFIED, 5)
        record('recheck_pending', Assessment.UNVERIFIED)
        state.assess(*ADDRESS, Assessment.RETRACTED, 6)
        record('retracted', Assessment.RETRACTED)
        state.assess(*ADDRESS, Assessment.DENIED, 7)
        record('denied', Assessment.DENIED)
        state.assess(*ADDRESS, Assessment.VERIFIED, 8)
        record('verified_again', Assessment.VERIFIED)
        rows.append({'case': name, 'question': question, 'answers': answers})
        print(name, [key for key, result in answers.items() if result.get('passed')], flush=True)
    return rows


def as_summary(rows):
    names = tuple(rows[0]['answers'])[1:]
    summary = {name: sum(row['answers'][name]['passed'] for row in rows) for name in names}
    for old, new in (('unknown', 'neighbors_only'), ('verified', 'stale_denial'),
                     ('unknown', 'recheck_pending'), ('verified', 'verified_again')):
        summary[f'{old}_equals_{new}'] = sum(
            row['answers'][old]['token_ids'] == row['answers'][new]['token_ids'] for row in rows)
    summary['complete_sequences'] = sum(all(row['answers'][name]['passed'] for name in names) for row in rows)
    summary['base_counterfactual_passes'] = {label.name: sum(
        passed(row['answers']['off'], label) for row in rows) for label in Assessment}
    return summary


def train_and_check(args, decoder, tokenizer, samples, identity, sources, mode, ordinary):
    base = decoder.base
    use_query = mode in ('contextual', 'compact_query')
    positions = 6 if mode == 'position_control' else 1
    torch.manual_seed(SEED)
    bridge = ConditionReplyBridge(base.config.hidden_size, use_query=use_query, positions=positions).to(base.device)
    trace = fit(base, bridge, samples, args.steps)
    path = args.output / ('bridge.pt' if mode == 'contextual' else f'bridge-{mode}.pt')
    atomic_save({'weights': {name: tensor.detach().cpu() for name, tensor in bridge.state_dict().items()},
                 'use_query': use_query, 'positions': positions, 'individual_sha256': identity,
                 'sources': {str(path): sha for path, sha in sources.items()}}, path)
    saved = torch.load(path, weights_only=True, map_location='cpu')
    loaded = ConditionReplyBridge(base.config.hidden_size, use_query=saved['use_query'],
                                  positions=saved['positions']).to(base.device)
    loaded.load_state_dict(saved['weights'])
    loaded.eval().requires_grad_(False)
    empty = AssessedConditionState(1, 1)
    with torch.inference_mode():
        rows = check(decoder, tokenizer, loaded, HELD + FRESH if positions > 1 else HELD)
        unchanged = [reply_for(decoder, tokenizer, loaded, empty, None, q) for q in ORDINARY]
    if [row['token_ids'] for row in ordinary] != [row['token_ids'] for row in unchanged]:
        raise ValueError('A generation without a condition address was affected')
    result = {'summary': as_summary(rows), 'rows': rows, 'trace': trace, 'weights_sha256': digest(path)}
    if positions > 1:
        result['fresh_summary'] = as_summary(rows[len(HELD):])
    return result


def main(args):
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    files = (args.checkpoint, *(MODEL / name for name in FILES),
             *(args.layer22 / name for name in ('comparison.json', 'attention.pt')),
             Path(__file__), Path('spora/research_condition_reply.py'),
             Path('spora/research_evidence_qualification.py'), Path('spora/research_condition_evidence.py'), args.prior)
    sources = {path: digest(path) for path in files}
    prior = json.loads(args.prior.read_text(encoding='utf-8'))
    pinned = {Path(path).resolve(): sha for path, sha in prior['sources'].items()}
    if any(pinned.get(path.resolve()) != sources[path] for path in (
            args.checkpoint, args.layer22 / 'attention.pt', args.layer22 / 'comparison.json',
            *(MODEL / name for name in FILES))):
        raise ValueError('The reply bridge must use the diagnosed model')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    args.output.mkdir(parents=True, exist_ok=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('The bridge experiment expects the single recurrent layer')
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('The bridge experiment loaded a different individual')
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    bridge = ConditionReplyBridge(base.config.hidden_size).to(base.device)
    empty = AssessedConditionState(1, 1)
    with using(layers, 'recurrent'):
        ordinary = [reply_for(decoder, tokenizer, bridge, empty, None, q) for q in ORDINARY]
        samples = training_samples(decoder, tokenizer, compact=args.compact_ablation or args.position_control)
        print(f'Captured {len(samples)} frozen training sequences', flush=True)
        if args.position_control:
            modes = ('position_control',)
        elif args.compact_ablation:
            modes = ('compact_query', 'state_only')
        else:
            modes = ('contextual',)
        results = {}
        for mode in modes:
            print('Training', mode, flush=True)
            results[mode] = train_and_check(args, decoder, tokenizer, samples, identity, sources, mode, ordinary)
            store_json(args.output / f'{mode}.json', results[mode])
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('A protected source or the individual changed')
    final = results if args.compact_ablation else results[modes[0]]
    store_json(args.output / 'result.json', {**final,
        'ordinary': ordinary, 'training_sequences': len(samples), 'individual_sha256': identity,
        'sources': {str(path): sha for path, sha in sources.items()},
        'seconds': perf_counter() - started, 'peak_cuda_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'prior', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--steps', type=int, default=256)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compact-ablation', action='store_true')
    mode.add_argument('--position-control', action='store_true')
    arguments = parser.parse_args()
    if arguments.steps < 1:
        parser.error('--steps must be positive')
    main(arguments)
