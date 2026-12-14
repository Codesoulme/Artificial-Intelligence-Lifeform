"""Teach the last native feed-forward projection to emit a grounded decision token."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import time

from torch.nn import functional as F

from audit_awake_automatic_history_routing_20261121 import prompt_ids
from audit_spora_active_offer_model import stage_options
from audit_spora_bound_write import read_negatives
from audit_spora_native_offer_choice import LETTERS, agree, choices_for, tally
from audit_spora_write_evidence import explicit_continuations
from deepseek_output_aligned_memory import sha, torch, write
from spora.language_training import atomic_save
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from spora.research_open_vocab_store import FIELD_NAMES
from spora_active_offer_examples import scenarios
from spora_open_vocab_live import open_live
from train_spora_open_vocab_natural_write import expected


SEED = 57108
TASK_STEPS = 180
ORDINARY = (('只写数字：12加9等于几？', '21'), ('把蓝色茶杯改成绿色，只写结果。', '绿色茶杯'),
            ('“早晨”的相反时间是“晚上”还是“清晨”？只写一个词。', '晚上'))


@dataclass(frozen=True)
class View:
    case: object
    options: tuple
    answer: int
    ids: tuple


def build_view(tokenizer, letters, case, options):
    act = 'write' if expected(case) is not None else ('ask' if case.action == 'ask' else 'hold')
    gold = act, expected(case)
    target = next(i for i, option in enumerate(options) if option[:2] == gold)
    dialogue = '\n'.join(case.turns)
    labels = '\n'.join(f'{letter}. {option[2]}' for letter, option in zip(LETTERS, options))
    prompt = f'{dialogue}\n选择记忆操作，只输出字母：\n{labels}\n答案：'
    return View(case, options, letters[target], tuple(prompt_ids(tokenizer, prompt)))


def task_rows(live, active_path, args):
    tokenizer = live.dialogue.tokenizer
    codes = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    if any(len(tokens) != 1 for tokens in codes):
        raise ValueError('Expected one token per action label')
    letters = [tokens[0] for tokens in codes]
    rng = Random(SEED)
    source = json.loads(active_path.read_text(encoding='utf-8'))['conditions']['factored']
    training = []
    for episode in scenarios('train'):
        _, valid = stage_options(live, episode)
        training.append((episode.member.case, choices_for({'available': valid})))
    negatives = read_negatives(args.training_review, args.training_negative_labels)
    for case in (*negatives, *explicit_continuations(negatives, held=False)):
        training.append((case, choices_for({'available': [(*case.target, case.value)]})))
    train_views = []
    for case, options in training:
        shift = rng.randrange(1, len(options))
        train_views.append((build_view(tokenizer, letters, case, options),
                            build_view(tokenizer, letters, case, options[shift:] + options[:shift])))
    evaluation = {}
    for split in ('calibration', 'fresh'):
        pairs = []
        for episode, record in zip(scenarios(split), source[split]['decisions'], strict=True):
            case = episode.member.case
            if (record['pair'] != episode.member.pair or case.action != record['expected']
                    or expected(case) != (tuple(record['target']) if record['target'] else None)):
                raise ValueError('Evaluation and earlier runtime inputs differ')
            options = choices_for(record)
            pairs.append((build_view(tokenizer, letters, case, options),
                          build_view(tokenizer, letters, case, tuple(reversed(options)))))
        evaluation[split] = pairs
    true_negatives = read_negatives(args.held_review, args.held_negative_labels)
    train_ids = {row['dialogue'] for row in json.loads(args.training_negative_labels.read_text(encoding='utf-8'))['rows']}
    held_ids = {row['dialogue'] for row in json.loads(args.held_negative_labels.read_text(encoding='utf-8'))['rows']}
    if train_ids & held_ids:
        raise ValueError('Natural dialogue overlaps between training and evaluation')
    for split, cases in (('real_queries', true_negatives), ('explicit_controls', explicit_continuations(true_negatives, held=True))):
        pairs = []
        for case in cases:
            options = choices_for({'available': [(*case.target, case.value)]})
            pairs.append((build_view(tokenizer, letters, case, options),
                          build_view(tokenizer, letters, case, tuple(reversed(options)))))
        evaluation[split] = pairs
    return letters, train_views, evaluation


@torch.no_grad()
def capture(model, layer, prompts, pad, label):
    """Only the final row of the residual stream is needed for a last-block MLP edit."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    residual = torch.empty((len(prompts), model.config.hidden_size), dtype=torch.float16)
    reference = torch.empty_like(residual)
    captured = []
    hook = layer.post_attention_layernorm.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
    try:
        for start in range(0, len(order), 8):
            group = order[start:start + 8]
            lengths = torch.tensor([len(prompts[i]) for i in group], device=model.device)
            length = int(lengths.max())
            ids = torch.tensor([list(prompts[i]) + [pad] * (length - len(prompts[i])) for i in group], device=model.device)
            mask = torch.arange(length, device=model.device)[None] < lengths[:, None]
            hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            source, = captured
            captured.clear()
            take = torch.arange(len(group), device=model.device), lengths - 1
            residual[group] = source[take].cpu()
            reference[group] = hidden[take].cpu()
            if (start // 8 + 1) % 16 == 0 or start + 8 >= len(order):
                print(f'Captured {label} {min(start + 8, len(order))}/{len(order)}', flush=True)
    finally:
        hook.remove()
    return residual, reference


def scores(model, layer, residual):
    residual = residual.to(model.device)
    hidden = model.model.norm(residual + layer.mlp(layer.post_attention_layernorm(residual)))
    return model.lm_head(hidden).float()


def train(model, layer, adapter, residual, targets, order_indices, replay, plain):
    opt = torch.optim.AdamW((adapter.down, adapter.up), lr=.001, weight_decay=0.)
    rng = Random(SEED)
    trace = []
    accum = []
    for step in range(1, TASK_STEPS + 1):
        rows = [rng.choice(order_indices) for _ in range(8)]
        task_loss = F.cross_entropy(scores(model, layer, residual[rows]), targets[rows].to(model.device))
        guard = rng.sample(range(len(replay)), 4)
        replay_loss = F.kl_div(scores(model, layer, replay[guard]).log_softmax(-1),
                              plain[guard].to(model.device).float(), log_target=True, reduction='batchmean')
        opt.zero_grad(set_to_none=True)
        (task_loss + .7 * replay_loss).backward()
        torch.nn.utils.clip_grad_norm_((adapter.down, adapter.up), 1., error_if_nonfinite=True)
        opt.step()
        accum.append((float(task_loss.detach()), float(replay_loss.detach())))
        if step % 30 == 0:
            row = dict(step=step, task=sum(a for a, _ in accum) / len(accum),
                       ordinary_kl=sum(b for _, b in accum) / len(accum))
            trace.append(row)
            accum.clear()
            print('Fit', row, flush=True)
    return trace


@torch.no_grad()
def next_choices(model, layer, residual, views, letters):
    predictions = []
    cursor = 0
    for chunk in residual.split(24):
        for raw in scores(model, layer, chunk):
            view = views[cursor]
            permitted = letters[:len(view.options)]
            group = raw[permitted].softmax(-1)
            index = int(group.argmax())
            top = int(raw.argmax())
            predictions.append(dict(decision=view.options[index][:2], confidence=float(group[index]),
                                    native_format=top in permitted, native_correct=top == view.answer,
                                    native_token=top))
            cursor += 1
    return predictions


def grade(pairs, predictions, cutoff=None):
    cases = [view.case for view, _ in pairs]
    a, b = predictions[::2], predictions[1::2]
    matched = [agree(x, y) for x, y in zip(a, b, strict=True)]
    native = [agree(x, y, native=True) for x, y in zip(a, b, strict=True)]
    if cutoff is None:
        candidates = {1.01, *(row['confidence'] for row in native if row['confidence'] > 0)}
        def quality(value):
            result = tally(cases, native, value)
            return -result['wrong_write'], result['correct_write'], value
        cutoff = max(candidates, key=quality)
    result = dict(permutations=len(predictions), valid_native=sum(row['native_format'] for row in predictions),
                  correct_native=sum(row['native_correct'] for row in predictions),
                  changed_with_order=sum(x['decision'] != y['decision'] for x, y in zip(a, b, strict=True)),
                  first=tally(cases, a), second=tally(cases, b), agreement=tally(cases, matched),
                  native_agreement=tally(cases, native), calibrated=tally(cases, native, cutoff))
    return result, cutoff


@torch.no_grad()
def language_guard(live):
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    items = []
    for question, answer in ORDINARY:
        ids = torch.tensor([prompt_ids(tokenizer, question)], device=model.device)
        result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=14,
                                do_sample=False, temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id)
        tokens = result[0, ids.shape[-1]:].tolist()
        text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        items.append(dict(prompt=question, expected=answer, text=text, correct=answer in text, tokens=tokens))
    return items


@torch.no_grad()
def memory_guard(live):
    results = []
    for field, first, current in (('饮品', '山杏冰茶300', '薄荷红茶302'), ('岗位', '水文标尺员301', '河湾测绘员303')):
        for when, value in (('目前', current), ('上一版', first)):
            question = f'卓听兰的{field}{when}记录的是什么？'
            reply = live.turn(question)
            results.append(dict(question=question, expected=value, reply=reply,
                                correct=reply['action'] == 'read' and value in reply['answer']))
    return results


def open_fixture(database):
    live = open_live(database, init=True, journal=True)
    for name, field in dict.fromkeys(address for trial in scenarios('train') for address in trial.member.case.catalog):
        live.store.register(name, FIELD_NAMES[field])
    live._refresh()
    for line in ('/登记 卓听兰 饮品', '/登记 卓听兰 岗位', '/记住 卓听兰的饮品是山杏冰茶300',
                 '/记住 卓听兰的岗位是水文标尺员301', '/更正 卓听兰的饮品改为薄荷红茶302',
                 '/更正 卓听兰的岗位改为河湾测绘员303'):
        if live.turn(line)['action'] == 'rejected':
            raise ValueError('Memory retention fixture was not written')
    return live


def main(args):
    started = time.perf_counter()
    inputs = (args.active, args.training_review, args.training_negative_labels,
              args.held_review, args.held_negative_labels, args.language_replay)
    provenance = {str(path): sha(path) for path in inputs}
    args.output.mkdir(parents=True, exist_ok=False)
    database = args.output / 'retention.sqlite3'
    live = open_fixture(database)
    memory_sha = sha(database)
    letters, task, evaluation = task_rows(live, args.active, args)
    model, tokenizer = live.dialogue.decoder.base, live.dialogue.tokenizer
    layer = model.model.layers[-1]
    original = layer.mlp.projection
    if layer.mlp.read_memory is not None or not isinstance(original, torch.nn.Linear):
        raise ValueError('Expected a frozen native last-layer projection')
    data = json.loads(args.language_replay.read_text(encoding='utf-8'))['dialogues']
    topics = {}
    for row in data:
        topics.setdefault(row['topic'], row['turns'][0][0])
    plain_prompts = [prompt_ids(tokenizer, question) for question in list(topics.values())[:32]]
    train_views = [view for pair in task for view in pair]
    held_views = [view for pairs in evaluation.values() for pair in pairs for view in pair]
    task_states, task_reference = capture(model, layer, [view.ids for view in train_views], tokenizer.pad_token_id, 'train')
    held_states, held_reference = capture(model, layer, [view.ids for view in held_views], tokenizer.pad_token_id, 'held')
    replay, baseline = capture(model, layer, plain_prompts, tokenizer.pad_token_id, 'ordinary replay')
    with torch.no_grad():
        live_scores = model.lm_head(held_reference[:12].to(model.device)).float()
        replay_scores = scores(model, layer, held_states[:12])
        parity = float((live_scores - replay_scores).abs().max())
        if parity > .15 or not torch.equal(live_scores.argmax(-1), replay_scores.argmax(-1)):
            raise ValueError('Retained last-layer residuals differed from the model forward')
        guard_reference = model.lm_head(baseline.to(model.device)).float().log_softmax(-1).cpu()
    targets = torch.tensor([view.answer for view in train_views])
    atomic_save(dict(train=task_states, train_reference=task_reference, train_targets=targets,
                     held=held_states, held_reference=held_reference, replay=replay,
                     replay_reference=baseline, inputs=provenance, sources=live.store.sources,
                     train_prompts=[row.ids for row in train_views], held_prompts=[row.ids for row in held_views],
                     evaluation_sizes={key: len(value) for key, value in evaluation.items()}),
                args.output / 'last-layer-states.pt')
    results = {}
    for mode in ('frozen', 'fixed_order', 'permuted'):
        report = {}
        if mode != 'frozen':
            torch.manual_seed(SEED)
            adapter = ZeroInitLowRankLinear(original, 16, parameter_dtype=torch.float32)
            layer.mlp.projection = adapter
            order = list(range(len(train_views))) if mode == 'permuted' else [2 * i for i in range(len(task)) for _ in range(2)]
            report['loss'] = train(model, layer, adapter, task_states, targets, order, replay, guard_reference)
            _, direct = capture(model, layer, [row.ids for row in held_views[:4]], tokenizer.pad_token_id, f'{mode} parity')
            with torch.no_grad():
                actual = model.lm_head(direct.to(model.device)).float()
                cached = scores(model, layer, held_states[:4])
                report['fitted_full_forward_error'] = float((cached - actual).abs().max())
                if report['fitted_full_forward_error'] > .15 or not torch.equal(actual.argmax(-1), cached.argmax(-1)):
                    raise ValueError('Fitted residual replay changed the native token decision')
        predictions = next_choices(model, layer, held_states, held_views, letters)
        cursor = 0
        for split, pairs in evaluation.items():
            batch = predictions[cursor:cursor + 2 * len(pairs)]
            report[split], cutoff = grade(pairs, batch, None if split == 'calibration' else cutoff)
            cursor += 2 * len(pairs)
        report['cutoff'] = cutoff
        with torch.no_grad():
            after = scores(model, layer, replay).cpu().log_softmax(-1)
            report['ordinary_reference_kl'] = float(F.kl_div(after, guard_reference, log_target=True, reduction='batchmean'))
        report['ordinary'] = language_guard(live)
        report['memory'] = memory_guard(live)
        if mode != 'frozen':
            path = args.output / f'{mode}.pt'
            atomic_save(dict(rank=16, layer=len(model.model.layers) - 1, module='mlp.projection',
                             down=adapter.down.detach().cpu(), up=adapter.up.detach().cpu(), sources=live.store.sources,
                             inputs=provenance, cutoff=cutoff), path)
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if not torch.equal(saved['down'], adapter.down.cpu()) or not torch.equal(saved['up'], adapter.up.cpu()):
                raise ValueError('Saved adapter changed its learned values')
            report['adapter_sha256'] = sha(path)
        layer.mlp.projection = original
        if sha(database) != memory_sha:
            raise ValueError('Training or verification changed the isolated memory bank')
        results[mode] = report
        print(mode, report['fresh'], 'memory', sum(row['correct'] for row in report['memory']), flush=True)
    if {str(path): sha(path) for path in inputs} != provenance:
        raise ValueError('Frozen run inputs changed')
    write(args.output / 'result.json', dict(conditions=results, task_cases=len(task), steps=TASK_STEPS,
                                            parity_max_logit_error=parity, sources=live.store.sources,
                                            inputs=provenance, memory_sha256=memory_sha,
                                            seconds=time.perf_counter() - started))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('active', 'training-review', 'training-negative-labels', 'held-review', 'held-negative-labels',
                 'language-replay', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    main(parser.parse_args())
