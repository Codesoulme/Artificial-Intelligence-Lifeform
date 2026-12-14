"""Adapt only layer 22 with paired role revisions, then evaluate restored weights."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_chat_backbones import FILES
from scripts.audit_spora_revision_slot_binding import (
    POSITIONS, MODEL, AutoTokenizer, digest, encode, evaluate, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, paired_cases, torch, using,
)
from scripts.train_spora_recurrent_counterfactual import checkpoint_layers, fit, save_training, store_json
from spora.research_recurrent_decode import replace


TRAIN_SCENES = (
    (('签到', '领票'), ('杉港室', '梨风馆', '泉朝楼'), 0),
    (('寄存', '领取'), ('禾湾厅', '霜门台', '横枝房'), 1),
    (('面谈', '登记'), ('帆水园', '书河院', '迟云轩'), 1),
    (('装车', '交货'), ('雪白坡', '鹤苗站', '春波铺'), 0),
    (('洗片', '取相'), ('南谷居', '花石弄', '枫平馆'), 1),
    (('晨读', '自习'), ('花柏屋', '月照堂', '溪泉阁'), 0),
    (('盖章', '交表'), ('秋雨岛', '平桂场', '旧瓦宅'), 0),
    (('迎宾', '用餐'), ('锦山院', '玉棠斋', '浅滩屋'), 1),
    (('录音', '剪辑'), ('新莲巷', '柳渠棚', '东旗厂'), 1),
    (('换票', '入场'), ('谷影舍', '风牧岭', '灵舟亭'), 0),
    (('考试', '候场'), ('金榕楼', '纸帘馆', '雁边厅'), 1),
    (('试装', '修补'), ('墨沟室', '兰林坊', '银水埠'), 0),
)
QUESTIONS = (
    '告诉大家{a}和{b}分别要去哪儿。',
    '请重写最后的通知，把{a}地点和{b}地点都说清楚。',
    '用一句话说清改完以后在哪儿{a}、在哪儿{b}。',
)


def make_pairs(tokenizer):
    held = list(paired_cases())
    held_words = {word for case in held for word in (*case['roles'], *case['places'])}
    pairs = []
    for index, (roles, places, edited_index) in enumerate(TRAIN_SCENES):
        if held_words.intersection((*roles, *places)):
            raise ValueError('Training roles and locations must be disjoint from the evaluation cases')
        question = QUESTIONS[index % len(QUESTIONS)].format(a=roles[0], b=roles[1])
        originals = []
        for ordering in (roles, roles[::-1]):
            old = dict(zip(ordering, places[:2], strict=True))
            edited, kept = ordering[edited_index], ordering[1 - edited_index]
            current = old | {edited: places[2]}
            opening = f'{ordering[0]}在{places[0]}，{ordering[1]}在{places[1]}。'
            update = (f'{edited}换到{places[2]}，{kept}照旧。' if index % 2
                      else f'只改{edited}，改在{places[2]}。其他安排保持原样。')
            history = [{'role': 'user', 'content': '帮我记录一下，' + opening},
                       {'role': 'assistant', 'content': opening},
                       {'role': 'user', 'content': update}, {'role': 'assistant', 'content': '好。'},
                       {'role': 'user', 'content': question}]
            answer = '，'.join(f'{role}在{current[role]}' for role in roles) + '。'
            encoded = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
            fields = []
            for role in roles:
                start = answer.index(current[role])
                end = start + len(current[role])
                group = tuple(k for k, (low, high) in enumerate(encoded.offset_mapping)
                              if low < high and low < end and high > start)
                if not group:
                    raise ValueError('A supervised answer lacks an encoded location')
                fields.append(group)
            answer_ids = [*encoded.input_ids, tokenizer.eos_token_id]
            inputs = [*encode(tokenizer, history), *encoded.input_ids]
            originals.append((inputs, answer_ids, tuple(fields)))
        (one, a, a_fields), (two, b, b_fields) = originals
        difference = next(i for i, (first, second) in enumerate(zip(a, b)) if first != second)
        if difference not in a_fields[0] or difference not in b_fields[0]:
            raise ValueError('The swapped answer must first diverge on the first role’s location')
        pairs.append(((one, a, difference, b[difference], a_fields), (two, b, difference, a[difference], b_fields)))
    return pairs


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    protected = (Path(__file__), Path(__file__).with_name('audit_spora_revision_slot_binding.py'),
                 args.checkpoint, args.reference, *(MODEL / n for n in FILES),
                 *(args.layer22 / name for name in ('attention.pt', 'comparison.json')))
    sources = {str(path): digest(path) for path in protected}
    prior = json.loads(args.reference.read_text(encoding='utf-8'))
    overlapping = sources.keys() & prior['sources'].keys()
    if str(args.checkpoint) not in overlapping or any(sources[k] != prior['sources'][k] for k in overlapping):
        raise ValueError('The held-out reference used different evaluation inputs or starting weights')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    pairs = make_pairs(tokenizer)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    individual = frozen_digest(runtime.organism, runtime.state)
    if individual != prior['individual_sha256']:
        raise ValueError('The held-out reference used a different individual')
    parent_sha = sources[str(args.checkpoint)]
    trained = load_recurrent_replacements(decoder, (args.layer22,), parent_sha)
    if tuple(trained) != (22,):
        raise ValueError('Expected one layer-22 recurrent candidate')
    block, replacement = trained[22]
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    replacement.batched_training = True
    replacement.core.train().requires_grad_(True)
    with replace(block, replacement), checkpoint_layers(decoder, 23):
        trace = fit(decoder, trained, pairs, args.steps, args.learning_rate, args.field_weight)
    replacement.core.eval().requires_grad_(False)
    save_training(args, trained, sources, parent_sha, individual, trace, len(pairs), torch.cuda.max_memory_allocated())
    candidate = load_recurrent_replacements(decoder, (args.output / 'layer-22',), parent_sha)
    with torch.inference_mode(), using(candidate, 'recurrent'):
        held = evaluate('trained-layer22', decoder, tokenizer, list(paired_cases()))
    if (frozen_digest(runtime.organism, runtime.state) != individual
            or any(digest(filename) != sources[str(filename)] for filename in protected)):
        raise ValueError('A protected file or individual changed during training')
    store_json(args.output / 'result.json', {'before': prior['arms']['layer22'], 'after': held,
               'seconds': perf_counter() - started, 'individual_sha256': individual, 'sources': sources})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ('checkpoint', 'layer22', 'reference', 'output'):
        cli.add_argument(argument, type=Path)
    cli.add_argument('--steps', type=int, default=24)
    cli.add_argument('--learning-rate', type=float, default=.0005)
    cli.set_defaults(field_weight=1., segment_supervision=False)
    main(cli.parse_args())
