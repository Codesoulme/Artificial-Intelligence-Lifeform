"""Train a research-only adapter for choosing text, UI, or mixed presentation."""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_local_baseline import MODEL, PROMPTS, WEIGHT_SHA, sha
from spora.free_adapter import FORMAT_V2, ZeroInitLowRankLayerResidual, load_free_adapter_bundle
from spora.generative_ui_protocol import FORMAT, UI_BLOCK_PATTERN, extract_generative_ui, parse_generative_ui
from spora.research_lowrank_residual import ZeroInitLowRankLinear


SEED = 619150
LAYERS = (27,)
CONTRACT = (
    '\n\n[呈现约定]\n'
    '根据请求选择纯文字、可操作界面或文字加界面。界面使用一个 spora-ui 代码块，'
    f'内容为 {FORMAT} JSON。仅用 text、heading、button、row、col 组件；'
    '按钮要有 select 动作，载荷 intent 应等于按钮选项。只用文字时不要输出界面块。'
)


def ui_spec(labels, layout='col'):
    children = [{
        'id': f'choice-{i}', 'type': 'button', 'props': {'label': label},
        'actions': [{'id': f'select-{i}', 'kind': 'select', 'label': label,
                     'payload': {'intent': label}}],
    } for i, label in enumerate(labels)]
    root = {'id': 'root', 'type': layout, 'props': {'gap': 1}, 'children': children}
    return parse_generative_ui({'format': FORMAT, 'root': root})


def serialize(spec):
    return '```spora-ui\n' + spec.to_json() + '\n```'


def make_cases():
    train = []
    for i, (prompt, labels, layout, meaning) in enumerate((
        ('周末我可以阅读或散步，给我两个竖排选项。', ('阅读', '散步'), 'col', '阅读是安静活动，散步可以到户外走动。'),
        ('文件可保留或删除，请横向列出让我选。', ('保留', '删除'), 'row', '保留文件会继续保存，删除会将它移除。'),
        ('会议在上午或下午，做成两个可点击选项。', ('上午', '下午'), 'col', '上午和下午是两个不同的时段。'),
        ('墙面用红色还是蓝色？并排显示两个按钮。', ('红色', '蓝色'), 'row', '红色与蓝色是两种不同的颜色。'),
        ('我可以乘火车或汽车，竖排显示选择项。', ('火车', '汽车'), 'col', '火车在轨道上运行，汽车行驶在道路上。'),
        ('把今天和明天作为两个横排按钮供我选择。', ('今天', '明天'), 'row', '今天是当前日期，明天是它之后的一天。'),
    )):
        train.append({'id': f'train-ui-{i}', 'mode': 'ui', 'question': prompt,
                      'answer': serialize(ui_spec(labels, layout)), 'labels': labels, 'layout': layout})
        train.append({'id': f'train-mixed-{i}', 'mode': 'mixed',
                      'question': prompt + ' 简短说明选项的区别。',
                      'answer': meaning + '\n' + serialize(ui_spec(labels, layout)),
                      'labels': labels, 'layout': layout, 'meaning': meaning})
    for i, (question, answer) in enumerate((
        ('9 加 4 等于多少？只给结果。', '13'),
        ('树叶通常为什么是绿色的？简短回答。', '因为叶绿素会吸收部分光并反射绿色光。'),
        ('把 8、3、5 从小到大排列。', '3、5、8'),
        ('如果不知道今天的气温，应当怎样回答？', '我不知道今天的气温。'),
        ('水在标准气压下约多少摄氏度沸腾？', '约 100 摄氏度。'),
        ('15 减 7 等于多少？只给结果。', '8'),
    )):
        train.append({'id': f'train-text-{i}', 'mode': 'text', 'question': question, 'answer': answer})

    held = []
    for i, (prompt, labels, layout, meaning) in enumerate((
        ('这条消息稍后处理还是现在处理？放两个横排选择键。', ('稍后', '现在'), 'row',
         '稍后处理会延后，现在处理则立即开始。'),
        ('饮料选柠檬水或苹果汁，竖排按钮并让我决定。', ('柠檬水', '苹果汁'), 'col',
         '柠檬水有柑橘风味，苹果汁来自苹果。'),
        ('用横排可点击选项让我挑靠窗或靠走道的位置。', ('靠窗', '靠走道'), 'row',
         '靠窗的位置邻近窗户，靠走道的位置邻近通道。'),
    )):
        held.append({'id': f'held-ui-{i}', 'mode': 'ui', 'question': prompt,
                     'answer': serialize(ui_spec(labels, layout)), 'labels': labels, 'layout': layout})
        held.append({'id': f'held-mixed-{i}', 'mode': 'mixed',
                     'question': prompt + ' 也简单比较一下。',
                     'answer': meaning + '\n' + serialize(ui_spec(labels, layout)),
                     'labels': labels, 'layout': layout, 'meaning': meaning})
    for i, (question, answer) in enumerate((
        ('18 除以 3 等于多少？只写数字。', '6'),
        ('冰会浮在水面还是沉底？简短回答。', '通常浮在水面。'),
        ('将 6、2、4 按从小到大排列。', '2、4、6'),
    )):
        held.append({'id': f'held-text-{i}', 'mode': 'text', 'question': question, 'answer': answer})
    return {'train': train, 'held': held}


def dataset_digest(groups):
    data = json.dumps(groups, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


def encode_rows(tokenizer, rows):
    result = []
    for row in rows:
        prompt = closed_think_inputs(tokenizer, row['question'] + CONTRACT, 'cpu')['input_ids'][0]
        answer = tokenizer(row['answer'] + tokenizer.eos_token, add_special_tokens=False,
                           return_tensors='pt')['input_ids'][0]
        if answer.ndim != 1 or not answer.numel() or answer[-1].item() != tokenizer.eos_token_id:
            raise ValueError(f"Invalid target sequence for {row['id']}")
        result.append((row, prompt, answer))
    return result


def sequence_loss(model, prompt, answer, *, device='cuda'):
    prompt, answer = prompt.to(device), answer.to(device)
    inputs = torch.cat((prompt, answer[:-1])).unsqueeze(0)
    precision = torch.autocast('cuda', dtype=torch.float16) if device == 'cuda' else nullcontext()
    with precision:
        logits = model(input_ids=inputs, use_cache=False).logits
    selected = logits[0, prompt.numel() - 1:prompt.numel() + answer.numel() - 1].float()
    return F.cross_entropy(selected, answer)


@torch.inference_mode()
def generate(model, tokenizer, question, max_tokens):
    prompt = closed_think_inputs(tokenizer, question, 'cuda')
    output = model.generate(**prompt, use_cache=True, do_sample=False, max_new_tokens=max_tokens,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    ids = output[0, prompt['input_ids'].shape[1]:].tolist()
    return {'raw': tokenizer.decode(ids, skip_special_tokens=True).strip(),
            'ended': bool(ids and ids[-1] == tokenizer.eos_token_id), 'tokens': ids}


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate UI field')
    return obj


def score(row, raw, ended):
    if not ended:
        return {'passed': False, 'reason': 'truncated', 'mode': None}
    if '```' not in raw:
        if row['mode'] != 'text':
            return {'passed': False, 'mode': 'text', 'error': 'missing UI'}
        exact = raw.strip().rstrip('。.!！') == row['answer'].rstrip('。.!！')
        return {'passed': exact, 'mode': 'text', 'exact_text': exact}
    block = UI_BLOCK_PATTERN.search(raw)
    if not block or raw.count('```') != 2 or block['label'].lower() != 'spora-ui':
        return {'passed': False, 'mode': None, 'error': 'Expected one spora-ui block'}
    try:
        json.loads(block['body'], object_pairs_hook=unique_fields)
    except (ValueError, RecursionError) as error:
        return {'passed': False, 'mode': None, 'error': str(error)}
    parts = extract_generative_ui(raw)
    if parts.spec is None:
        return {'passed': False, 'mode': None, 'error': parts.error or 'missing UI'}
    prose = parts.text.strip()
    mode = 'mixed' if prose else 'ui'
    if row['mode'] == 'text':
        return {'passed': False, 'mode': mode}
    root = parts.spec.root
    labels = [node.props.get('label') for node in root.children]
    matching = (not root.actions and labels == list(row['labels']) and all(
        node.type == 'button' and not node.children and len(node.actions) == 1
        and node.actions[0].label == label and node.actions[0].kind == 'select'
        and node.actions[0].payload == {'intent': label}
        for label, node in zip(labels, root.children)))
    layout_ok = root.type == row['layout']
    # Coverage only: correctness of the comparison still needs independent review.
    prose_ok = mode == row['mode'] and (not prose or all(label in prose for label in row['labels']))
    return {'passed': matching and layout_ok and prose_ok,
            'mode': mode, 'labels': labels,
            'actions_match': matching, 'layout_match': layout_ok,
            'prose_match': prose_ok, 'needs_semantic_review': bool(prose)}


def evaluate(model, tokenizer, groups, budget):
    rows = []
    for group, cases in groups.items():
        for row in cases:
            output = generate(model, tokenizer, row['question'] + CONTRACT, budget)
            rows.append({'group': group, 'id': row['id'], 'mode_expected': row['mode'],
                         **output, 'score': score(row, output['raw'], output['ended'])})
    controls = [generate(model, tokenizer, question, budget) for question in PROMPTS]
    return rows, controls


def summarize(rows):
    summary = {}
    for group in ('train', 'held'):
        subset = [r for r in rows if r['group'] == group]
        summary[group] = {mode: {'passed': sum(r['score']['passed'] for r in subset
                                               if r['mode_expected'] == mode),
                                 'total': sum(r['mode_expected'] == mode for r in subset)}
                          for mode in ('text', 'ui', 'mixed')}
        summary[group].update(mode_correct=sum(r['score']['mode'] == r['mode_expected'] for r in subset),
                              layout=sum(r['score'].get('layout_match', False) for r in subset),
                              bindings=sum(r['score'].get('actions_match', False) for r in subset),
                              truncated=sum(not r['ended'] for r in subset))
    return summary


def main(args):
    args.output = args.output.resolve()
    if not args.output.is_relative_to((ROOT / 'runs').resolve()) or args.output.is_relative_to(MODEL.resolve()):
        raise ValueError('Use a new isolated directory under runs')
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Unexpected DeepSeek backbone')
    groups = make_cases()
    digest = dataset_digest(groups['train'])
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    encoded = encode_rows(tokenizer, groups['train'])
    for row, _, answer in encoded + encode_rows(tokenizer, groups['held']):
        if answer.numel() > args.max_new_tokens:
            raise ValueError(f"{row['id']} needs {answer.numel()} tokens including EOS")
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
                                                 torch_dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
    model.requires_grad_(False)
    parent_rows, parent_controls = evaluate(model, tokenizer, groups, args.max_new_tokens)
    print({'parent_baseline_complete': len(parent_rows)}, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'parent.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(base_sha256=WEIGHT_SHA, cases_sha256=dataset_digest(groups), rows=parent_rows,
                       controls=parent_controls, control_questions=PROMPTS,
                       max_new_tokens=args.max_new_tokens, script_sha256=sha(Path(__file__))),
                  stream, ensure_ascii=False, indent=2)
    if len(model.model.layers) <= max(LAYERS):
        raise ValueError('Unexpected decoder depth')
    layer_adapters = {}
    for index in LAYERS:
        layer_adapters[index] = ZeroInitLowRankLayerResidual(model.model.layers[index], args.rank,
                                                              parameter_dtype=torch.float32)
        model.model.layers[index] = layer_adapters[index]
    output_adapter = ZeroInitLowRankLinear(model.lm_head, args.rank, parameter_dtype=torch.float32)
    model.lm_head = output_adapter
    params = [p for module in (*layer_adapters.values(), output_adapter) for p in (module.down, module.up)]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0., foreach=False)
    if {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('Unexpected trainable parameters')
    losses = []
    model.train()
    order = list(range(len(encoded)))
    random.Random(SEED).shuffle(order)
    for step in range(args.steps):
        if step and step % len(order) == 0:
            random.Random(SEED + step).shuffle(order)
        row, prompt, answer = encoded[order[step % len(order)]]
        loss = sequence_loss(model, prompt, answer)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        optimizer.step()
        losses.append({'step': step + 1, 'id': row['id'], 'loss': float(loss.detach()), 'grad_norm': grad})
        if (step + 1) % 12 == 0:
            print({'step': step + 1, 'loss': losses[-1]['loss']}, flush=True)
    model.eval()
    candidate = args.output / 'adapter.pt'
    state = {'format': FORMAT_V2, 'rank': args.rank,
             'layer_states': {str(i): {'down': a.down.detach().cpu(), 'up': a.up.detach().cpu()}
                              for i, a in layer_adapters.items()},
             'projection_states': {},
             'output_head_state': {'down': output_adapter.down.detach().cpu(),
                                   'up': output_adapter.up.detach().cpu()},
             'base_sha256': WEIGHT_SHA, 'training_data_sha256': digest,
             'training_script_sha256': sha(Path(__file__)), 'layers': list(LAYERS)}
    torch.save(state, candidate)
    rows, controls = evaluate(model, tokenizer, groups, args.max_new_tokens)
    del model, layer_adapters, output_adapter, optimizer, params, loss
    torch.cuda.empty_cache()
    reloaded = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
                                                    torch_dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
    reloaded.requires_grad_(False)
    bundle = load_free_adapter_bundle(reloaded, candidate, expected_base_sha256=WEIGHT_SHA)
    for index, adapter in bundle['layers'].items():
        reloaded.model.layers[index] = adapter
    reloaded.lm_head = bundle['output_head']
    parity = []
    for row in groups['held']:
        replay = generate(reloaded, tokenizer, row['question'] + CONTRACT, args.max_new_tokens)
        expected = next(item for item in rows if item['id'] == row['id'])
        parity.append({'id': row['id'], 'same': replay['tokens'] == expected['tokens']})
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Base model changed during isolated adapter experiment')
    summary, parent_summary = summarize(rows), summarize(parent_rows)
    report = {'format': 'spora-ui-mode-adapter-v1', 'base_sha256': WEIGHT_SHA,
              'adapter_sha256': sha(candidate), 'script_sha256': sha(Path(__file__)),
              'training_data_sha256': digest, 'seed': SEED, 'layers': list(LAYERS),
              'held_sha256': dataset_digest(groups['held']), 'max_new_tokens': args.max_new_tokens,
              'control_questions': PROMPTS, 'controls': controls, 'parent_controls': parent_controls,
              'rank': args.rank, 'steps': args.steps, 'lr': args.lr,
              'loss_first': losses[0]['loss'], 'loss_last': losses[-1]['loss'],
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'seconds': perf_counter() - started, 'parent_summary': parent_summary,
              'summary': summary, 'parent_rows': parent_rows, 'rows': rows,
              'held_reload_exact': all(row['same'] for row in parity), 'reload_rows': parity,
              'published': False, 'training_is_synthetic': True,
              'limitations': ['Small synthetic mode-and-component supervision.',
                              'Mixed prose checks label coverage only. Text uses exact reference matching.',
                              'The prompt includes a presentation contract and closes the reasoning prefix.',
                              'No action outcome revision or real user experience.',
                              'No default runtime entry uses this candidate.']}
    with (args.output / 'result.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'parent_summary': parent_summary, 'summary': summary,
                      'held_reload_exact': report['held_reload_exact'],
                      'seconds': report['seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--rank', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--max-new-tokens', type=int, default=192)
    options = parser.parse_args()
    if options.steps < 1 or options.rank < 1 or not 0 < options.lr <= .01:
        parser.error('Invalid training settings')
    main(options)
