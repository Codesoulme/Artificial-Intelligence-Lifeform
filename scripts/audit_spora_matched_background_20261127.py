"""Compare matched token-length backgrounds across four existing layer layouts."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'runs/open-base-deps')]

import torch
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, sha
from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_spora_runtime_chat import CHECKPOINT
from spora.language_training import frozen_digest
from spora.structure_transfer import SPORALayerReplacement

OUT = ROOT / 'runs/research/matched-background-factor-20261127-v1'
REPEAT = '窗边有一本书，桌旁有一盏灯。' * 30
DIVERSE = ('街角的邮局早晨开门。旧木桥旁种着两棵树。远处传来轻微的雨声。'
           '一辆公交车驶过广场。河岸的石阶铺满落叶。有人在室内整理画册。'
           '山坡上有一座小凉亭。港口的船只已经靠岸。午后的阳光照进走廊。'
           '纸箱里放着几支铅笔。风把布帘吹向一旁。小路尽头是一片草地。'
           '窗台上摆着一个花盆。图书馆的钟指向三点。远山笼罩着淡淡的雾。'
           '一只鸟停在屋顶边缘。木桌上摊开一张地图。走廊尽头有扇蓝色的门。') * 3
CASES = (
    ('drink', '小岚', '喜欢的饮品', ('橙汁', '牛奶')),
    ('fruit', '小岳', '喜欢的水果', ('西瓜', '芒果')),
    ('job', '阿清', '从事的职业', ('教师', '医生')),
    ('place', '阿航', '去过的地点', ('公园', '车站')),
)
LIMIT = 64


def matched_backgrounds(tokenizer):
    raw = {'repeated': REPEAT, 'diverse': DIVERSE}
    ids = {k: tokenizer.encode(v, add_special_tokens=False) for k, v in raw.items()}
    for n in range(96, 129):
        texts = {k: tokenizer.decode(v[:n], clean_up_tokenization_spaces=False) for k, v in ids.items()}
        if all('\ufffd' not in value and tokenizer.encode(value, add_special_tokens=False) == ids[key][:n]
               for key, value in texts.items()):
            return n, texts
    raise ValueError('Could not find equally sized lossless backgrounds')


def save(rows, complete, started, hashes, backgrounds, bg_tokens):
    record = {'status': 'complete' if complete else 'in_progress', 'rows': rows,
              'source_hashes': hashes, 'backgrounds': backgrounds, 'background_tokens': bg_tokens,
              'max_new_tokens': LIMIT, 'seconds': time.perf_counter() - started,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['Eight authored fact variants in four families, not a final evaluation.',
                              'Answers are supplied in the prompt; memory is disabled.',
                              'Background semantic content differs along with repetition.',
                              'String checks are screening only; manual semantic review is required.',
                              'Closed think and greedy generation do not match official sampling guidance.']}
    tmp = OUT / 'result.tmp'
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(OUT / 'result.json')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    if SOURCE.resolve() != CHECKPOINT.resolve():
        raise ValueError('Different source checkpoint')
    paths = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json')
    hashes = {str(p): sha(p) for p in paths}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    decoder, tokenizer, originals, replacements, organism, state = load_layer_pair()
    if tuple(sorted(originals)) != (6, 12) or not all(
        isinstance(replacements[i], SPORALayerReplacement) for i in (6, 12)):
        raise ValueError('Unexpected replacement inventory')
    before = frozen_digest(organism, state)
    bg_tokens, backgrounds = matched_backgrounds(tokenizer)
    cases = []
    for family, name, relation, values in CASES:
        for value in values:
            other = values[1] if value == values[0] else values[0]
            suffix = f'\n记录：{name}{relation}是{value}。\n问题：{name}{relation}是什么？请简短回答。'
            per_background = {}
            for label, background in backgrounds.items():
                prompt = background + suffix
                inputs = closed_think_inputs(tokenizer, prompt, 'cuda')
                per_background[label] = (prompt, inputs)
            r = per_background['repeated'][1]['input_ids'][0]
            d = per_background['diverse'][1]['input_ids'][0]
            suffix_width = len(tokenizer.encode(suffix + '</think>\n\n', add_special_tokens=False))
            if r.numel() != d.numel() or not torch.equal(r[-suffix_width:], d[-suffix_width:]):
                raise ValueError('Prompt lengths or fact suffix do not match')
            cases.append((family, name, relation, value, other, per_background))
    arms = (('none', ()), ('layer6', (6,)), ('layer12', (12,)), ('both', (6, 12)))
    rows = []
    try:
        for arm, active in arms:
            for index in (6, 12):
                decoder.base.model.layers[index] = replacements[index] if index in active else originals[index]
            for family, name, relation, value, other, variants in cases:
                for condition, (prompt, inputs) in variants.items():
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    with torch.inference_mode():
                        ids = decoder.generate(**inputs, use_cache=True, max_new_tokens=LIMIT, do_sample=False,
                                               temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id,
                                               eos_token_id=tokenizer.eos_token_id)
                    torch.cuda.synchronize()
                    tail = ids[0, inputs['input_ids'].shape[1]:].tolist()
                    answer = tokenizer.decode(tail, skip_special_tokens=True).strip()
                    rows.append({'arm': arm, 'active_layers': list(active), 'family': family, 'name': name,
                                 'relation': relation, 'condition': condition, 'expected': value,
                                 'alternate': other, 'prompt': prompt, 'input_ids': inputs['input_ids'][0].tolist(),
                                 'output_ids': tail, 'answer': answer, 'contains_target': value in answer,
                                 'contains_alternate': other in answer, 'ended_eos': tokenizer.eos_token_id in tail,
                                 'seconds': time.perf_counter() - begin})
                    save(rows, False, started, hashes, backgrounds, bg_tokens)
                    print(json.dumps({'completed': len(rows), 'arm': arm, 'family': family,
                                      'condition': condition, 'answer': answer}, ensure_ascii=False), flush=True)
    finally:
        for index in (6, 12):
            decoder.base.model.layers[index] = replacements[index]
    if frozen_digest(organism, state) != before or any(sha(p) != hashes[str(p)] for p in paths):
        raise ValueError('Protected input changed')
    save(rows, True, started, hashes, backgrounds, bg_tokens)


if __name__ == '__main__':
    main()
