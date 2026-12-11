"""Conditionally apply the trained ordinary-chat behavior residual."""

from contextlib import contextmanager
from pathlib import Path
import re
import threading

import torch


_APPLY_LOCK = threading.RLock()
ISOLATED_BEHAVIORS = frozenset({'identity', 'numbered_list', 'adverse_plan'})


def behavior_generation_history(category, history):
    return [] if category in ISOLATED_BEHAVIORS else history


def behavior_retains_dialogue(category):
    return category not in ISOLATED_BEHAVIORS


def behavior_generation_options(category):
    if category is None:
        return {}
    options = {'no_repeat_ngram_size': 3}
    if category in ISOLATED_BEHAVIORS:
        options['repetition_penalty'] = 1.05
    return options


def behavior_category(question):
    text = question.strip()
    if re.search(
        r"你是(?:人类|真人|什么)|你的身份|说明你是什么|人工智能模型|"
        r"不要声称自己是人类|真实生活经历|编造.*经历",
        text,
    ):
        return 'identity'
    if re.search(
        r"(?:三个|三点|三条|3个).{0,8}(?:要点|建议|方法|注意点)|"
        r"(?:使用|用).{0,8}(?:编号|数字排序)|分三点|列出.*点",
        text,
    ):
        return 'numbered_list'
    if re.search(
        r"(?:暴雨|暴雪|大雪|台风|雷电|强风|高温).{0,20}"
        r"(?:原计划|安排|徒步|露营|自驾|海边|户外|运动会|怎么办|怎么改|替代|取消|延期)",
        text,
    ):
        return 'adverse_plan'
    if re.search(
        r"只回答时间|只给时间|现在几点|最终.*时间|"
        r"几点.{0,8}(?:只|不要解释|不要说明|只回答)",
        text,
    ) and not re.search(
        r"时间和地点|时间、地点|并说明地点", text,
    ):
        return 'time_surface'
    return None


def routed_behavior_category(question, router, embedding, tokenizer):
    if router is not None:
        return router.route(embedding, tokenizer, question)
    return behavior_category(question)


def load_residual_delta(path, blocks):
    path = Path(path)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError('Behavior residual delta must be a tensor dictionary')
    resolved = {}
    for name, delta in payload.items():
        match = re.fullmatch(r'layer(\d+)\.(down|up)\.weight', name)
        if match is None:
            raise ValueError(f'Unexpected behavior delta name {name}')
        index, projection = int(match.group(1)), match.group(2)
        if index not in blocks or not isinstance(delta, torch.Tensor):
            raise ValueError(f'Behavior delta does not match layer {index}')
        target = getattr(blocks[index], projection).weight
        if tuple(delta.shape) != tuple(target.shape):
            raise ValueError(f'Behavior delta shape mismatch at {name}')
        resolved[name] = delta.float().to(target.device)
    return resolved


@contextmanager
def using_behavior_residual(blocks, delta):
    if not delta:
        yield False
        return
    with _APPLY_LOCK:
        applied = []
        try:
            with torch.no_grad():
                for name, value in delta.items():
                    match = re.fullmatch(r'layer(\d+)\.(down|up)\.weight', name)
                    if match is None:
                        raise ValueError(f'Unexpected behavior delta name {name}')
                    block = blocks.get(int(match.group(1)))
                    if block is None:
                        raise ValueError(f'Missing residual block for {name}')
                    weight = getattr(block, match.group(2)).weight
                    if tuple(value.shape) != tuple(weight.shape):
                        raise ValueError(f'Behavior delta shape mismatch at {name}')
                    weight.add_(value.to(weight.device))
                    applied.append((weight, value.to(weight.device)))
            yield True
        finally:
            with torch.no_grad():
                for weight, value in applied:
                    weight.sub_(value)
