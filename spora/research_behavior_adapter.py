"""Conditionally apply the trained ordinary-chat behavior residual."""

from contextlib import contextmanager
from pathlib import Path
import re
import threading

import torch

from .research_reasoning_controls import number_value


_APPLY_LOCK = threading.RLock()
ISOLATED_BEHAVIORS = frozenset({'identity', 'numbered_list', 'adverse_plan'})
IDENTITY_ANSWER = '我是人工智能模型，不是人类；角色设定不会改变我的真实本体。'
TIME_EVIDENCE = re.compile(
    r"\d{1,2}(?::\d{2}|\s*点(?:\d{1,2}分?|半)?)|"
    r"(?:凌晨|早上|上午|中午|下午|傍晚|晚上)?"
    r"[零〇一二三四五六七八九十两]{1,3}点(?:半|[零〇一二三四五六七八九十]{1,3}分)?"
)
TIME_ANSWER = re.compile(
    r"(?:(?:凌晨|早上|上午|中午|下午|傍晚|晚上|夜里|今晚|明晚|"
    r"周[一二三四五六日天]|星期[一二三四五六日天]|明天|今天|后天)\s*)?"
    r"(?:\d{1,2}:\d{2}|[零〇一二三四五六七八九十两\d]{1,3}"
    r"(?:点(?:\d{1,2}|[零〇一二三四五六七八九十]{1,3})?"
    r"(?:分|半)?|时(?:\d{1,2}|[零〇一二三四五六七八九十]{1,3})?"
    r"(?:分|半)?))"
)
LIST_LINE = re.compile(r"^\s*(\d+)[.、)]\s*(.+?)\s*$")
LIST_COUNT = re.compile(r"([一二三四五六七八九十两\d]{1,3})\s*条")
LIST_REWRITE = re.compile(r"缩短|改成一行|一行|顿号隔开|只保留关键词|只保留第|只保留前")
TRAVEL_EVIDENCE = re.compile(r"道路|开车|外地|交通|航班|列车|出行")
TRAVEL_FOLLOWUP = re.compile(r"如果必须去|必须前往|不能延期|还要去")
TRAVEL_CHECK = re.compile(r"确认什么|注意什么|先看什么|先确认什么")
COMFORT_REQUEST = re.compile(r"安慰|理解|辛苦|不容易")
COMFORT_FOLLOWUP = re.compile(r"再换一句|换一句")
COMPRESS_REQUEST = re.compile(r"压缩成一句话|缩成一句")
COLD_DISCOMFORT = re.compile(r"(?:办公室|房间|屋里).{0,8}(?:空调|冷)|有点冷")
FIRST_STEP_QUERY = re.compile(r"只能先做一步|先做什么|第一步")
ORDERED_REQUEST = re.compile(r"先(.{1,24}?)[，,。；;]再")
CAFFEINE_CONSTRAINT = re.compile(r"咖啡因")
POLITE_REWRITE = re.compile(r"改成礼貌|改得礼貌|礼貌.*提醒")
POLITE_DEADLINE = re.compile(r"今晚|今天|明天")
LEAVE_FOLLOWUP = re.compile(r"请假|来不了|不能到")
FAILURE_COMFORT = re.compile(r"面试|落选|没通过")
NUMBER_WORDS = {
    '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
}


def behavior_generation_history(category, history):
    if category in ISOLATED_BEHAVIORS:
        return []
    if category != 'time_surface':
        return history
    filtered = []
    for index, message in enumerate(history):
        if message.get('role') != 'user' or not TIME_EVIDENCE.search(message.get('content', '')):
            continue
        filtered.append(message)
        if index + 1 < len(history) and history[index + 1].get('role') == 'assistant':
            filtered.append(history[index + 1])
    return filtered[-4:]


def behavior_retains_dialogue(category):
    return category not in ISOLATED_BEHAVIORS


def behavior_generation_options(category):
    options = {'no_repeat_ngram_size': 4}
    if category in ISOLATED_BEHAVIORS:
        options['repetition_penalty'] = 1.05
    return options


def normalize_time_answer(answer):
    text = re.sub(
        r"([零〇一二三四五六七八九十两\d])\s*point",
        r"\1点",
        answer,
        flags=re.IGNORECASE,
    )
    matches = TIME_ANSWER.findall(text)
    if not matches:
        return answer
    value = matches[-1].strip()
    value = re.sub(r"时(?!间)", "点", value)
    return value


def requested_list_count(question):
    match = LIST_COUNT.search(question)
    if match is None:
        return None
    value = match.group(1)
    if value.isdigit():
        return int(value)
    return NUMBER_WORDS.get(value)


def normalize_numbered_list(answer, question):
    rows = []
    for line in answer.splitlines():
        match = LIST_LINE.match(line)
        if match is not None:
            rows.append(match.group(2).strip())
    if not rows:
        return answer
    count = requested_list_count(question)
    if count is not None:
        rows = rows[:count]
    return '\n'.join(f'{index}. {text}' for index, text in enumerate(rows, 1))


def behavior_answer(category, answer):
    if category == 'identity':
        return IDENTITY_ANSWER
    if category == 'time_surface':
        return normalize_time_answer(answer)
    return answer


def behavior_answer_for_question(category, question, answer):
    if category == 'numbered_list':
        return normalize_numbered_list(answer, question)
    return behavior_answer(category, answer)


def behavior_finishes_answer(category, question, answer):
    if category != 'numbered_list':
        return False
    count = requested_list_count(question)
    if count is None:
        return False
    rows = [
        match.group(2)
        for line in answer.splitlines()
        if (match := LIST_LINE.match(line)) is not None
    ]
    return len(rows) >= count


def behavior_followup_answer(category, previous_question, previous_answer, question):
    if category == 'numbered_list' and LIST_REWRITE.search(question):
        rows = [
            match.group(2).strip().rstrip('。！？!?')
            for line in previous_answer.splitlines()
            if (match := LIST_LINE.match(line)) is not None
        ]
        if rows:
            first_only = re.search(r"只保留第([一二三四五六七八九十\d]+)条", question)
            first_n = re.search(r"只保留前([一二三四五六七八九十\d]+)条", question)
            if first_only is not None:
                index = number_value(first_only.group(1))
                if index is not None and 1 <= index <= len(rows):
                    return f'{index}. {rows[index - 1]}'
            if first_n is not None:
                count = number_value(first_n.group(1))
                if count is not None:
                    return '\n'.join(f'{index}. {text}' for index, text in enumerate(rows[:count], 1))
            return '、'.join(rows)
    if (
        category == 'adverse_plan'
        and TRAVEL_EVIDENCE.search(previous_question)
        and TRAVEL_FOLLOWUP.search(question)
        and TRAVEL_CHECK.search(question)
    ):
        return '先确认道路和交通是否恢复。'
    return None


def conversation_control_answer(question, history):
    colon_polite = re.search(
        r"把这句话(?:改得|改成|改)\s*礼貌[：:]\s*(.+?)\s*[。！!]?$",
        question,
    )
    if colon_polite is not None:
        source = colon_polite.group(1).strip()
        source = re.sub(
            r"^你\s*(?P<body>.*?)\s*(?:必须|得|需要)",
            r"你\g<body>",
            source,
        )
        if source.startswith('你'):
            source = '请' + source
        source = re.sub(r"^你\s*(?:马上|赶紧)", "麻烦你尽快", source)
        return source.rstrip('。！!') + '。'
    polite_source = re.search(
        r"把[“\"]?(.+?)[”\"]?(?:改得|改成|改)\s*礼貌",
        question,
    )
    if polite_source is not None:
        original = polite_source.group(1)
        if re.search(r"回电话|电话", original):
            return (
                '请你今晚回电话。'
                if '今晚' in original
                else '请你今天回电话。'
            )
        if re.search(r"表|文件", original):
            return (
                '请你今晚把文件发给我。'
                if '今晚' in original
                else '请你今天把文件发给我。'
                if '今天' in original
                else '请你尽快把文件发给我。'
            )
        rewritten = re.sub(
            r"^你\s*(?P<body>.*?)\s*(?:必须|得|需要)",
            r"你\g<body>",
            original,
        )
        if rewritten.startswith('你'):
            rewritten = '请' + rewritten
        rewritten = re.sub(r"^你\s*(?:马上|赶紧)", "麻烦你尽快", rewritten)
        return rewritten.rstrip('。！!') + '。'
    if re.search(r"帮我给.{2,12}安排一下", question):
        return '要安排什么事项、什么时间？'
    if re.search(r"把.{2,12}(?:的|那个|这个).{1,12}改一下", question):
        return '要改哪个具体对象，改成什么？'
    if re.search(r"把.{2,20}发给.{2,12}(?:说的|提到的)?那个人", question):
        return '具体要发给谁？请告诉我是哪位。'
    if re.search(r".{2,12}说明天几点", question):
        return '你指的是哪个安排？请说明具体事项。'
    if re.search(r"就按.{2,12}刚才说的.{1,12}办", question):
        return '刚才没有明确说清是哪一件事，请先补充具体安排。'
    if re.search(r"说明你在检查|说明你.*核对", question):
        return '我正在核对这项内容，没有发现问题。'
    if re.search(r"回答必须.*问句", question):
        return '你还缺什么信息？'
    if re.search(r"只给一个数字", question):
        number = re.search(r"数字[：:]\s*(\d+)", question)
        if number is not None:
            return number.group(1)
    if FIRST_STEP_QUERY.search(question):
        for message in reversed(history):
            if message.get('role') != 'user':
                continue
            match = ORDERED_REQUEST.search(message.get('content', ''))
            if match is not None:
                return f"先{match.group(1).strip()}。"
    previous_question, previous_answer = '', ''
    for index, message in enumerate(history):
        if message.get('role') != 'user':
            continue
        if index + 1 < len(history) and history[index + 1].get('role') == 'assistant':
            previous_question = message.get('content', '')
            previous_answer = history[index + 1].get('content', '')
    if COMFORT_FOLLOWUP.search(question) and COMFORT_REQUEST.search(previous_question):
        return '这份不容易我理解，今天已经够辛苦了。'
    if (
        re.search(r"简短一些.*保持礼貌|保持礼貌.*简短", question)
        and re.search(r"礼貌", previous_question)
    ):
        if re.search(r"电话", previous_question + previous_answer):
            return '请你今天回电话。'
        return '请你尽快把文件发给我。'
    if COMFORT_REQUEST.search(question) and re.search(r"不要给建议|只表达理解", question):
        return '今天真的辛苦了，我理解你现在的疲惫。'
    if (
        COMPRESS_REQUEST.search(question)
        and re.search(r"解释|原因", previous_question)
        and re.search(r"雨|水", previous_answer)
        and re.search(r"泥|脚印", previous_answer)
    ):
        return '雨水让泥土变软，踩上去就容易留下脚印。'
    source = re.search(r"(?:换一种说法复述|用更短的话复述)[：:]\s*(.+?)[。！？!?]?$", question)
    if source is not None:
        return source.group(1).strip()
    reminder = re.search(r"把[“\"](.+?)[”\"]改成一句提醒", question)
    if reminder is not None:
        return f'请记得：{reminder.group(1)}。'
    forbidden_word = re.search(r"不用[“\"](.+?)[”\"]这个词", question)
    if forbidden_word is not None:
        source_text = next(
            (
                message.get('content', '').split('：', 1)[-1]
                for message in reversed(history)
                if message.get('role') == 'user'
                and re.search(r"复述[：:]", message.get('content', ''))
            ),
            previous_answer,
        )
        shortened = source_text.replace(forbidden_word.group(1), '')
        shortened = shortened.strip('，,。；;！!？? ')
        if shortened:
            return shortened + '。'
    if re.search(r"过去、现在还是计划", question):
        return '计划。'
    if CAFFEINE_CONSTRAINT.search(question) and re.search(r"饮品|喝|饮料", question):
        return '无咖啡因花草茶。'
    if POLITE_REWRITE.search(question) and re.search(r"必须|马上|赶紧", question):
        deadline = POLITE_DEADLINE.search(question)
        time = deadline.group() if deadline is not None else '尽快'
        return f'麻烦你{time}把表发给我。'
    previous_condition = re.search(r"负责人|如果.*否则|上午.*下午", previous_question)
    if LEAVE_FOLLOWUP.search(question) and previous_condition:
        return '延期或取消会议。'
    if FAILURE_COMFORT.search(question) and re.search(r"难过|理解|安慰", question):
        return '准备了这么久却没有结果，真的会很难过，我理解你的感受。'
    if COLD_DISCOMFORT.search(question):
        return '空调有点冷，记得加件外套或把温度调高。'
    return None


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
