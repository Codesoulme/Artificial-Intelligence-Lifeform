"""Bounded topic-scope inference for persistent constraint state."""

import re


TOPIC_PATTERNS = {
    'meeting': r'会议|开会|议程|参会|负责人',
    'travel': r'旅行|出行|行程|航班|高铁|火车|酒店',
    'study': r'复习|学习|考试|作业|课程',
    'backup': r'备份|恢复数据|副本',
    'kitchen': r'厨房|燃气|插头|灶台',
    'workplace': r'岗位|入职|工作流程|同事',
}


def infer_topic_scope(text, current_scope=None):
    matches = []
    for scope, pattern in TOPIC_PATTERNS.items():
        match = re.search(pattern, text)
        if match:
            matches.append((match.start(), scope))
    if matches:
        return max(matches)[1]
    if re.search(r'换(?:个|一个)?话题|另(?:一个)?话题|回到刚才的话题', text):
        return 'conversation'
    return current_scope or 'conversation'
