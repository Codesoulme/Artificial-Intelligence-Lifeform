"""High-precision routing for explicit object-location and role-state requests."""

import re


STATE_PATTERNS = (
    re.compile(
        r"(?:把|将).{1,20}(?:放在|放到|留在|摆到|拿到|带到|移到|搬进|放进|放入)"
    ),
    re.compile(r"(?:现在|目前).{1,20}(?:在哪里|在哪儿|在哪)"),
    re.compile(r"如果.{0,16}(?:没有|找不到).{0,8}(?:回|去).{0,6}找"),
    re.compile(r"(?:谁负责|负责什么|负责哪些|现在谁负责)"),
    re.compile(
        r"(?:取消|换成|改为|改由|接替).{0,24}"
        r"(?:负责|签到|拍照|发放|整理|检查|记录|引导)"
    ),
)


def should_activate_grounded_state(question):
    """Return true only for explicit state assertions or state queries."""
    if not isinstance(question, str) or not question.strip():
        return False
    return any(pattern.search(question) for pattern in STATE_PATTERNS)
