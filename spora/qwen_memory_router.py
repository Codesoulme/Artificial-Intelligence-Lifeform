"""Conservative routing for explicit persistent-memory requests."""

import re


EXPLICIT_MEMORY = re.compile(
    r"你记得|还记得|我跟你说过|我以前告诉过你|以前告诉你|"
    r"根据我(?:过去|以前|之前|先前)|结合我(?:过去|以前|之前|先前)|"
    r"沿用我们(?:过去|以前|之前)|我们上次|之前我们|"
    r"我曾经(?:说|提|告诉)|我过去(?:说|提|告诉|采用|分享|描述)"
)
PERSONAL_QUERY = re.compile(
    r"我对(?:什么|哪些|什么东西).*过敏|我对.+过敏吗|"
    r"我住在哪|我的住址|我住址|"
    r"我的生日(?:是|在)?(?:什么|哪|几月|多少)|"
    r"我喜欢(?:什么|喝什么|吃什么|做什么)|"
    r"我不吃(?:什么|哪些)|我不能吃(?:什么|哪些)"
)
DISABLE_MEMORY = re.compile(
    r"不要(?:查|读取|使用).{0,8}(?:记忆|记录|资料|经历)|"
    r"不用(?:查|读取|使用).{0,8}(?:记忆|记录|资料|经历)|"
    r"忽略我的个人背景|只凭当前问题"
)


def needs_persistent_memory(question):
    """Return true only for explicit requests to reuse prior personal experience."""
    if not isinstance(question, str) or not question.strip():
        return False
    if DISABLE_MEMORY.search(question):
        return False
    return (
        EXPLICIT_MEMORY.search(question) is not None
        or PERSONAL_QUERY.search(question) is not None
    )


def is_explicit_memory_query(question):
    if not isinstance(question, str) or not question.strip():
        return False
    if DISABLE_MEMORY.search(question):
        return False
    return EXPLICIT_MEMORY.search(question) is not None


def is_personal_memory_query(question):
    if not isinstance(question, str) or not question.strip():
        return False
    if DISABLE_MEMORY.search(question):
        return False
    return PERSONAL_QUERY.search(question) is not None
