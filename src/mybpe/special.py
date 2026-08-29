"""special token 通道。

special token（如 <|endoftext|>）不在 BPE 词表里，走独立的匹配通道。
安全策略照抄 tiktoken：默认拒绝编码文本中出现的 special token 字面量，
防止用户数据里混入 "<|endoftext|>" 字符串造成提示注入。
"""

from __future__ import annotations

import functools
import re


@functools.lru_cache(maxsize=32)
def _special_regex(tokens: frozenset[str]) -> "re.Pattern[str]":
    return re.compile("|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True)))


def check_disallowed(text: str, disallowed: frozenset[str]) -> None:
    """文本含任一 disallowed special token 字面量时抛 ValueError。"""
    if not disallowed:
        return
    if match := _special_regex(disallowed).search(text):
        raise ValueError(
            f"文本中出现了不允许的 special token 字面量 {match.group()!r}。"
            f"若确实要将其编码为 special token，请加入 allowed_special；"
            f"若要当普通文本编码，请将其从 disallowed_special 中移除。"
        )


def split_by_special(text: str, allowed: frozenset[str]) -> list[tuple[str, bool]]:
    """按 allowed special token 把文本切段。

    返回 [(片段, 是否为special), ...]，普通片段交给 BPE，special 片段直接查表。

    >>> split_by_special("a<|eot|>b", frozenset({"<|eot|>"}))
    [('a', False), ('<|eot|>', True), ('b', False)]
    """
    if not allowed:
        return [(text, False)] if text else []

    segments: list[tuple[str, bool]] = []
    pos = 0
    for match in _special_regex(allowed).finditer(text):
        if match.start() > pos:
            segments.append((text[pos : match.start()], False))
        segments.append((match.group(), True))
        pos = match.end()
    if pos < len(text):
        segments.append((text[pos:], False))
    return segments
