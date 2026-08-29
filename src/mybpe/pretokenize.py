"""预切分（pre-tokenization）。

BPE 合并只发生在预切分产出的片段内部，不允许跨片段合并。
训练和编码必须使用同一个 pattern —— 这是全项目最重要的一致性红线：
pattern 不一致时 rank 顺序无法被编码端重放，不会报错，只会默默劣化分词质量。
"""

from __future__ import annotations

import functools

import regex

# GPT-2 原版 pattern：缩写 / 词 / 数字 / 标点 / 空白。简单，适合起步。
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# cl100k (GPT-3.5/4) pattern：缩写大小写不敏感；数字最多 3 位一组（\p{N}{1,3}），
# 避免长数字组合出无意义的长 token。
CL100K_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""

DEFAULT_PATTERN = GPT2_PATTERN


@functools.lru_cache(maxsize=8)
def _compile(pat_str: str) -> "regex.Pattern[str]":
    return regex.compile(pat_str)


def pretokenize(text: str, pat_str: str = DEFAULT_PATTERN) -> list[str]:
    """把文本切成 BPE 合并的边界片段（大致是"词"）。

    >>> pretokenize("hello world!")
    ['hello', ' world', '!']
    """
    return _compile(pat_str).findall(text)
