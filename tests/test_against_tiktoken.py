"""对拍测试：加载 tiktoken 的真实词表，mybpe 的编码结果必须与 tiktoken 逐 token 相等。

这是编码器（TODO #1）正确性的最强验证——cl100k 词表 10 万 token，
任何合并顺序错误都会在真实文本上暴露。

依赖 tiktoken（pip install -e ".[dev]"）；首次运行会下载词表（约 2MB，带缓存）。
"""

import pytest

tiktoken = pytest.importorskip("tiktoken")

from mybpe import CL100K_PATTERN, Encoder  # noqa: E402

TEXTS = [
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "中文测试，以及 mixed language 混排。",
    "    indented code:\n        x = f(y)  # comment\n",
    "numbers 1234567890 and punctuation!!! ...",
    "supercalifragilisticexpialidocious antidisestablishmentarianism",
    "\n\n\n",
    "🙂 emoji and ünïcödé",
]


@pytest.fixture(scope="module")
def pair():
    ref = tiktoken.get_encoding("cl100k_base")
    mine = Encoder(ref._mergeable_ranks, pat_str=CL100K_PATTERN)
    return ref, mine


@pytest.mark.parametrize("text", TEXTS)
def test_encode_matches_tiktoken(pair, text: str) -> None:
    ref, mine = pair
    assert mine.encode_ordinary(text) == ref.encode_ordinary(text)


def test_encode_matches_on_long_text(pair) -> None:
    ref, mine = pair
    text = ("word " * 50 + "重复的中文片段。" * 20 + "qqqqqqqq zzzzzzzz ") * 5
    assert mine.encode_ordinary(text) == ref.encode_ordinary(text)
