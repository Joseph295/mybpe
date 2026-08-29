"""不变式测试：decode(encode(s)) == s 对任意合法 UTF-8 成立。

依赖 TODO #1（编码器合并循环）+ TODO #2（训练器 tie-breaking）。
"""

import pytest

from mybpe import DEFAULT_PATTERN, Encoder, train_naive

SAMPLES = [
    "hello world",
    "Hello, World!  Multiple   spaces\tand\ttabs.",
    "中文测试：字节级 BPE 的 token 边界可能落在汉字中间。",
    "mixed 中英 mixing 123 456789 !!!",
    "emoji: 🙂🚀 और देवनागरी",
    "trailing spaces   \n\n\nnewlines\r\n",
    "",
    "a",
    "    ",
]


@pytest.fixture(scope="module")
def enc() -> Encoder:
    # 用样本自身当训练语料：保证测试无外部依赖。
    corpus = "\n".join(SAMPLES) * 3 + " the quick brown fox jumps over the lazy dog " * 20
    ranks = train_naive(corpus, vocab_size=400)
    return Encoder(ranks, pat_str=DEFAULT_PATTERN)


@pytest.mark.parametrize("text", SAMPLES)
def test_roundtrip(enc: Encoder, text: str) -> None:
    tokens = enc.encode_ordinary(text)
    assert enc.decode(tokens) == text
    assert enc.decode_bytes(tokens) == text.encode("utf-8")


def test_roundtrip_unseen_text(enc: Encoder) -> None:
    # 训练时没见过的文本也必须能编码（字节级 BPE 无 <UNK>），最坏退化为逐字节
    text = "Zyzzyva żółć ﷽ \x00\x01"
    assert enc.decode(enc.encode_ordinary(text)) == text


def test_special_token_channel() -> None:
    ranks = train_naive("aaa bbb ccc " * 10, vocab_size=300)
    enc = Encoder(ranks, special_tokens={"<|eot|>": 300})

    # 默认拒绝 special token 字面量（安全策略）
    with pytest.raises(ValueError):
        enc.encode("aaa<|eot|>bbb")

    # 显式允许后走独立通道
    tokens = enc.encode("aaa<|eot|>bbb", allowed_special={"<|eot|>"})
    assert 300 in tokens
    assert enc.decode(tokens) == "aaa<|eot|>bbb"
