"""训练器测试。

test_select_* 只依赖 TODO #2；test_fast_matches_naive 是 TODO #3 的判卷器：
train_fast 必须与 train_naive（参考语义）产出逐字节相同的词表。
"""

import pytest

from mybpe import train_fast, train_naive
from mybpe.trainer import select_best_pair
from mybpe.vocab import validate_vocab

CORPUS = (
    "the quick brown fox jumps over the lazy dog. "
    "the the the and and of of to to in in "
    "低频中文词 低频中文词 aaa abab aaab banana bandana "
) * 10


def test_select_is_deterministic() -> None:
    # 平局场景：两个 pair 频次相同，多次调用必须永远返回同一个
    counts = {(b"a", b"b"): 5, (b"c", b"d"): 5, (b"e", b"f"): 3}
    first = select_best_pair(counts)
    assert first in ((b"a", b"b"), (b"c", b"d"))  # 频次最高者之一
    for _ in range(10):
        assert select_best_pair(dict(counts)) == first  # 与字典构造顺序无关


def test_select_prefers_higher_count() -> None:
    counts = {(b"a", b"b"): 1, (b"c", b"d"): 9}
    assert select_best_pair(counts) == (b"c", b"d")


def test_naive_produces_valid_vocab() -> None:
    ranks = train_naive(CORPUS, vocab_size=300)
    assert len(ranks) == 300
    validate_vocab(ranks)
    # rank 0..255 是单字节；256 起是合并 token，按诞生顺序编号
    assert all(len(t) == 1 for t, r in ranks.items() if r < 256)
    assert all(len(t) >= 2 for t, r in ranks.items() if r >= 256)


def test_fast_matches_naive() -> None:
    """核心对拍：同语料、同 vocab_size，fast 与 naive 的词表必须完全一致。

    不一致时的排查思路：找到第一个不同 rank 的 token——那就是两个实现
    第一次选出不同 pair 的时刻，通常是增量计数算错（陷阱见 TODO #3 注释）
    或 tie-breaking 不确定。
    """
    for vocab_size in (280, 320, 400):
        naive = train_naive(CORPUS, vocab_size=vocab_size)
        fast = train_fast(CORPUS, vocab_size=vocab_size)
        assert naive == fast, f"vocab_size={vocab_size} 时 fast 与 naive 产出不一致"


def test_fast_handles_overlapping_pairs() -> None:
    # "aaa..." 专攻陷阱一：重叠出现只能左优先合并
    corpus = "aaaa aaaaaa aa " * 30
    assert train_naive(corpus, 260) == train_fast(corpus, 260)


def test_vocab_size_too_small() -> None:
    with pytest.raises(ValueError):
        train_naive("abc", vocab_size=100)
