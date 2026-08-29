"""BPE 词表训练器。

两个实现，语义必须完全一致（tests/test_trainer.py 会对拍）：

  train_naive —— 朴素参考版（已写好）。每轮全量重扫统计 pair 频次，
                 O(vocab_size × 语料)，只能跑小语料，作用是给 train_fast 当"标准答案"。

  train_fast  —— 工业版骨架。词频表 + 增量 pair 计数 + 倒排索引，
                 一次合并只更新受影响的计数。这是 tiktoken 没有开源的部分，
                 也是本项目最有学习价值的部分。

★ TODO #2：select_best_pair —— tie-breaking 规则（两个版本共用，保证可对拍）。
★ TODO #3：_apply_merge_to_word —— 增量更新，train_fast 的心脏。
"""

from __future__ import annotations

import collections

from .pretokenize import DEFAULT_PATTERN, pretokenize

Pair = "tuple[bytes, bytes]"


def select_best_pair(pair_counts: dict[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    """从 pair 频次表中选出下一个要合并的 pair。

    ★ TODO #2（你来实现，约 3-5 行）——这是一个真正的设计决策。

    "频次最高的 pair 胜出"是主规则，但频次相同时选哪个（tie-breaking）由你定，
    唯一的硬性要求是**确定性**：同样的输入必须永远给出同样的结果。原因：
      1. train_naive 和 train_fast 用同一条规则才能产出逐字节相同的词表（可对拍）；
      2. 词表可复现（重训一次得到同样的词表）是工程上的基本要求；
      3. Python 的 max(d, key=d.get) 在平局时取"先插入的键"——迭代顺序是实现
         细节，naive 和 fast 的插入顺序不同，用它对拍必挂。这就是要你显式定规则的原因。

    常见方案（选一个即可）：
      a. 频次相同 → 选字节序较小的 pair（简单、确定，推荐起步用这个）：
         max(pair_counts, key=lambda p: (pair_counts[p], <p的某种取反序>)) 或
         min/max 组合、或 sorted 后取首个；
      b. 频次相同 → 选"组成部分 rank 之和更小"的（偏向先合并更早诞生的 token）；
      c. GPT-2 风格：训练器记录 pair 首次出现的顺序做平局裁决。

    实现后请在此 docstring 末尾一行写下你选了哪个方案、为什么。
    """
    raise NotImplementedError("TODO #2: 定义确定性的 tie-breaking 规则")


# =============================================================================
# 朴素参考版（已完成）—— train_fast 的"标准答案"
# =============================================================================


def train_naive(data: str, vocab_size: int, pat_str: str = DEFAULT_PATTERN) -> dict[bytes, int]:
    """朴素 BPE 训练。语义即规范：train_fast 必须与它产出完全相同的词表。"""
    if vocab_size < 256:
        raise ValueError("vocab_size 至少 256，才能容纳全部单字节 token")

    ranks: dict[bytes, int] = {bytes([i]): i for i in range(256)}

    # 词频表：预切分去重后按词计数。语料再大，去重词表通常小几个数量级。
    word_freqs = collections.Counter(pretokenize(data, pat_str))
    words: list[list[bytes]] = [
        [bytes([b]) for b in word.encode("utf-8")] for word in word_freqs
    ]
    freqs: list[int] = list(word_freqs.values())

    while len(ranks) < vocab_size:
        # 全量重扫：统计所有词内相邻对的加权频次
        pair_counts: collections.Counter = collections.Counter()
        for word, freq in zip(words, freqs):
            for pair in zip(word, word[1:]):
                pair_counts[pair] += freq
        if not pair_counts:
            break  # 所有词都合并成单 token 了，没有可合并的 pair

        best = select_best_pair(pair_counts)
        new_bytes = best[0] + best[1]
        ranks[new_bytes] = len(ranks)  # 关键：rank = 诞生顺序 = 合并优先级

        # 在所有词中执行这次合并
        for wi, word in enumerate(words):
            words[wi] = _merge_word(word, best, new_bytes)

    return ranks


def _merge_word(
    word: list[bytes], pair: tuple[bytes, bytes], new_bytes: bytes
) -> list[bytes]:
    """把 word 中所有 pair 出现处替换为 new_bytes（从左到右，不重叠）。"""
    out: list[bytes] = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            out.append(new_bytes)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


# =============================================================================
# 工业版骨架 —— 增量 pair 计数
# =============================================================================


def train_fast(data: str, vocab_size: int, pat_str: str = DEFAULT_PATTERN) -> dict[bytes, int]:
    """增量式 BPE 训练。目标：与 train_naive 产出逐字节相同的词表，但快几个数量级。

    加速原理：一次合并只影响 pair 出现位置的左右邻居。全量重扫是 O(语料)，
    增量更新只有 O(该 pair 的出现次数)。
    """
    if vocab_size < 256:
        raise ValueError("vocab_size 至少 256，才能容纳全部单字节 token")

    ranks: dict[bytes, int] = {bytes([i]): i for i in range(256)}

    word_freqs = collections.Counter(pretokenize(data, pat_str))
    words: list[list[bytes]] = [
        [bytes([b]) for b in word.encode("utf-8")] for word in word_freqs
    ]
    freqs: list[int] = list(word_freqs.values())

    # 两个核心数据结构（初始化已写好，维护它们是 TODO #3 的任务）：
    #   pair_counts:   pair -> 加权频次（按词频加权）
    #   pair_to_words: pair -> 含该 pair 的词下标集合（倒排索引，避免全表扫描）
    pair_counts: collections.Counter = collections.Counter()
    pair_to_words: collections.defaultdict = collections.defaultdict(set)
    for wi, word in enumerate(words):
        for pair in zip(word, word[1:]):
            pair_counts[pair] += freqs[wi]
            pair_to_words[pair].add(wi)

    while len(ranks) < vocab_size and pair_counts:
        best = select_best_pair(pair_counts)
        new_bytes = best[0] + best[1]
        ranks[new_bytes] = len(ranks)

        # 只访问确实含有 best 的词（list() 拷贝：更新过程中索引集合会被修改）
        for wi in list(pair_to_words[best]):
            _apply_merge_to_word(words, freqs, wi, best, new_bytes, pair_counts, pair_to_words)

        # 合并后 best 不应再存在于任何词中
        pair_counts.pop(best, None)
        pair_to_words.pop(best, None)

    return ranks


def _apply_merge_to_word(
    words: list[list[bytes]],
    freqs: list[int],
    wi: int,
    pair: tuple[bytes, bytes],
    new_bytes: bytes,
    pair_counts: collections.Counter,
    pair_to_words: collections.defaultdict,
) -> None:
    """在 words[wi] 中执行 pair 的合并，并**增量**更新 pair_counts / pair_to_words。

    ★ TODO #3（你来实现，约 25-35 行）——train_fast 的心脏，也是最考验细心的部分。

    设词为 [..., L, a, b, R, ...]，freq = freqs[wi]，合并 (a,b) → ab 时的计数增量：
        被销毁的 pair：(L,a) 各 -freq、(a,b) 本身、(b,R) 各 -freq
        新诞生的 pair：(L,ab) 各 +freq、(ab,R) 各 +freq
        （L 或 R 不存在（词边界）时对应项跳过）

    实现建议：
      1. 用 _merge_word 的双指针方式重建 words[wi]，在合并发生的每个位置
         顺手记录上述增量；也可以偷懒——先按旧词把它贡献的所有 pair 计数
         全部减掉，合并后再把新词的所有 pair 计数全部加回来（正确且好写，
         只是每词多一次遍历；先用这个方案跑通，再优化成精确增量也行）；
      2. pair_to_words 同步维护：计数减到 0 的 pair 从两个表中删除；
         新词产生的 pair 记得 add(wi)；
      3. 陷阱一（重叠出现）："aaa" 中合并 (a,a) 只能合并一次（左优先，
         与 _merge_word 一致），第三个 a 保持原样；
      4. 陷阱二（同词多次出现）："abab" 合并 (a,b) 时两处都要合并，
         中间新生 pair 是 (ab,ab)；
      5. 陷阱三（计数为 0 但键还在）：Counter 减到 0 不会自动删键，
         select_best_pair 若遍历到 0 频次的键可能选错——减完记得清理。

    验证：tests/test_trainer.py 会拿 train_naive 的结果逐字节对拍。
    """
    raise NotImplementedError("TODO #3: 实现合并的增量计数更新")
