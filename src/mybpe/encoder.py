"""编码器：text ↔ token ids。

结构照搬 tiktoken 的 CoreBPE（见 docs/tiktoken-bpe-design-analysis.md 流程 B/C/D）：
  encode → 按 special token 分段 → 预切分 → 整词查表 fast path → BPE 合并循环
  decode → 逐 token 查反向表拼字节，天然无歧义

★ TODO #1（你来实现）：_bpe_merge —— BPE 合并循环，编码算法的心脏。
"""

from __future__ import annotations

from .pretokenize import DEFAULT_PATTERN, pretokenize
from .special import check_disallowed, split_by_special
from .vocab import validate_vocab


class Encoder:
    def __init__(
        self,
        ranks: dict[bytes, int],
        *,
        pat_str: str = DEFAULT_PATTERN,
        special_tokens: dict[str, int] | None = None,
    ) -> None:
        validate_vocab(ranks)
        self.ranks = ranks
        self.pat_str = pat_str
        self.special_tokens = special_tokens or {}

        self._decoder: dict[int, bytes] = {rank: token for token, rank in ranks.items()}
        assert len(self._decoder) == len(ranks), "词表中存在重复 rank"
        self._special_decoder: dict[int, bytes] = {
            rank: token.encode("utf-8") for token, rank in self.special_tokens.items()
        }

    # ---------------- 编码 ----------------

    def encode_ordinary(self, text: str) -> list[int]:
        """编码普通文本，忽略 special token（对应 tiktoken 的同名方法）。"""
        tokens: list[int] = []
        for piece in pretokenize(text, self.pat_str):
            piece_bytes = piece.encode("utf-8")
            # 整词 fast path：绝大多数常见词本身就是完整 token，
            # 一次哈希查表完成，不进合并循环（tiktoken 最重要的性能设计）。
            rank = self.ranks.get(piece_bytes)
            if rank is not None:
                tokens.append(rank)
            else:
                tokens.extend(self._bpe_merge(piece_bytes))
        return tokens

    def encode(
        self,
        text: str,
        *,
        allowed_special: set[str] | str = frozenset(),
    ) -> list[int]:
        """编码文本，special token 走独立通道。

        默认（allowed_special 为空）：文本中出现任何 special token 字面量都抛
        ValueError（安全策略，与 tiktoken 一致）。传 "all" 允许全部。
        """
        if allowed_special == "all":
            allowed = frozenset(self.special_tokens)
        else:
            assert not isinstance(allowed_special, str)
            allowed = frozenset(allowed_special)
        check_disallowed(text, frozenset(self.special_tokens) - allowed)

        tokens: list[int] = []
        for segment, is_special in split_by_special(text, allowed):
            if is_special:
                tokens.append(self.special_tokens[segment])
            else:
                tokens.extend(self.encode_ordinary(segment))
        return tokens

    def _bpe_merge(self, piece: bytes) -> list[int]:
        """对一个预切分片段执行 BPE 合并，返回 token id 序列。

        ★ TODO #1（你来实现，约 15-20 行）——这是编码算法的核心决策点。

        算法（重放训练时的合并历史）：
          1. 把 piece 拆成单字节列表：parts = [b'h', b'e', b'l', b'l', b'o']
          2. 循环：
             a. 遍历所有相邻对 (parts[i], parts[i+1])，在 self.ranks 里查
                拼接后字节串的 rank，找出 rank 最小的那一对；
             b. 若没有任何相邻对在词表中 → 合并结束，跳出；
             c. 否则把这一对合并成一个元素（字节拼接），回到 a。
          3. 把 parts 里每段字节查表成 rank 返回。

        为什么必须选"全局 rank 最小"而不是"从左到右贪心"：rank 顺序就是训练时
        合并规则的诞生顺序，只有严格按 rank 从小到大合并，才能精确重放训练历史，
        产出和训练语料一致的切分。贪心会算出不同（更差）的结果。

        正确性保障：单字节 token 一定在词表里（validate_vocab 保证），
        所以最坏情况退化为逐字节输出，永远不需要 <UNK>。

        参考实现：tiktoken/_educational.py 的 bpe_encode（朴素 O(n²) 版）；
        性能进阶（跑通后再说）：tiktoken src/lib.rs 的 _byte_pair_merge
        （偏移数组 + 只重算受影响位置）和 _byte_pair_merge_large（堆 + 懒失效）。

        >>> enc._bpe_merge(b"helloqqqq")   # 假设词表里没有整词 "helloqqqq"
        [xxx, yyy, ...]                    # 若干个 token id
        """
        raise NotImplementedError("TODO #1: 在这里实现 BPE 合并循环")

    # ---------------- 解码 ----------------

    def decode_bytes(self, tokens: list[int]) -> bytes:
        """解码为字节。BPE 解码无歧义：逐 token 查表拼接即可。"""
        return b"".join(
            self._decoder[t] if t in self._decoder else self._special_decoder[t] for t in tokens
        )

    def decode(self, tokens: list[int], errors: str = "replace") -> str:
        """解码为字符串。

        注意：字节级 BPE 的 token 边界可能落在 UTF-8 字符中间（一个汉字 3 字节
        可能分属两个 token），所以单独解码部分 token 可能不是合法 UTF-8，
        默认用替换符处理。
        """
        return self.decode_bytes(tokens).decode("utf-8", errors=errors)

    def decode_tokens_bytes(self, tokens: list[int]) -> list[bytes]:
        """逐 token 解码为字节列表，用于可视化切分结果。"""
        return [
            self._decoder[t] if t in self._decoder else self._special_decoder[t] for t in tokens
        ]

    # ---------------- 杂项 ----------------

    @property
    def n_vocab(self) -> int:
        """词表总大小（含 special token），即模型 embedding 矩阵的行数。"""
        all_values = list(self.ranks.values()) + list(self.special_tokens.values())
        return max(all_values) + 1
