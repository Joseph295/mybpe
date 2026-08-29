"""词表文件读写。

采用 tiktoken 的 .tiktoken 格式：每行 ``base64(token字节) 空格 rank``。
遵守这个格式意味着：mybpe 训练出的词表可以直接被 tiktoken 加载（反之亦然），
推理端随时可以切换到 tiktoken 的 Rust 实现来提速。

核心约定（整个项目的契约，encoder 和 trainer 都依赖它）：
  1. rank 0..255 必须是 256 个单字节 token；
  2. rank 连续无空洞；
  3. rank 顺序 == 训练时合并规则的创建顺序（rank 越小合并优先级越高）。
"""

from __future__ import annotations

import base64


def load_vocab(path: str) -> dict[bytes, int]:
    """从 .tiktoken 格式文件加载词表。"""
    ranks: dict[bytes, int] = {}
    with open(path, "rb") as f:
        for line in f.read().splitlines():
            if not line:
                continue
            token_b64, rank_str = line.split()
            ranks[base64.b64decode(token_b64)] = int(rank_str)
    return ranks


def dump_vocab(ranks: dict[bytes, int], path: str) -> None:
    """把词表写成 .tiktoken 格式文件（按 rank 升序）。"""
    with open(path, "wb") as f:
        for token, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
            f.write(base64.b64encode(token) + b" " + str(rank).encode() + b"\n")


def validate_vocab(ranks: dict[bytes, int]) -> None:
    """校验词表满足核心约定，违反时抛 ValueError。

    注意：rank 与训练合并顺序的一致性（约定 3）无法从词表文件本身校验，
    只能靠 trainer 的实现保证 + 对拍测试兜底。这里只能查约定 1 和 2。
    """
    if len(ranks) < 256:
        raise ValueError(f"词表至少要有 256 个单字节 token，实际 {len(ranks)}")

    values = sorted(ranks.values())
    if values != list(range(len(ranks))):
        raise ValueError("rank 必须从 0 开始连续无重复")

    for b in range(256):
        if ranks.get(bytes([b])) is None:
            raise ValueError(f"缺少单字节 token: {bytes([b])!r}")

    for token, rank in ranks.items():
        if len(token) >= 2:
            # 每个合并 token 必须能拆成两个 rank 更小的已有 token，
            # 否则编码时永远无法通过合并得到它（死 token）。
            splittable = any(
                token[:i] in ranks
                and token[i:] in ranks
                and ranks[token[:i]] < rank
                and ranks[token[i:]] < rank
                for i in range(1, len(token))
            )
            if not splittable:
                raise ValueError(f"token {token!r} (rank {rank}) 无法由更小 rank 的 token 合并得到")
