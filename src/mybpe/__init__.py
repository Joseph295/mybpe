"""mybpe: 从零实现的字节级 BPE 分词器。

词表格式与 tiktoken 互操作（.tiktoken: 每行 base64(token) rank）。
"""

from .encoder import Encoder
from .pretokenize import CL100K_PATTERN, DEFAULT_PATTERN, GPT2_PATTERN, pretokenize
from .trainer import train_fast, train_naive
from .vocab import dump_vocab, load_vocab, validate_vocab

__all__ = [
    "Encoder",
    "train_naive",
    "train_fast",
    "pretokenize",
    "load_vocab",
    "dump_vocab",
    "validate_vocab",
    "GPT2_PATTERN",
    "CL100K_PATTERN",
    "DEFAULT_PATTERN",
]
