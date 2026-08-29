"""端到端演示：训练 → 落盘 → 加载 → 编码 → 可视化。

依赖三个 TODO 全部完成。运行：python examples/train_demo.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mybpe import Encoder, dump_vocab, load_vocab, train_fast


def visualise(pieces: list[bytes]) -> None:
    colors = [f"\033[48;5;{c}m" for c in (167, 179, 185, 77, 80, 68, 134)]
    for i, piece in enumerate(pieces):
        print(colors[i % len(colors)] + piece.decode("utf-8", errors="replace"), end="")
    print("\033[0m")


def main() -> None:
    # 用本项目的源码当训练语料
    src_dir = os.path.join(os.path.dirname(__file__), "..", "src", "mybpe")
    corpus = "".join(
        open(os.path.join(src_dir, f), encoding="utf-8").read()
        for f in sorted(os.listdir(src_dir))
        if f.endswith(".py")
    )

    print(f"语料 {len(corpus)} 字符，训练 600 词表...")
    ranks = train_fast(corpus, vocab_size=600)

    # 落盘再加载：验证 .tiktoken 格式往返
    path = os.path.join(tempfile.gettempdir(), "mybpe_demo.tiktoken")
    dump_vocab(ranks, path)
    enc = Encoder(load_vocab(path))
    print(f"词表已写入 {path}\n")

    for text in ("def encode(self, text):", "hello world", "字节级 BPE 分词演示"):
        tokens = enc.encode_ordinary(text)
        print(f"{text!r} -> {len(tokens)} tokens: {tokens}")
        visualise(enc.decode_tokens_bytes(tokens))
        assert enc.decode(tokens) == text
        print()

    print("最后诞生的 10 个 token（训到最后学出来的'长词'）：")
    for token, rank in sorted(ranks.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  rank {rank}: {token!r}")


if __name__ == "__main__":
    main()
