# mybpe

从零实现的字节级 BPE 分词器（训练 + 编码），词表格式与 [tiktoken](https://github.com/openai/tiktoken) 互操作。

设计背景与参考资料见 `docs/`：

- `docs/tiktoken-bpe-design-analysis.md` — tiktoken 内部实现分析（本项目的设计蓝本）
- `docs/tiktoken-llm-pipeline-analysis.md` — 全链路定位：tiktoken 已有什么、本项目补什么

## 项目结构

```
src/mybpe/
├── vocab.py        词表读写（.tiktoken 格式）+ 约定校验        [已完成]
├── pretokenize.py  预切分正则（GPT-2 / cl100k pattern）        [已完成]
├── special.py      special token 通道 + 安全策略               [已完成]
├── encoder.py      编码器：fast path + BPE 合并循环            [★ TODO #1]
└── trainer.py      训练器：naive 参考版[已完成] + fast 工业版   [★ TODO #2, #3]
tests/
├── test_trainer.py          fast vs naive 逐字节对拍
├── test_roundtrip.py        decode(encode(s)) == s 不变式
└── test_against_tiktoken.py 加载 cl100k 真词表与 tiktoken 对拍
```

## 三个待实现的核心（按此顺序做）

| # | 位置 | 内容 | 行数 | 判卷测试 |
|---|---|---|---|---|
| 1 | `encoder.py: _bpe_merge` | BPE 合并循环（全局最小 rank，重放训练历史） | ~15-20 | `test_against_tiktoken.py` |
| 2 | `trainer.py: select_best_pair` | tie-breaking 规则（设计决策：确定性是硬约束） | ~3-5 | `test_trainer.py::test_select_*` |
| 3 | `trainer.py: _apply_merge_to_word` | 合并的增量计数更新（fast 训练器的心脏） | ~25-35 | `test_trainer.py::test_fast_matches_naive` |

每处 TODO 的 docstring 里有算法说明、实现建议和已知陷阱。
**建议顺序：#2 → #1 → #3**（#2 最短且 #1 的部分测试依赖它；#3 最难，留到最后）。

## 快速开始

```bash
cd ~/mybpe
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                  # 实现 TODO 前会全部失败（NotImplementedError）
pytest tests/test_trainer.py -k select  # 只测 TODO #2
python examples/train_demo.py           # 三个 TODO 全完成后的端到端演示
```

## 项目约定（契约，勿破坏）

1. 词表是唯一数据结构：`dict[bytes, int]`，rank 0..255 为单字节，rank 连续，
   **rank 顺序 == 训练合并顺序 == 编码合并优先级**；
2. 训练和编码必须用同一个预切分 pattern（不一致不报错，只会默默劣化质量）；
3. `train_naive` 的语义即规范：改任何训练行为先改 naive，再让 fast 对齐；
4. 词表文件用 `.tiktoken` 格式，保证随时能切到 tiktoken 的 Rust 实现提速。

## 路线图

- [ ] 阶段 1：实现三个 TODO，全部测试通过
- [ ] 阶段 2：编码器性能——参考 tiktoken `_byte_pair_merge` 改为偏移数组 + 局部重算
- [ ] 阶段 3：训练器性能——`select_best_pair` 从全表扫描改为堆 + 懒失效
        （与 tiktoken `_byte_pair_merge_large` 同一个模式）
- [ ] 阶段 4：训练管线胶水——EOS 拼接、定长切块、numpy 输出
- [ ] 阶段 5（可选）：热路径下沉 Rust（PyO3），复刻 tiktoken 的分层
