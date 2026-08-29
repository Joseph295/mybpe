# tiktoken 设计分析：概要设计与详细设计

> 目的：为自行实现 BPE 分词器提供参考。基于 tiktoken 0.14.0 源码（main 分支，2026-08）。
> 代码引用格式为 `文件:行号`，均相对于仓库根目录。

---

## 一、概要设计（宏观架构）

### 1.1 项目定位

tiktoken 是一个**只做推理（编码/解码），不做训练**的 BPE 分词器。设计目标只有两个：

- **正确**：与 OpenAI 模型训练时的分词严格一致；
- **快**：比纯 Python 实现快 10~100 倍。

理解这个定位很重要——项目里的很多复杂度（unstable tokens、线程本地正则等）都是为这两个目标服务的。整个项目约 700 行 Rust + 1000 行 Python。

### 1.2 总体架构：三层结构

```
┌─────────────────────────────────────────────────┐
│  数据/配置层 (Python)                             │
│  tiktoken_ext/openai_public.py  ← 词表定义(插件)   │
│  load.py     ← 词表下载/缓存/解析                  │
│  registry.py ← 编码器注册表(惰性单例)               │
│  model.py    ← 模型名 → 编码器名 的映射             │
├─────────────────────────────────────────────────┤
│  API 门面层 (Python)                             │
│  core.py: Encoding 类                            │
│  参数校验、special token 安全策略、批量并发、pickle  │
├─────────────────────────────────────────────────┤
│  算法核心层 (Rust)                                │
│  src/py.rs  ← PyO3 绑定(释放 GIL、buffer 协议)     │
│  src/lib.rs ← CoreBPE: 正则切分 + BPE 合并算法     │
└─────────────────────────────────────────────────┘
```

**分层原则：热路径全部下沉到 Rust，策略和数据留在 Python。** 每次 encode 都要执行的正则匹配和字节对合并在 Rust 里；只执行一次的词表加载、编码器构造、以及"哪些 special token 允许出现"这类安全策略在 Python 里。

### 1.3 五个核心设计决策

自己实现 BPE 时，每一条都需要做决定。

#### ① 字节级 BPE（byte-level）

词表的键是 `bytes` 而不是字符串（`mergeable_ranks: dict[bytes, int]`）。基础词表就是 256 个单字节 token，任何输入（包括非法 UTF-8、二进制）都能被编码，永远不需要 `<UNK>`。

代价：解码结果不保证是合法 UTF-8（一个汉字 3 个字节可能被切在两个 token 里），所以 `decode()` 默认 `errors="replace"`。

#### ② rank 即一切：词表和合并规则合一

传统 BPE 实现（如 GPT-2 原版）需要两个文件：vocab（token→id）和 merges（合并规则列表）。tiktoken 只用一个 `dict[bytes, int]`——**token 的 id（rank）同时就是它的合并优先级**，rank 越小合并越优先。

成立前提：训练时 token 按合并顺序分配 id（`src/lib.rs:145-147` 的注释明确指出这一假设，以及打破它的方式：合并优先级与 token 序号解耦，或禁止特定合并）。

好处：编码时**不需要 merges 列表**，"这两个相邻片段能否合并"变成了"拼接后的字节串在词表里吗，rank 是多少"——一次哈希查表。

#### ③ 正则预切分（pre-tokenization）

编码前先用一个精心设计的正则把文本切成小片段（大致是"词"），BPE 合并只在片段内部进行，**不允许跨片段合并**。

- 语言学先验：不让 `"e w"` 这种跨词组合成为 token；
- 性能关键：每个片段很短，片段内 O(n²) 的合并无所谓。

正则 pattern 的演化（见 `tiktoken_ext/openai_public.py`）：

| 编码器 | pattern 特点 |
|---|---|
| r50k/p50k (GPT-2/3) | 缩写、词、数字、标点、空白，较简单 |
| cl100k (GPT-3.5/4) | 加 `'(?i:...)` 大小写不敏感缩写；`\p{N}{1,3}` 数字最多 3 位一组，避免长数字 token 爆炸 |
| o200k (GPT-4o) | 多个分支拼接，细化大小写与词形处理 |

**训练时 pattern 的选择比合并算法本身更影响分词效果。**

#### ④ special token 走独立通道，且默认拒绝

`<|endoftext|>` 这类 token 不在 mergeable_ranks 里，编码时先用另一个正则定位它们、直接映射为 id。Python 层默认对文本中出现的 special token 字面量**抛异常**（`tiktoken/core.py:120-124`），防止用户数据里混入 `<|endoftext|>` 字符串造成提示注入。这是安全设计，不是算法需要。

#### ⑤ 算法与数据分离 + 插件化注册

Rust 核心完全不知道 cl100k、o200k 是什么；具体编码器由 `tiktoken_ext` 命名空间包里的构造函数按名字注册，惰性构造、进程内单例缓存。第三方可以发布自己的 `tiktoken_ext.xxx` 包注册私有编码器，无需修改 tiktoken 本身。

---

## 二、详细设计

### 2.1 模块设计

#### 数据层

**`tiktoken/load.py` — 词表的获取与解析**，三个职责：

1. `read_file_cached`：下载词表文件，SHA-256 校验完整性，写入本地缓存目录。写缓存时先写临时文件再 `os.rename`，保证并发安全（`load.py:77-80`）。
2. `load_tiktoken_bpe`：解析 `.tiktoken` 格式——每行 `base64(token字节) 空格 rank`，极简文本格式。
3. `data_gym_to_mergeable_bpe_ranks`：兼容 GPT-2 老格式（vocab.bpe + encoder.json），把"可打印字符伪装字节"的老编码还原为真字节，并断言两个文件一致。这个函数是理解"传统 merges 格式 ↔ rank 格式"等价性的活教材。

**`tiktoken/registry.py` — 线程安全的惰性单例。** 双重检查锁（`registry.py:67-72`：先无锁查 `ENCODINGS` 字典，未命中再加锁重查）。词表几十 MB、构造要下载文件，必须缓存且只构造一次。

**`tiktoken/model.py` — 纯映射表。** `MODEL_TO_ENCODING` 精确匹配 + `MODEL_PREFIX_TO_ENCODING` 前缀匹配（应对 `gpt-4-0314` 这类带版本后缀的名字），把 `encoding_for_model("gpt-4o")` 翻译成 `get_encoding("o200k_base")`。

#### 门面层

**`tiktoken/core.py: Encoding` 类。** 构造时把 `(pat_str, mergeable_ranks, special_tokens)` 三元组喂给 Rust 的 `CoreBPE`，之后所有方法都是薄封装。它自己负责：

- special token 的 allow/disallow 校验；
- `encode_batch` 用 `ThreadPoolExecutor` 并发（能生效是因为 Rust 侧释放了 GIL）；
- UTF-16 代理对的兜底修复（`core.py:128-136`）：Python 字符串可能含孤立代理对，无法作为合法 UTF-8 传给 Rust，先 round-trip 清洗再重试；
- pickle 支持：已注册的编码器只序列化名字（`core.py:409-420`）。

#### 核心层

**`src/lib.rs: CoreBPE` 结构体**（`lib.rs:320-328`）：

| 字段 | 用途 |
|---|---|
| `encoder: HashMap<Vec<u8>, Rank>` | 词表：字节串 → rank，编码主查询表 |
| `decoder: HashMap<Rank, Vec<u8>>` | 反向表，构造时由 encoder 翻转得到 |
| `special_tokens_encoder / decoder` | special token 的正反表 |
| `regex_tls / special_regex_tls` | 各 128 份的正则克隆（见 2.4） |
| `sorted_token_bytes` | 按字节序排序的全部 token，供 unstable 补全做二分前缀查找 |

**`src/py.rs` — PyO3 绑定。** 所有耗时方法都包在 `py.detach(...)`（释放 GIL）中，这是 Python 层多线程 batch 编码能真正并行的前提。另有实现 buffer 协议的 `TiktokenBuffer`，让 `encode_to_numpy` 零拷贝地把 `Vec<u32>` 暴露给 numpy。

### 2.2 接口执行流程

#### 流程 A：`tiktoken.get_encoding("cl100k_base")`

1. 查 `ENCODINGS` 缓存，命中直接返回（`registry.py:67`）。
2. 未命中：扫描 `tiktoken_ext` 命名空间包，收集各模块的 `ENCODING_CONSTRUCTORS` 字典（`registry.py:33-58`）。
3. 调用 `cl100k_base()` 构造函数 → `load_tiktoken_bpe(url, hash)` 下载/读缓存/解析出 `dict[bytes, int]`。
4. `Encoding(**kwargs)` → Rust `CoreBPE::new_internal`（`lib.rs:618`）：
   - 编译主正则；
   - 把所有 special token 转义后用 `|` 拼成 special 正则；
   - 翻转 encoder 得到 decoder，并断言长度相等（防重复 rank）；
   - 排序所有 token 字节串得 `sorted_token_bytes`；
   - 两个正则各克隆 128 份。

#### 流程 B：`enc.encode(text)` —— 主编码路径

**Python 侧（`core.py:82-136`）：**

1. 解析 `allowed_special` / `disallowed_special`（默认 disallow 全部）；
2. 若有 disallowed，用正则扫描全文，发现 special token 字面量就抛 `ValueError`；
3. 调 Rust `encode`；若因代理对抛 `UnicodeEncodeError`，UTF-16 round-trip 清洗后重试。

**Rust 侧（`lib.rs:375-442`），双层循环：**

```
外层循环（按 special token 分段）:
    用 special_regex 找下一个"被允许的" special token
    ├─ 对 [start, special起点) 之间的普通文本:
    │   内层循环: 主正则 find_iter 逐个产出 piece
    │       ├─ piece 整体在 encoder 中 → 直接 push 该 rank   ← fast path
    │       └─ 否则 → byte_pair_encode(piece) → push 多个 rank
    └─ push special token 的 rank，start 移到其后；无 special 则结束
```

关键点：`lib.rs:367-369` 的 fast path——**绝大多数常见词本身就是一个完整 token，一次哈希查表就完成，根本不进 BPE 合并**。`lib.rs:246-254` 的性能注释解释了这等价于一个免费缓存：词表里的 token 恰好就是"热"的字节串，因此不需要 LRU cache，也就没有锁竞争。这是整个项目最漂亮的性能设计。

#### 流程 C：`byte_pair_encode(piece)` —— BPE 合并算法本体

入口 `lib.rs:198-211`，按 piece 长度分三档：

- **长度 1**：直接查表返回；
- **长度 < 100**：`_byte_pair_merge`，O(m·n) 朴素算法（m 次合并 × 每次 O(n) 扫描）；
- **长度 ≥ 100**：`_byte_pair_merge_large`，二叉堆 + 链表的 O(m·log n) 算法。

**小片段版 `_byte_pair_merge`（`lib.rs:140-196`）**

数据结构：`Vec<(start, rank)>`，`parts[i] = (该片段在 piece 中的起始偏移, 它与右邻居合并后的 rank)`。

1. 初始化：每个字节一个 part，预先查好每对相邻字节的 rank，同时记录全局最小 rank 位置（一次遍历完成）；
2. 循环，只要存在可合并对（min_rank ≠ MAX）：
   - 在最小 rank 处合并：`parts.remove(i+1)` 删掉右邻居；
   - 只有位置 `i-1` 和 `i` 的 rank 需要重算——用 `piece[parts[i].0 .. parts[i+3].0]` 直接切片查表（`lib.rs:159-172`）；合并的局部性意味着其他位置 rank 不变；
   - 线性重扫找新的最小 rank；
3. 结束后 `parts` 的相邻偏移对就是最终 token 边界，逐段切片查表得 rank 序列。

`lib.rs:174-177` 的注释解释了为什么故意用 O(mn)：piece 通常只有几个字节，连续 `Vec` 的缓存局部性完胜堆的渐近复杂度优势。**针对真实数据分布选算法**是这里的核心思想。细节：`parts.remove(i+1)` 之前先更新 `parts[i-1]` 和 `parts[i]`（`lib.rs:180-186`），避免 remove 搬移内存后缓存被冲掉再回头写——优化细到缓存行级别。

**大片段版 `_byte_pair_merge_large`（`lib.rs:47-138`）**

- `state` 数组同时充当双向链表（`prev` / `end` 指针）；
- `BinaryHeap` 按 (rank, 位置) 排序取最小合并；
- **惰性失效**处理堆中过期条目：不从堆里删除，而是在 `state[i].next_rank` 记录当前有效 rank，弹出时对不上就跳过（`lib.rs:101-103`）；
- 每次合并只把两个新候选对推入堆。

经典的"堆 + 懒删除"模式。正则预切分保证 99% 的 piece 走小版本，大版本只是防御性兜底（如一长串重复标点）。

#### 流程 D：`enc.decode(tokens)`

极简（`lib.rs:345-358`）：逐个 token 查 `decoder`（查不到再查 `special_tokens_decoder`），字节串直接拼接，Python 层再 `bytes.decode("utf-8", errors="replace")`。BPE 解码天然无歧义，无需任何算法。

#### 流程 E：`encode_with_unstable` —— 最复杂但可选的部分

服务于补全场景：如果用户输入以 `"hello fanta"` 结尾，最后一个词的 token 化是**不稳定的**——模型续写后 `"fanta"+"stic"` 可能被重新合并成不同的 token 序列。

`_encode_unstable_native`（`lib.rs:483-599`）：

1. 把尾部若干 token 回退成字节（unstable bytes）；
2. 利用 `sorted_token_bytes` 上的二分（`partition_point`）枚举所有以这些字节开头的 token 及各种前缀/后缀切分组合；
3. 返回"稳定前缀 tokens + 可能的补全序列集合"。

其中还有两处针对"正则切分点本身不稳定"的脏修复（`lib.rs:444-481`、`lib.rs:573-596`）。**自己实现时可以完全跳过这一块**——只有做补全 API 的服务端才需要，代码里大量 "quick and dirty fix" 注释也说明作者对它的定位。

### 2.3 训练算法（`tiktoken/_educational.py`）

tiktoken 主体不含训练，但 `_educational.py` 提供了教科书式实现，是官方推荐的学习入口。

**`bpe_train`（`_educational.py:119-185`）三步循环：**

1. 初始词表 = 256 个单字节，rank 0..255；
2. 语料用同一个正则切成词，每个词表示为字节串列表；
3. 循环直到词表达到目标大小：
   - 统计所有词内相邻对的频次；
   - 频次最高的对拼接成新 token，**rank = 当前词表大小**；
   - 在全部语料中执行这次合并。

这解释了"rank 即合并优先级"为什么成立：**新 token 的 id 就是它被创造的时间序号**。编码时按 rank 从小到大合并，精确重放训练时的合并历史。

**`bpe_encode`（`_educational.py:83-116`）** 是编码算法的 20 行朴素版，与 Rust 版语义完全等价，可作为自己实现的对拍基准。

### 2.4 值得记住的工程细节

| 细节 | 位置 | 说明 |
|---|---|---|
| 线程本地正则 | `lib.rs:262-275`, `331-340` | `fancy_regex` 的 `find_at` 争抢内部 scratch space，多线程性能崩溃。解法：预克隆 128 份正则，`transmute` 偷出私有线程 id 做 `hash % 128` 索引。零锁、不向短命线程泄漏内存 |
| 无 LRU cache | `lib.rs:246-254` | 整词 fast path 使词表本身成为天然缓存，砍掉了原有的 RWLock cache 及其锁竞争 |
| FxHashMap | `lib.rs:8` | 比标准 HashMap 快约 5-10%（大量短字节串哈希） |
| GIL 释放 | `py.rs` 各方法 | `py.detach` 包裹热路径，配合 Python `ThreadPoolExecutor` 实现真正并行的 batch 编码 |
| buffer 协议 | `py.rs:186-249` | `TiktokenBuffer` 让 numpy 零拷贝读取 token 数组 |
| rayon 被弃用 | `lib.rs:241-243` | 并不比"Python 线程 + 释放 GIL"更快，且线程数控制权应留给用户 |

---

## 三、自己实现 BPE 的建议路线

按依赖顺序：

1. **先写训练**：照 `bpe_train` 的三步循环。关键决定：预切分正则用什么（可先抄 GPT-2 pattern）、vocab_size 多大。
2. **再写编码**：照 `bpe_encode` 的朴素 O(n²) 版即可，先保证正确。数据结构就一个 `dict[bytes, int]`。
3. **对拍验证**：用 `SimpleBytePairEncoding.from_tiktoken("cl100k_base")` 加载真实词表，你的实现与 `tiktoken.encode_ordinary` 的输出必须逐 token 相等。`tests/test_encoding.py` 的用例（空串、非法 UTF-8、长重复串、代理对）值得直接搬用。
4. **然后才谈优化**，按收益排序：
   1. 整词查表 fast path（收益最大）；
   2. 更快的哈希（FxHash / xxHash）；
   3. 正则预编译与简化；
   4. 最后才是把热路径挪到 Rust/C。
5. **不变式测试**：
   - `decode(encode(s)) == s` 对任意合法 UTF-8 成立；
   - `encode(a) + encode(b)` 一般 ≠ `encode(a+b)`（跨切分点不合并），这不是 bug。

**注意的坑：**

- special token 必须与普通词表隔离，且默认拒绝编码（安全）；
- 词表文件要校验哈希（完整性）；
- rank 必须连续且与训练时的合并顺序一致（Rust 构造函数里 `encoder.len() == decoder.len()` 的断言就是在防重复 rank）；
- 词表格式建议直接采用 `.tiktoken`（每行 `base64(bytes) rank`），简单且可与 tiktoken 互操作。
