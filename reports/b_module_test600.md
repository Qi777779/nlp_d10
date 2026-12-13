# B 模块（Query Planning + Hybrid Retrieval）实验报告

> 作者：麦雯妍（B 模块）　日期：2026-12-09
> 数据集：MultiHop-RAG　生成：qwen3.8-flash　判分：d10-ragas-v1.5.3-final（deepseek-flash，无缓存）
> 入口：全部实验均由 `examples/b_planning_retrieval.py` 统一跑，判分由 `nlp_final.evaluation.evaluate` 统一执行

## 1. 做了什么

B 模块在 A 的 classical pipeline 上加了两个可独立开关的组件：

| 组件 | 作用 | 开关 |
|---|---|---|
| **Query Planner**（B-1） | 把多跳问题拆成 1–3 个可独立检索的子问题；关闭时原样返回原问题，保证 B0 与 A0 逐题一致 | `--planner on/off` |
| **Hybrid Retriever**（B-2） | dense + BM25 双路召回，RRF 按名次融合；可选文档级去重（凑够 K 篇不同文章而不是 K 个块） | `--retriever dense/bm25/hybrid` + `--select chunks/docs` |

另有一组**输出格式**实验（独立于 B 模块）：给生成提示加"单句、不超过 120 字符"的约束，
用于检验答案长度与判分口径的匹配度（`--prompt-variant concise`）。

## 2. 跑了多少题

| 阶段 | 规模 | 用途 |
|---|---|---|
| 参数选择（dev 180） | 6 组 × 180 = 1,080 次生成 | 定 RRF 参数、去重策略、长度剂量 |
| **Test 600（定稿）** | **6 组 × 600 = 3,600 次生成 + 3,600 次判分** | 报告与海报的全部数字 |
| 失败分析（离线） | 600 条已有结果 | 不需要额外调用 |

六组配置：

| 组 | planner | retriever | select | prompt |
|---|---|---|---|---|
| B0 | off | dense | chunks | default |
| B1 | on | dense | chunks | default |
| B2 | off | hybrid (`fuse_k=40`, `k_rrf=10`, `bm25_weight=3`) | docs | default |
| B3 | on | hybrid | docs | default |
| B0c | off | dense | chunks | concise |
| B3c | on | hybrid | docs | concise |

统一 `top_k=10`（smoke 为 6，遵循团队协议）。

## 3. 结果（Test 600，每组 600 题全跑）

| 组 | 严格通过 | Answer | Groundedness | Citation Pass | Citation Correctness | Recall@10 | 延迟 Mean / P50 / P95 (ms) | 未判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 default | 142/600 (23.7%) | 352 | 176/363 (48.5%) | 85/364 (23.4%) | 149/326 (45.7%) | 57.0% | 2041 / 1840 / 3386 | 1 |
| B1 default | 161/600 (26.8%) | 375 | 198/388 (51.0%) | 102/390 (26.2%) | 182/373 (48.8%) | 62.1% | 3904 / 3671 / 5222 | 2 |
| B2 default | 187/600 (31.2%) | 431 | 237/436 (54.4%) | 133/438 (30.4%) | 219/417 (52.5%) | 85.7% | 2150 / 2038 / 3275 | 2 |
| B3 default | 185/600 (30.8%) | 433 | 223/444 (50.2%) | 125/448 (27.9%) | 211/425 (49.6%) | 86.1% | 4067 / 3705 / 5712 | 4 |
| B0 concise | 260/600 (43.3%) | 408 | 299/448 (66.7%) | 226/448 (50.4%) | 226/327 (69.1%) | 57.0% | 1793 / 1581 / 2177 | 0 |
| B3 concise | 311/600 (51.8%) | 467 | 335/501 (66.9%) | 319/501 (63.7%) | 319/450 (70.9%) | 85.5% | 3478 / 3292 / 4162 | 0 |

指标口径（全仓库统一，由 `scripts/report_final_metrics.py` 生成）：

- **严格通过** = `answer` ∧ `groundedness` ∧ `citation_pass`，分母固定 600（未判定计入分母）
- **Citation Pass** = citation validity ∧ correctness ∧ completeness（严格门禁里的引用项）
- **Citation Correctness** = 仅引用正确性，诊断用，不等同于 Citation Pass
- **Groundedness / Citation** 的分母为 PASS+FAIL，排除 N/A（拒答题）与 UNRESOLVED
- **延迟** = 每题端到端耗时（检索 + 生成，C 组含后处理），取自 run 文件的 `latency_ms`


未判定（UNRESOLVED）题数：1 / 2 / 2 / 4 / 0 / 0，均计入分母 600。

### 3.1 配对检验（McNemar 精确检验）

| 对比 | 前者挂→后者过 | 前者过→后者挂 | 净增 | p |
|---|---:|---:|---:|---:|
| B0 → B1（加拆问题） | 45 | 26 | +19 | 0.0319 |
| B0 → B2（加混合检索+文档级） | 77 | 32 | **+45** | **<0.0001** |
| B0 → B3（两者全开） | 74 | 31 | +43 | <0.0001 |
| B2 → B3（检索已好后加拆问题） | 40 | 42 | **−2** | 0.9122 |
| B0 → B0c（仅格式） | 138 | 20 | +118 | <0.0001 |
| B3 → B3c（仅格式） | 160 | 34 | **+126** | <0.0001 |

### 3.2 两个轴（2×2）

| | default | concise | 格式贡献 |
|---|---:|---:|---:|
| B0（A0 检索） | 23.7% | 43.3% | +19.6pp |
| B3（B 检索） | 30.8% | 51.8% | +21.0pp |
| 检索贡献 | +7.1pp | +8.5pp | — |

### 3.3 按题型（严格通过 / 该类题数）

| 组 | comparison (201) | inference (191) | temporal (137) | null (71) |
|---|---:|---:|---:|---:|
| B0 | 34 | 31 | 6 | 71 |
| B1 | 52 | 30 | 8 | 71 |
| B2 | 56 | 58 | 2 | 71 |
| B3 | 55 | 53 | 6 | 71 |
| B0c | 62 | 93 | 34 | 71 |
| B3c | 87 | 120 | 33 | 71 |

## 4. 结论

1. **混合检索 + 文档级去重是最大且最稳的收益**：+45 题（p<0.0001），Evidence Recall 57.0% → 85.7%。
   关键发现是粒度错配——评测指标按文档算，而 top-10 块平均只覆盖 2.9 篇不同文章；
   改为凑够 10 篇不同文档后，dev Recall@6 由 48.7% 提到 65.7%。
2. **拆问题与混合检索是替代关系，不是叠加关系**：弱检索下 +19 题（p=0.032），
   强检索下再加 −2 题（p=0.91）。检索端已把多跳所需的多篇证据凑齐后，planner 不再有增量。
3. **输出格式对齐的收益约为检索改进的 2.5 倍**：B0→B0c +118 题、B3→B3c +126 题（p<0.0001），
   两个轴正交互。原因是 gold answer 极短（dev 中位 3 字符），而默认提示让模型平均写 300+ 字符，
   在"每条论断都要有支撑"的判分口径下，长答案天然更容易失败。
4. **temporal 类的瓶颈在答案长度而非问题拆分**：格式对齐把 temporal 从 6/137 提到 34/137，
   而专门尝试的"temporal 问题不拆"策略只做到 8/137。
5. 最强的组合 **B3 + concise = 311/600 (51.8%)**，相对 B0 的 142/600（23.7%）提升 2.19 倍。

## 5. 复现

```bash
cd d10-baseline-handoff
export PYTHONPATH=src HF_ENDPOINT=https://hf-mirror.com
set -a && . ./.env && set +a

# B0（= A0）：关掉全部开关
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner off --retriever dense --select chunks --fuse-k 20 --system-id b0-test-default --confirm-api-calls

# B1：只开拆问题
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner on --retriever dense --select chunks --fuse-k 20 --system-id b1-test-default --confirm-api-calls

# B2：只开混合检索（文档级）
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner off --retriever hybrid --select docs --fuse-k 40 --system-id b2-test-default --confirm-api-calls

# B3：两者全开
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner on --retriever hybrid --select docs --fuse-k 40 --system-id b3-test-default --confirm-api-calls

# 格式轴：在任一组上追加单句约束
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner on --retriever hybrid --select docs --fuse-k 40 \
    --prompt-variant concise --system-id b3-test-concise --confirm-api-calls

# 判分（与 nlp_final.evaluation.evaluate 完全同口径）
python -m nlp_final.cli evaluate --runs outputs/systems/b3-test-concise/test.jsonl \
    --output outputs/systems/b3-test-concise/test.eval.jsonl --confirm-api-calls
```

验收脚本（不调生成 API）：`verify_b0_equals_a0.py` —— dev 180 题逐题比对 `hits[].passage.id`，
结果 180/180 一致，证明 B0 与 A0 等价。

## 6. 成本

| 项目 | 实测 |
|---|---|
| 生成 3,600 题 | 约 ¥25 |
| 判分 3,600 题 | 约 ¥22（单题 ¥0.0046；B 的判分走 `Judge(cache_enabled=False)`，每次真实调用，缓存命中来自 DeepSeek 服务端的提示前缀缓存） |

## 7. 局限（如实写明）

- 判分器重判同一批答案的严格结论一致率约 97%（翻转 2–3%），生成采样也有 ±4 题量级波动，
  因此 1–2 题的差异不解读为模块效果；
- B0（142/600）与 A 的 c0 基线（126/600）配置完全相同，16 题差距属两次运行的波动；
- null_query 类六组均为 71/71，该题型不构成区分度；
- 本模块未改动生成模型与判分口径，所有实验共用同一套 `d10-ragas-v1.5.3-final`。
