# A+B+C 全链路 Test 600 结果

> 日期：2026-12-09　上游：B3 + concise（B 模块最强配置）　后处理：C 的 c0–c3
> 生成：qwen3.8-flash　判分：d10-ragas-v1.5.3-final（deepseek-flash，C 侧启用共享判分缓存）
> 规模：600 题 × 4 变体 = 2,400 次判分；C 侧 3 个变体各 600 次生成

## 1. 这三张表分别是什么

仓库里目前有三份 Test 600 结果，链路不同，**不能混用**：

| 文件 | 链路 | 上游 |
|---|---|---|
| `reports/b_module_test600.md` | **A + B** | B 模块自己做检索与生成，A 的判分器打分 |
| `reports/c_postprocessing/test.md` | **A + C** | A 的原始基线 A0 作草稿，C 做后处理 |
| **`reports/abc_full_test600.md`（本文件）** | **A + B + C** | B3+concise 作草稿，C 做后处理，A 的判分器打分 |

## 2. 结果

| 变体 | 严格通过 | Answer | Groundedness | Citation Pass | Citation Correctness | Recall@10 | 延迟 Mean / P50 / P95 (ms) | 未判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c0（后处理全关 = B3c 原样） | 313/600 (52.2%) | 470 | 336/501 (67.1%) | 312/501 (62.3%) | 312/450 (69.3%) | 85.5% | 3478 / 3292 / 4162 | 0 |
| c1（critic） | 295/600 (49.2%) | 477 | 321/487 (65.9%) | 289/487 (59.3%) | 308/469 (65.7%) | 85.5% | 5372 / 5119 / 6593 | 0 |
| c2（citation repair） | 309/600 (51.5%) | 457 | 324/468 (69.2%) | 308/468 (65.8%) | 309/443 (69.8%) | 85.5% | 4929 / 4963 / 6041 | 0 |
| c3（critic + repair） | 293/600 (48.8%) | 468 | 316/473 (66.8%) | 287/473 (60.7%) | 305/463 (65.9%) | 85.5% | 6762 / 6733 / 8738 | 0 |

指标口径（全仓库统一，由 `scripts/report_final_metrics.py` 生成）：

- **严格通过** = `answer` ∧ `groundedness` ∧ `citation_pass`，分母固定 600（未判定计入分母）
- **Citation Pass** = citation validity ∧ correctness ∧ completeness（严格门禁里的引用项）
- **Citation Correctness** = 仅引用正确性，诊断用，不等同于 Citation Pass
- **Groundedness / Citation** 的分母为 PASS+FAIL，排除 N/A（拒答题）与 UNRESOLVED
- **延迟** = 每题端到端耗时（检索 + 生成，C 组含后处理），取自 run 文件的 `latency_ms`


配对检验（McNemar 精确检验，对照 c0）：

| 对比 | 前者挂→后者过 | 前者过→后者挂 | 净增 | p |
|---|---:|---:|---:|---:|
| c0 → c1（Critic） | 6 | 24 | **−18** | **0.0014** |
| c0 → c2（引用修复） | 3 | 7 | −4 | 0.3438 |
| c0 → c3（两者） | 6 | 26 | **−20** | **0.0005** |

## 3. 结论

**在强检索 + 短答的 B3c 之上，C 的后处理是负收益，且统计显著。**

- c1（Critic）让严格通过下降 18 题（p=0.0014）
- c3（两者全开）下降 20 题（p=0.0005）
- c2（引用修复）接近持平（−4，p=0.34），是三者中最无害的

**机制解释**：Critic 的作用是把答案改写得更完整、更少拒答——所以 Answer 通过数确实从 470 升到 477。
但我们的判分口径是"每一条论断都必须有引用支撑才能算通过"（Groundedness 要求 score == 1.0）。
改写后的答案更长、论断更多，只要多出一条没有支撑的句子，整题就从通过变成不通过。
所以 **Answer 上升、Groundedness 下降、严格通过下降** 三者并存——这正是表中看到的模式
（c1：Answer 477 ↑，G 65.9% ↓，严格 295 ↓）。

**与 A0 上的结论对照**：

| 上游 | c0 | c3 | C 的贡献 |
|---|---:|---:|---:|
| A 的原始基线 A0 | 126 | 131 | **+5** |
| B3 + concise | 313 | 293 | **−20** |

同一个模块在弱基线上有正收益、在强基线上是负收益。原因是弱基线的很多失败来自"答非所问"，
Critic 的改写能救回来；而 B3c 的失败主要来自"多写了一句没支撑的话"，Critic 的改写恰好加重这个问题。

## 4. 对最终提交的建议

1. 提交系统用 **c0**（后处理开关默认关闭）：B3 + concise，Test 600 = 313/600（52.2%）。
2. C 的代码保留在仓库、保留开关，但不作为默认路径；报告中把这张表如实放出来，
   说明"模块有效性依赖上游强度"这一现象。
3. 若要用 C，c2（仅引用修复）是唯一不造成显著损失的选择。

## 5. 复现

```bash
cd d10-baseline-handoff
export PYTHONPATH=src
set -a && . ./.env && set +a

# 1) 用 B 的最强系统生成上游草稿（已在 B 的 Test 600 矩阵中完成）
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner on --retriever hybrid --select docs --fuse-k 40 \
    --prompt-variant concise --system-id b3-test-concise --confirm-api-calls

# 2) C 的四个变体（c0 = 空操作，用于对照）
python -m c_postprocessing.runner generate --split test \
    --source outputs/systems/b3-test-concise/test.jsonl \
    --variants c0 c1 c2 c3 --concurrency 4 --confirm-api-calls

# 3) 判分
python -m c_postprocessing.runner evaluate --split test \
    --variants c0 c1 c2 c3 --concurrency 3 --confirm-api-calls
```

## 6. 成本

| 项目 | 实测 |
|---|---|
| C 侧生成（c1–c3 各 600 题） | 约 ¥13 |
| 四组判分（2,400 题） | 约 ¥11 |
| 合计 | **¥24.6**（预算台账记录） |

## 7. 局限

- c0 在本表是 313/600，而 B 模块独立判分表里同一配置是 311/600，差 2 题属重判波动；
- Groundedness / Citation 的分母排除了拒答、N/A 与未判定，读数须与 Answer 一起看；
- 所有数字为自动判分结果，未经人工复核；
- **判分缓存**：C 的 runner 以 `Judge(config, cache_enabled=True)` 判分，缓存库为
  `configs/evaluation.yaml` 指定的 `artifacts/judge.sqlite3`，C0–C3 共用；因此四组中重复的
  判分调用会命中缓存。B 模块自己的六组判分走 `eval_parallel.py`，使用 `cache_enabled=False`。
