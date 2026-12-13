# Reproducible Agentic RAG for MultiHop-RAG（A + B + C）

面向课程项目的可复现多跳问答系统：固定数据划分、FAISS 检索、带引用生成、独立 Judge 评测，
以及在基线上叠加 **B（规划 + 混合检索）** 与 **C（critic + 引用修复）** 两个可独立开关的模块。

- Generator：`qwen3.8-flash`（DashScope，thinking disabled，temperature 0，max tokens 1536）
- Judge：`deepseek-flash`（thinking disabled，temperature 0，max tokens 2048）
- 评测协议：`d10-ragas-v1.5.3-final`（Ragas 0.4.4）
- 生成提示：`baseline-cited-v3`（default）/ `baseline-cited-v3-concise`

## 1. 系统架构

```text
问题
 ├─ A 基线：dense 检索（BGE + FAISS）→ 单次生成 → Judge
 ├─ B 模块（可关）：Planner（拆 1–3 个子问题）× HybridRetriever（dense + BM25 + RRF，可文档级去重）
 └─ C 模块（可关）：Critic（自我批评后决定是否改写）× CitationRepairer（补引用）
        ↓
     Run(jsonl) → Judge（answer / groundedness / citation）→ 严格综合通过
```

| 模块 | 代码 | 开关 | 默认 |
|---|---|---|---|
| A 基线 | `src/nlp_final/` | — | 始终启用 |
| B 规划检索 | `src/b_planning_retrieval/`、适配器 `examples/b_planning_retrieval.py` | `--planner`、`--retriever`、`--select` | B0（全关）= A0 |
| C 后处理 | `src/c_postprocessing/`、入口 `python -m c_postprocessing.runner` | `--variants c0..c3` | c0（全关） |

B0 全关时必须与 A0 逐题一致：`python verify_b0_equals_a0.py` 在 Dev 180 上逐题比对
`hits[].passage.id`，结果 180/180 相同（不调用生成 API）。

## 2. 冻结基线

| 项目 | 设置 |
|---|---|
| 数据划分 | Smoke 20 / Dev 180 / Test 600；`data/splits.json` |
| 检索 | BAAI/bge-base-en-v1.5 + FAISS IndexFlatIP |
| 分块 | 256 BGE tokens，overlap 32 |
| Top-K | 10（Smoke 为 6），由固定 Dev 180 选择 |
| 冻结清单 | `configs/experiment_freeze.json`；C 侧另有 `configs/c_postprocessing_freeze.json` |

```bash
python scripts/verify_experiment_freeze.py   # 不调用 API
```

该命令核对正式配置、Smoke/Dev 配置、Test 600 清单与生成提示哈希。任何有意修改都在独立分支完成，
经全组确认后登记新的协议版本；协议性修复须在冻结文件里追加 `protocol_amendments` 说明原因。

## 3. 实验状态

| 阶段 | 用途 | 状态 |
|---|---|---|
| Smoke 20 | 链路与接口检查 | 完成 |
| Judge acceptance 100 | 人工标签与两轮独立 Judge 的可靠性验收 | 完成并通过（Answer 99.00%、G 91.84%、C 90.70%） |
| Dev 180 | 模块消融与参数选择（Top-K 4/6/10 → 10） | 完成 |
| **Test 600** | 冻结后一次最终评测：B 六组 + C 四变体 | **完成**（见第 11 节） |

Test 结果只用于最终报告，不得用于调参或修改 Judge。

## 4. 仓库结构

```text
.
├── configs/                  # 基线、评测、Smoke/Dev 配置、prompt 变体、冻结清单
├── data/                     # 可提交的划分清单；raw/ 原始数据不提交
├── docs/                     # 评测协议、实验流程、团队接口
├── examples/                 # 组员系统接入示例（B 模块适配器）
├── reports/                  # 可提交的精简结果（B、ABC 的 Test 600 报告）
├── reviews/                  # 可提交的选样与人工标签
├── scripts/                  # 冻结校验、指标汇总、实验辅助
├── src/nlp_final/            # A：基线包与稳定数据契约
├── src/b_planning_retrieval/ # B：Planner + HybridRetriever + 总装
├── src/c_postprocessing/     # C：critic + citation repair
├── tests/                    # 不依赖 API、原始数据和历史输出的离线测试
└── .github/workflows/        # GitHub Actions 离线质量检查
```

`outputs/`、`artifacts/`、`data/raw/`、`.env`、缓存和虚拟环境均被 `.gitignore` 排除。
GitHub 只共享代码、配置、冻结划分、人工标签和精简报告。

## 5. 安装

推荐 Python 3.12：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp .env.example .env
```

在本地 `.env` 中填写 `DASHSCOPE_API_KEY`、`DASHSCOPE_BASE_URL`、`DEEPSEEK_API_KEY`。
不要把密钥写入代码、配置、日志、Issue 或提交记录。

官方 MultiHop-RAG 文件分别放到 `data/raw/MultiHopRAG.json` 与 `data/raw/corpus.json`，
要求见 [data/README.md](data/README.md)。

## 6. 离线校验（CI 同款四项）

```bash
ruff check src tests scripts examples
ruff format --check src tests scripts examples
pytest -q
python scripts/verify_experiment_freeze.py
```

CI 执行完全相同的四项检查，不读取 API Key、不下载原始数据、不运行付费实验。

## 7. 建索引

```bash
python -m nlp_final.cli index --config configs/baseline.yaml
```

索引构建完成后不会被静默覆盖；生成命令还会核对语料、索引文件和关键配置哈希。

## 8. 生成提示版本

| 变体 | 版本标签 | 选择方式 | 说明 |
|---|---|---|---|
| `default` | `baseline-cited-v3` | 缺省 | 冻结基线，`SYSTEM_PROMPT` 字节级不变 |
| `concise` | `baseline-cited-v3-concise` | `--prompt-variant concise` 或 `configs/prompt/concise.yaml` | 追加"单句、≤120 字符"约束 |

- 两个变体由 `src/nlp_final/prompts.py` 提供，取用 `system_prompt(variant)` / `prompt_version(variant)`。
- 每次运行在 manifest 中写入**实际使用**的 `generation_prompt_version` 与 `generation_prompt_hash`；
  B 的适配器与 C 的 runner 都按变体记录，不再写死默认 prompt。
- C 的上游校验接受任一已登记变体（`c_postprocessing.runner.ACCEPTED_PROMPT_HASHES`），
  并校验版本与哈希自洽，因此 concise 草稿可正常进入 C，不会被误判为"基线上游"。
- `prompt_variant` 的默认值不写入配置字典，保证 `configs/baseline.yaml` 与历史冻结哈希不变。

## 9. 实验配置与复现命令

### 9.1 B 模块六组（Test 600）

```bash
export PYTHONPATH=src
set -a && . ./.env && set +a

# B0 = A0：全关
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner off --retriever dense  --select chunks --fuse-k 20 \
    --system-id b0-test-default --confirm-api-calls
# B1：只开拆问题
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner on  --retriever dense  --select chunks --fuse-k 20 \
    --system-id b1-test-default --confirm-api-calls
# B2：只开混合检索 + 文档级去重
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner off --retriever hybrid --select docs   --fuse-k 40 \
    --system-id b2-test-default --confirm-api-calls
# B3：两者全开
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner on  --retriever hybrid --select docs   --fuse-k 40 \
    --system-id b3-test-default --confirm-api-calls
# B0 + 格式轴（只改输出格式，检索不动）
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner off --retriever dense  --select chunks --fuse-k 20 \
    --prompt-variant concise --system-id b0-test-concise --confirm-api-calls
# B3 + 格式轴
python examples/b_planning_retrieval.py --split test --top-k 10 \
    --planner on  --retriever hybrid --select docs   --fuse-k 40 \
    --prompt-variant concise --system-id b3-test-concise --confirm-api-calls
```

六组的评测（与 A 的 evaluator 同口径，关闭判分缓存）：

```bash
for sid in b0-test-default b1-test-default b2-test-default \
           b3-test-default b0-test-concise b3-test-concise; do
  python -m nlp_final.cli evaluate \
      --split test --disable-cache \
      --runs outputs/systems/$sid/test.jsonl \
      --output outputs/systems/$sid/test.eval.jsonl \
      --confirm-api-calls
done
```

`--confirm-api-calls` 是**所有付费命令的强制项**（生成、评测、C 的 generate/evaluate）；
缺少它会直接报错退出，不会产生任何 API 调用。

要点：

- `--select docs` 时 `fuse_k` 必须显著大于 `top_k`（40 vs 10），否则去重后凑不够 10 篇不同文章
  （Dev 180 上 `fuse_k=20` 比 40 低 7.4pp）；
- 子问题、证据、组件耗时与系统错误全部写入 `Run.trace`，`Run.hits` 等于生成器实际看到的证据。

### 9.2 C 四变体（Test 600，上游为 B3 + concise）

```bash
python -m c_postprocessing.runner generate --split test \
    --source outputs/systems/b3-test-concise/test.jsonl \
    --variants c0 c1 c2 c3 --concurrency 4 --confirm-api-calls

python -m c_postprocessing.runner evaluate --split test \
    --variants c0 c1 c2 c3 --concurrency 3 --confirm-api-calls
```

### 9.3 判分与指标汇总

```bash
# 与 A 的 evaluate 同口径（--disable-cache），输出与上面循环一致
python -m nlp_final.cli evaluate --split test --disable-cache \
    --runs outputs/systems/b3-test-concise/test.jsonl \
    --output outputs/systems/b3-test-concise/test.eval.jsonl --confirm-api-calls

# 生成统一指标表（严格通过 / Answer / G / Citation / Recall / 延迟）
python scripts/report_final_metrics.py --json reports/final_metrics_test600.json
```

所有付费命令都要求显式 `--confirm-api-calls`；输出路径已存在时程序拒绝覆盖。

## 10. 评测口径

| 指标 | 定义 | 分母 |
|---|---|---|
| 严格通过 | `answer` ∧ `groundedness` ∧ `citation_pass` | 全部 600（未判定计入分母） |
| Answer | 与参考答案一致（结构化判分） | 600 |
| Groundedness | 每条论断都有引用支撑，要求 score == 1.0 | PASS + FAIL（排除 N/A、UNRESOLVED） |
| Citation Pass | validity ∧ correctness ∧ completeness | PASS + FAIL（排除 N/A、UNRESOLVED） |
| Citation Correctness | 仅引用正确性（诊断指标，**不等于** Citation Pass） | PASS + FAIL |
| Evidence Recall@10 | 命中 gold 证据文档的比例（纯规则，无判分器） | 600 |
| 延迟 | 每题端到端耗时（检索 + 生成；C 组含后处理） | 600 |

- **Citation 统一口径**：严格门禁用 `citation_pass`；若同时给出 `citation_correctness`，
  必须标明它是单项诊断指标，不能与 Citation Pass 混用。
- **判分缓存**：B 的六组走 `nlp_final.evaluation`（`cache_enabled=False`，每次真实调用）；
  C 的四变体走 `c_postprocessing.runner`（`cache_enabled=True`，共享 `artifacts/judge.sqlite3`）。
  两处状态在报告中分别注明。

## 11. 最终结果（Test 600，每组 600 题全跑）

### 11.1 B 模块

| 组 | 严格通过 | Answer | Groundedness | Citation Pass | Citation Correctness | Recall@10 | 延迟 Mean / P50 / P95 (ms) | 未判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 default | 142 (23.7%) | 352 | 176/363 (48.5%) | 85/364 (23.4%) | 149/326 (45.7%) | 57.0% | 2041 / 1840 / 3386 | 1 |
| B1 default | 161 (26.8%) | 375 | 198/388 (51.0%) | 102/390 (26.2%) | 182/373 (48.8%) | 62.1% | 3904 / 3671 / 5222 | 2 |
| B2 default | 187 (31.2%) | 431 | 237/436 (54.4%) | 133/438 (30.4%) | 219/417 (52.5%) | 85.7% | 2150 / 2038 / 3275 | 2 |
| B3 default | 185 (30.8%) | 433 | 223/444 (50.2%) | 125/448 (27.9%) | 211/425 (49.6%) | 86.1% | 4067 / 3705 / 5712 | 4 |
| B0 concise | 260 (43.3%) | 408 | 299/448 (66.7%) | 226/448 (50.4%) | 226/327 (69.1%) | 57.0% | 1793 / 1581 / 2177 | 0 |
| **B3 concise** | **311 (51.8%)** | 467 | 335/501 (66.9%) | 319/501 (63.7%) | 319/450 (70.9%) | 85.5% | 3478 / 3292 / 4162 | 0 |

McNemar 配对（vs B0）：B1 +19（p=0.032）、B2 +45（p<0.0001）、B3 +43（p<0.0001）、
B0c +118（p<0.0001）、B3c +126（p<0.0001）。

### 11.2 A + B + C 全链路（上游 B3 + concise）

| 变体 | 严格通过 | Answer | Groundedness | Citation Pass | Citation Correctness | Recall@10 | 延迟 Mean / P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| c0（全关） | **313 (52.2%)** | 470 | 336/501 (67.1%) | 312/501 (62.3%) | 312/450 (69.3%) | 85.5% | 3478 / 3292 / 4162 |
| c1（critic） | 295 (49.2%) | 477 | 321/487 (65.9%) | 289/487 (59.3%) | 308/469 (65.7%) | 85.5% | 5372 / 5119 / 6593 |
| c2（citation repair） | 309 (51.5%) | 457 | 324/468 (69.2%) | 308/468 (65.8%) | 309/443 (69.8%) | 85.5% | 4929 / 4963 / 6041 |
| c3（critic + repair） | 293 (48.8%) | 468 | 316/473 (66.8%) | 287/473 (60.7%) | 305/463 (65.9%) | 85.5% | 6762 / 6733 / 8738 |

McNemar 配对（vs c0）：c1 −18（p=0.0014）、c2 −4（p=0.34）、c3 −20（p=0.0005）。

## 12. 结果解读

1. **混合检索 + 文档级去重是最大且最稳的收益**（+45，p<0.0001）。根因是粒度错配：评测按文档算，
   而 top-10 块平均只覆盖 2.9 篇不同文章；改按文档去重后 Recall 57% → 86%。
2. **拆问题与混合检索是替代关系，不是叠加关系**：弱检索下 +19（p=0.032），强检索下再加 −2（p=0.91）。
3. **输出格式对齐的收益约为检索改进的 2.5 倍**（B0→B0c +118、B3→B3c +126），两轴正交互。
4. **C 的后处理在强上游上是负收益**：c0 313 → c3 293（p=0.0005）。Answer 通过数反而上升（470→477），
   但论断变多使 groundedness 下降，在"每条论断都要有支撑"的口径下整题更容易挂；
   同一模块在 A0 基线上是 +5（126→131），说明其有效性依赖上游强度。提交系统因此采用 **c0**：
   C 代码保留、默认关闭。
5. **延迟**：hybrid 单次检索不慢于 dense（B2 2150 ms vs B0 2041 ms），但 planner 每题多 1–3 次模型调用，
   把 B3 推到 4067 ms；C 的 critic 进一步升到 5372–6762 ms。这是"收益 vs 延迟"的量化依据。

## 13. 扩展基线

公共契约位于 `src/nlp_final/interfaces.py` 与 `src/nlp_final/models.py`：

- 替换单个模块时实现 `Retriever`、`Reranker`、`Planner`、`Critic` 或 `CitationRepairer`；
- 替换完整工作流时实现 `RAGSystem.run(question_id, question) -> Run`；
- 最终生成器实际看到的全部证据必须写入 `Run.hits`；
- Gold answer 与 Gold evidence 不得进入检索、规划、生成、批评或修复模块；
- 每道题都要保留一行输出，系统错误写入 `trace.system_error`，不能静默删除。

`nlp_final.team.team_config` 默认继承 Top-K 10 baseline，并允许模块配置显式覆盖；
`write_system_run` 核对 Smoke/Dev/Test 的完整 ID 与顺序，并生成 evaluator 可直接读取的
JSONL 与 manifest。最小示例见 [examples/teammate_system.py](examples/teammate_system.py)，
协作约定见 [docs/team.md](docs/team.md)。

## 14. 边界与限制

- 判分器重判同一批答案的严格结论一致率约 97%（翻转 2–3%），生成采样亦有 ±4 题量级波动，
  因此 1–2 题的差异不解读为模块效果；
- B0（142/600）与历史 A0 基线（126/600）配置相同，16 题差距来自两次运行的波动；
- Groundedness / Citation 的分母排除拒答与未判定，读数必须与 Answer 一起看；
- 所有数字为自动判分结果，未经人工逐题复核；
- Answer 只读问题、完整回答与参考答案；Groundedness 只读回答与生成器实际看到的证据；
  Citation 只读被引用句子的证据子集；evaluator 不读取模块内部状态；
- Test 600 保留原 Test 300 的 ID 与顺序，再以固定种子分层加入 300 题。

完整指标定义见 [docs/protocol.md](docs/protocol.md)，实验阶段与冻结规则见
[docs/experiment_workflow.md](docs/experiment_workflow.md)。

## 15. 协作

- 不直接改 `main`：在独立分支提交，通过离线四项校验与组内确认后合并；
- 冻结记录不得随意覆盖，协议性修复须在同一文件内登记 `protocol_amendments`；
- 结果文件只提交精简报告（`reports/`），逐题输出留在本地 `outputs/`；
- 不提交原始数据、索引、逐题输出、API 缓存或密钥。
