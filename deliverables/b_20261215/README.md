# B 模块 · 逐题运行数据交付包（2026-12-15）

`d10_outputs_for_A_20261215.zip`（51 MB，147 个文件）

逐题的 `jsonl` 与逐题判分都在包内；仓库的 `outputs/` 被 `.gitignore` 排除，
所以 GitHub 上只有 `reports/` 的汇总表，这份压缩包是逐题记录的交付方式。

## 包内对应关系

| 需求 | 包内路径 |
|---|---|
| B2 的 Dev180（default、planner 关、hybrid + 文档级去重） | `b_module_dev/b2.jsonl` + `b2.manifest.json` + `eval_b2.jsonl` |
| B3 的 Dev180 默认提示（`b3-full-dev`） | `outputs/systems/b3-full-dev/dev.jsonl` + `dev.manifest.json` |
| B3 默认版 Test600 | `outputs/systems/b3-test-default/test.jsonl` + `test.manifest.json` + `test.eval.jsonl` |
| C 的整合记录（c0–c3） | `outputs/c_postprocessing/c-evidence-review-v2/c{0..3}/{dev,test}.jsonl` + manifest + `*.evaluation.jsonl` |
| 判分缓存 | `judge.sqlite3`、`c_responses.sqlite3`（放包根目录） |

`b_module_dev/` 另含 b0/b1/b3 的 Dev180（同一批 default prompt 消融，附各自 manifest 与判分）。

## 两点必须说明

1. **默认提示版的 ABC Test 600 尚未运行。** 现有的 Test 600 ABC 只有 concise 版本，
   上游为 `b3-test-concise`（manifest 的 `upstream_run_hash = 6dfde8ab6599`）。
   若要做「默认版 ABC 600 题对照」，上游草稿已在 `outputs/systems/b3-test-default/test.jsonl`，
   缺的是在它上面跑 C 的 c0–c3。
2. `b_module_dev/b3.jsonl` 是同配置两次 dev 运行之一（52/180）；c0-dev 使用的上游是
   `outputs/systems/b3-full-dev/dev.jsonl`（48/180）。配置完全相同，4 题差为重复运行波动。

## 校验

`checksums.json` 记录压缩包的 SHA-256。
