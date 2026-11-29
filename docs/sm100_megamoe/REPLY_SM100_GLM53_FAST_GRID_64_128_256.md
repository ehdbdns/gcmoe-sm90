# SM100 · GLM-5.3 · EP8 三档 BS（64/128/256）· 九臂网格 · 失败回执

**状态：0 / 9 臂完成。三批均在上游模型文件校验阶段失败，未进入任何 GPU 计算。八卡全程未被占用，现已完全空闲。**

## 失败原因（外部存储故障，非作业缺陷）

三批 `results/run.log` 的内容逐字相同，都停在同一行：

```
[prepare] verified runtime /data0/home/admin/workspace/glm53-work/glm53-runtime-qgmxfwva/venv/bin/python
/data0/home/admin/workspace/glm53-work/fast-three-ef73f21/repo/scripts/sm100/run_glm53_three.sh: line 38: cd: /mnt/hf3fs/3fs/models/GLM-5.3-FP4Moe-FP8ue8m0: Remote I/O error
```

`run_glm53_three.sh` 第 38 行是对 `config.json` 与 `model.safetensors.index.json` 的 `sha256sum -c` 校验。三批（b64 02:03、b128 02:10、b256 02:17）都在这里终止。

现场诊断：

| 操作 | 结果 |
|---|---|
| `ls /mnt/hf3fs` | 正常返回 |
| `ls /mnt/hf3fs/3fs/models/` | **挂死**（>45 s 无返回） |
| `stat` 单个模型文件 | **挂死**（>20 s 无返回） |
| `cat` 单个模型文件 | **挂死** |
| b64 首次尝试 | 直接报 `Remote I/O error` |
| b128 / b256 尝试 | 变为无限阻塞（进程处于 `D` 状态、`wchan=request_wait_answer`，即卡在 FUSE 请求） |

内核日志显示 3FS 挂载 `hf3fs.three_node_dev_20260922 on /mnt/hf3fs/3fs type fuse.hf3fs` 仍挂着，但后端已不响应。模型目录里的全部权重文件都是指向 `/mnt/hf3fs/3fs/models/GLM-5.3-FP4Moe-FP8ue8m0/` 的符号链接（例如 `formal.b128kv-qA0BJQCg/results/model/model-w00-00001.safetensors -> /mnt/hf3fs/...`），所以没有任何本地副本可以绕过。

这是共享存储侧故障，**与本作业的代码、bundle、执行器无关**：三批都通过了 runtime 校验（`vllm==0.31.0 / torch==2.13.0 / CUDA 13.0 / safetensors==0.8.0`），失败点在其后的模型权重校验。

## 三批交付

| BS | 作业目录 | 结果提交 | 完成臂 | 退出码 |
|---:|---|---|---|---:|
| 64 | `formal.b64-X3s0FWin` | `1fc74f14c0` | 0 / 3 | 1 |
| 128 | `formal.b128-Oo5Ayf1s` | `d836b775b0` | 0 / 3 | 1 |
| 256 | `formal.b256-lZe8eu8D` | `b938d66db9` | 0 / 3 | 1 |

- 三批 `scheduled-arms.json` 均为 `["vanilla","rr","eco8"]`，`streams-per-rank` 分别为 64 / 128 / 256。
- 三批 GitHub 提交标题均为 `[SM100] GLM-5.3 global BS<全局长> 0/3 arms (exit 1)`，`receipt.json` 的 `exit_code = 1`、`complete_arms = []`、`files = []`，未产生任何测量数据。
- `grid-main.csv` **未生成**：`collect_grid` 要求三批全部 `exit_code == 0` 才汇总，本次条件不满足。

## 处置

1. **八卡从未被占用**：三批都停在加载前的文件校验，`nvidia-smi --query-compute-apps` 始终为空，显存全程 5–12 MiB、利用率 0 %。任务书要求"每臂执行前连续两次检查八张卡"，这里连第一次进入 GPU 的机会都没有。
2. **未做任何规避**：没有降低 BS、没有关闭 trace、没有改动冗余配置去"补空格"，符合任务书"不要降低 BS、关闭 trace 或调整冗余来补空格"。
3. **未做代码修改**：失败点在外部挂载，不存在编译错误，因此没有任何 diff。
4. 三批的原始 `run.log`、`revision`、`scheduled-arms.json` 全部保留；b64 由网格脚本自动发布，b128/b256 因脚本被外部 I/O 阻塞未能自行发布，由我按任务书"CPU 汇总/发布"路径用 `glm53_receipt.py` + `glm53_publish.py` 在纯 CPU 环境（`CUDA_VISIBLE_DEVICES=''`）补齐。
5. 停在 FUSE 内核调用里的残留 shell 处于 `D` 状态，无法用 `SIGKILL` 清除，但它们不持卡、不占显存；3FS 恢复后会自动结束。

## 建议

待 `/mnt/hf3fs/3fs` 恢复响应后，直接重跑同一入口即可：

```
bash /data0/home/admin/workspace/glm53-work/fast-three-ef73f21/repo/scripts/sm100/glm53_grid.sh \
  /data0/home/admin/workspace/glm53-work/fast-three-ef73f21 --fast-grid
```

网格脚本会读 `job-64` / `job-128` / `job-256` 索引：已发布且 `exit_code != 0` 的批次不会被当作完成而跳过（只有 `published-sha` 存在时才 skip）。因此需要先清掉这三批的 `published-sha` 并用新的作业目录重跑——现有三份失败回执建议保留作为故障证据。

需要确认的另一个前提：`formal.b128kv-qA0BJQCg/results/model` 里 286 个权重全部是指向 3FS 的符号链接，无本地实体副本；如果 3FS 长时间不可用，这三档 BS 都无法推进。
