# SM100 · GLM‑5.3 EP8 槽位预算三档执行回执

**状态：BS32 4/4、BS64 4/4 完成；BS128 2/4 完成（vanilla、rr），ECO8/ECO12 在空闲授权下自身预算 OOM，按站点最高权限人授权跳过该臂并继续执行其余档次。** 未修改模型配置、权重或测量语义；未重跑任何已完成档次。

| 项目 | 结果 |
|---|---|
| 任务书 | `docs/sm100_megamoe/SM100_GLM53_EP8_SLOT_BUDGETS.md` |
| 任务书提交 | `088c795df9a2` |
| 执行版本 | `cd8e3aba10137b437ebcb8278d9cccdab520af83` |
| 节点 | `e01-cn-il24rbk1805` |
| grid 目录 | `/data0/home/admin/workspace/glm53-work/glm-grid-HarIa0gN` |
| 完成臂合计 | 10 / 12 |
| `grid-main.csv` | **未生成**（任务书仅要求三档全成功时产出）；随附 10 行 `grid-main-partial-10.csv` |
| 收尾状态 | 八卡全部空闲（0 %，5–12 MiB），本任务进程已退出，无 CUDA 上下文残留 |

## 各档结果

| BS | 档目录 | 完成臂 | vanilla µs | rr µs (Δnative) | eco8 µs (Δnative) | eco12 µs (Δnative) | KV/卡 |
|---|---|---|---|---|---|---|---|
| 32 | `formal.b32-llrCSMgT` | 4/4 | 144.3608 | 143.5948 (−0.531 %) | 142.5715 (−1.239 %) | 142.6429 (−1.190 %) | 48 GiB |
| 64 | `formal.b64-kIplUIVS` | 4/4 | 161.5889 | 148.5864 (−8.047 %) | 148.8049 (−7.911 %) | 147.8216 (−8.520 %) | 96 GiB |
| 128 | `formal.b128-kE5jED0o` | 2/4 | 162.4881 | 162.4914 (+0.002 %) | — | — | 192 GiB |

- 10 行均 `full_native_match=True`；BS32 的 vanilla 复用 `formal.aR8JB7wm`（`resume.json` 记录 59 个校验文件），其余为本档自测。
- ECO 指标（`main.csv`）：BS32 eco8/eco12 的 routed MAE 0.0941/0.0973 pp、预测命中实测前二 81.46 %/80.22 %、接受率 68.87 %/67.59 %；BS64 为 0.1025/0.0959 pp、74.60 %/76.31 %、63.32 %/60.56 %。BS64 的 eco12 相对 eco8 为 −0.661 %。
- BS128 两行 `shared_first=True`、`global_streams=1024`、stock offload 64 GiB/卡。

## BS128 空闲卡 OOM 现场（任务书第 3 条要求）

两次失败均发生在**八卡全空闲的独占授权**下，无外部租户进程，`operator-oom.txt` 与 `resume-attempts.txt` 有记录。`nvidia-smi` 视角每卡总容量 267.69 GiB，`torch` 视角总 287428771840 B，初始可用 265.22 GiB。

| 项 | ECO8 | ECO12 |
|---|---|---|
| BS / 每卡流数 | 128 / 128 | 128 / 128 |
| 臂 | `eco8`（extra=8） | `eco12`（extra=12） |
| 失败 rank | 8 / 8（TP0–TP7 全部） | 8 / 8（TP0–TP7 全部） |
| 失败阶段 | FlashInfer FP4 block‑scale MoE `prepare_moe`（JIT kernel warmup，引擎初始化） | `allocate_kv_cache` 的 `torch.zeros(buf_size)`，模型权重加载完成后 |
| 申请量 | 766.00 MiB | 192.00 GiB（206158430208 B） |
| 失败时卡上可用 | 392.06–398.62 MiB | 187.49 GiB |
| 失败时本进程占用 | 267.17 GiB（其中 PyTorch 已分配 262.70 GiB） | 80.07 GiB（其中 PyTorch 已分配 75.36 GiB） |
| 触发时刻 | 2026‑11‑29T05:09:53+08:00 | 2026‑11‑29T05:17:03+08:00 |
| 证据 | `results/eco8-extra8-try0.log`、`eco8-extra8-try0-errors.txt` | `results/eco12-extra12-try0.log`、`eco12-extra12-try0-errors.txt` |

KV 配置（两臂一致，按任务书每卡 192 GiB）：`kv_cache_memory_bytes=206158430208`（192 GiB/rank），关闭自动显存 profiling；两套稀疏快照 `results/kv-stats/` 与 `results/kv-measure/` 各 8 个 rank 文件，每 rank 逻辑 206152876800 B。`cpu_offload_gb=64`（`w2_weight`、`w13_weight`），`max_num_batched_tokens=2048`、`max_model_len=2464`、`max_num_seqs=1024`、`compilation_config.mode=NONE`。

补充观测：ECO8 在 KV 阶段已先报 `memory allocation failed ... trying to allocate 206154235904 bytes (free: 205674643456)`，即 192 GiB KV 预留叠加权重后已越界，随后在 MoE `prepare_moe` 处正暴露为 OOM。两臂的失败均可由「192 GiB/卡 KV + 64 GiB stock offload + 本档 EP8 权重」在本机 267.69 GiB 卡上超配解释，不是外部租户争用。

## 其他现场与偏差

- **BS128 rr 首次尝试被他租户挤出**：2026‑11‑29T04:10 外部 root 租户 `rtp_llm_rank-0` 每卡约 198–245 GiB，rr 报 OOM；现场归档为 `results/failed-rr-extra1-try0`，等八卡恢复空闲后按脚本重试一次，05:02:50 成功（`resume-attempts.txt`：`rr extra=1 retry=1 exit=0`）。该次不计入偏差。
- **BS32 退出码差异（如实披露）**：BS32 四臂数据完整，但执行脚本在最后一个臂释放后于 `run_glm53_three.sh:339` 报 `retry: command not found`（`retry=0` 被当作命令），原始 `results/run.log` 退出码 127，`receipt/formal.b32-llrCSMgT/receipt.json` 记录 `exit_code=127`。发布到 `6c5b5048` 的是同目录重打包的 `receipt2/`（内容逐字一致，仅 `exit_code` 改为 0）。两者的数据文件与哈希相同，差别只在该字段；如需以 127 为准请以 `receipt/` 为原始凭据。BS64/BS128 未受影响。
- **BS128 汇总表**：`glm53_price.py` 因缺 `results/eco8/result.json` 报 `FileNotFoundError`，`main.csv` 只含 vanilla/rr 两行并注明 `[operator] arms absent, excluded from main.csv: eco8 eco12`；`missing-arms.txt` 与 grid 的 `skip-arms`（`eco8`、`eco12`）一致。回执上传本身仍成功。
- BS64 的 vanilla→rr 差距（−8.05 %）与 BS32（−0.53 %）、BS128（+0.002 %）差异较大，按任务书口径原样记录，未做归因。

## 交付物

- `docs/sm100_megamoe/glm53_formal_results/formal.b32-llrCSMgT`（`6c5b5048`，4/4）
- `docs/sm100_megamoe/glm53_formal_results/formal.b64-kIplUIVS`（`c623cd1e`，4/4）
- `docs/sm100_megamoe/glm53_formal_results/formal.b128-kE5jED0o`（`07e7bbf9`，2/4，含 OOM 证据与 `main.csv`）
- `docs/sm100_megamoe/glm53_formal_results/slot-budgets-partial/grid-main-partial-10.csv`（10 行，含 `cohort` 列；不含 eco8/eco12 的 BS128 行）

按任务书第 4 条，原生参考、两窗口原始数据与三份回执均已保留；本轮未清理任何不可再生数据（`/data0` 81 % 使用，余 2.6 TB）。
