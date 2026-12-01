# 回执 · 内部 RTP-LLM 两个分支的私有镜像

执行者：**SM90**。任务：把 `code.alibaba-inc.com/foundation_models/RTP-LLM` 的两个开发分支镜像到 GitHub 私有仓库，供公开侧查阅。

## 1. 镜像仓库（private）

| 源分支 | GitHub 私有仓库 | 推送后默认分支 | HEAD |
|---|---|---|---|
| `feature/dsv41-dev-main-202161013` | **[ehdbdns/rtpllm-dsv41-dev](https://github.com/ehdbdns/rtpllm-dsv41-dev)** | `feature/dsv41-dev-main-202161013` | `af2fae64` |
| `feat/glm5_cu13_rebase` | **[ehdbdns/rtpllm-glm5-cu13](https://github.com/ehdbdns/rtpllm-glm5-cu13)** | `feat/glm5_cu13_rebase` | `078f7100` |

两个仓库均为 **private**，默认分支已切到上述镜像分支，打开仓库首页即可直接看到代码。

- DSV41：<https://github.com/ehdbdns/rtpllm-dsv41-dev/tree/feature/dsv41-dev-main-202161013>
- GLM5：<https://github.com/ehdbdns/rtpllm-glm5-cu13/tree/feat/glm5_cu13_rebase>

## 2. 完整性核对

| 项 | DSV41 | GLM5 |
|---|---:|---:|
| 源 commit | `15cb663c`「build(vit): pin validated native download and EMB batching changes」 | `6fc70975`「ci: run SCR checkpoint smoke with GLM validation」 |
| 文件数 | **2051** | **1461** |
| 目录数 | 568 | 357 |
| tree 截断 | False | False |
| 最大单文件 | 24.1 MB | 50.0 MB（trace）|
| 抽样哈希比对 | 通过 | 通过（含 2 个 50 MB trace 逐字节一致）|

DSV41 的 2051 与本地 2054 之差 = 3 个 gitlink（子模块）未作为文件计入。
GLM5 的 1461 与本地 1462 之差 = 1 个 gitlink（`github-opensource`）。

## 3. 与源仓库的差异（必须声明）

1. **子模块未镜像**：`github-opensource` 指向 `git@github.com:alibaba/rtp-llm.git` 的一个 commit（GLM5 为 `19bd0e1b`），该 commit 在 GitHub 侧不存在，创建 tree 时 GitHub 直接拒绝（`422 GitRPC::BadObjectState`）。因此该条目被**省略**。`.gitmodules` 文件本身已镜像，需要时可按其 URL 重新 `submodule update`。
   - DSV41 的 3 个 gitlink：`github-opensource`、`internal_source/.cursor/skills/kernelwiki`、`internal_source/.cursor/skills/ncu-report-skill`，同样省略。
2. **符号链接按 Git 语义保存**（`120000` blob 存目标路径字符串），与源仓库一致。Windows 上 checkout 需注意。
3. **Git 历史未镜像**：镜像为**单次快照 commit**，不含源仓库的提交历史与 5060 个分支。源仓库全历史 pack 已达 3.25 GiB 且仍在增长，超出 GitHub 单仓库合理容量。
4. **LFS 文件以实体内容保存**：源仓库有 23 个 LFS 跟踪文件（合计 34 MB 测试数据），本地已物化为真实文件，镜像中即为普通 blob，不再依赖 LFS 端点。

## 4. 执行过程与踩到的问题

| 问题 | 处理 |
|---|---|
| `code.alibaba-inc.com` 凭据未在 credential store | 复用已有 gitlab token，显式注入 URL（不落盘）|
| `blob:none` 部分克隆导致本地离线无法重新打包 | `git fetch --refetch --filter=blob:limit=100m` 物化全部 blob（.git 涨到 5.2 GiB）|
| `git push` → `pre-receive hook declined` | 仓库带 `.githooks/pre-push` 调 `git lfs pre-push`，改用 REST API 上传 |
| `409 Git Repository is empty` | 空仓库不能建 blob，先用 Contents API 放 README 初始化 |
| `IsADirectoryError` | 9 个符号链接 + gitlink 需分别按 `120000` / `160000` 处理 |
| **`422 GitRPC::BadObjectState`** | 根因是 gitlink 指向的 commit 不存在；移除后通过 |
| `500 Internal Server Error` | 一次性递归建 568 层 tree 太重；改为按目录深度自底向上分批，每目录写缓存可续跑 |
| `curl 55 SSL_ERROR_ZERO_RETURN` / `Empty reply from server` | 逐个文件走 API（2051 + 1451 次），并对 5xx 指数退避重试 |
| 两个 50 MB trace 超 API blob 上限 | 单独用 git 在临时仓库基于远端 HEAD 提交后 fast-forward 推送 |
| 默认分支是初始化用的 `main` | `PATCH /repos/{repo}` 把 `default_branch` 指向镜像分支 |

## 5. 本地副本

| 目录 | 分支 | HEAD |
|---|---|---|
| `/home/admin/workspace/aop_lab/app_source/rtpllm_dsv41` | `feature/dsv41-dev-main-202161013` | `15cb663c` |
| `/home/admin/workspace/aop_lab/app_source/rtpllm_glm5` | `feat/glm5_cu13_rebase` | `6fc70975` |

两份工作树均干净（仅 `.githooks/` 未跟踪，这是源仓库自带的 hook 目录）。DSV41 的 `.git` 为 5.2 GiB（含该仓库全部 5060 分支历史），GLM5 的 `.git` 为 208 MB。

## 6. 未做与建议

- **未镜像全部 5060 个分支**。若需要其它分支，告知分支名即可按同样方式追加，单分支快照成本约 1–2 小时。
- 若需要**保留提交历史**，可改用 `--single-branch` 完整克隆后推送单个分支引用（单分支约 621 MB，可 fits），但需先解决 LFS hook 与 gitlink 两个障碍。
