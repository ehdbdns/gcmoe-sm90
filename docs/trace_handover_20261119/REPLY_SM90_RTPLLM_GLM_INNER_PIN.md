# 回执 · GLM 镜像的原始子模块提交

执行者：**SM90**。任务 `docs/trace_executor_20261119/SM90_RTPLLM_GLM_INNER_PIN.md`（`0cb4be1`）。纯只读，未使用 GPU、未克隆下载、未改动任何工作树或分支指针。

## 1. 目标哈希（任务书第 1 条）

```bash
$ outer=/home/admin/workspace/aop_lab/app_source/rtpllm_glm5
$ src=$(git -C "$outer" rev-parse --verify '6fc70975^{commit}')
outer_commit=6fc709755e429cf7bf00dde2628ee91a9e600e51

$ git -C "$outer" ls-tree "$src" -- github-opensource
160000 commit 1fd591e6225b372b1b4fb1ba22fd8b13215a54a0	github-opensource

$ git -C "$outer" rev-parse "$src^{tree}"
e86167692e67307790edeb48f648485f08d42d36

$ git -C "$outer" submodule status --cached
-1fd591e6225b372b1b4fb1ba22fd8b13215a54a0 github-opensource
```

| 字段 | 值 |
|---|---|
| 模式 | `160000` |
| 类型 | `commit` |
| **gitlink 完整哈希** | **`1fd591e6225b372b1b4fb1ba22fd8b13215a54a0`** |
| 外层 commit | `6fc709755e429cf7bf00dde2628ee91a9e600e51` |
| 外层 tree | `e86167692e67307790edeb48f648485f08d42d36` |

**更正上份回执的一处错误**：`ehdbdns/rtpllm-glm5-cu13` 回执里写的 `19bd0e1b877afab3b3bc7ed0c9f98cfbf25b1b56` 并不是子模块版本，它是**根目录 `.gitmodules` 文件的 blob 哈希**（`git rev-parse '6fc70975:.gitmodules'` 可复现）。真正的子模块 commit 是上表的 `1fd591e6`。

## 2. 子模块 checkout 状态（任务书第 2 条）

本机**没有** `github-opensource` 的独立 checkout：

```bash
$ ls -a "$outer/github-opensource"
.  ..
$ git -C "$outer/github-opensource" cat-file -e 1fd591e6^{commit}
ABSENT
```

目录为空，`1fd591e6` 不在本地对象库中。因此 `git -C "$outer/github-opensource" ls-tree 1fd591e6 -- rtp_llm/eplb rtp_llm/models_py/model_desc` 无法在本地执行。

**改用只读 API 查询上游 `alibaba/rtp-llm`**（`.gitmodules` 记录的 URL 为 `git@github.com:alibaba/rtp-llm.git`），该 commit 可读（HTTP 200），内容如下：

```
commit: 1fd591e6225b372b1b4fb1ba22fd8b13215a54a0
date:   2026-09-15T10:56:31Z
msg:    feat(scr): port checkpoint support to GLM5 CUDA 13
tree:   11b62e386a15f7c5cbd387b13566397efdc5ace3
```

**`rtp_llm/eplb`（2 项）**

| 类型 | blob sha | 名称 |
|---|---|---|
| file | `b8e0a124e458` | `ep_balancer.py` |
| file | `6cf8101f2ab8` | `eplb.py` |

**`rtp_llm/models_py/model_desc`（13 项）**

| 类型 | blob sha | 名称 |
|---|---|---|
| file | `3a14762b5ef5` | `bert.py` |
| file | `6e9977830b6e` | `block_map.py` |
| file | `8d4639c41e8a` | `deepseek_v4_model.py` |
| file | `330d0470488b` | `deepseek_v4_mtp_model.py` |
| file | `43558aaea066` | `disaggregate_qwen3.py` |
| file | `ac6bd0fd33a6` | `generic_moe.py` |
| file | `edb2af95080f` | `generic_moe_mtp.py` |
| file | `9b32aa5fc196` | `kimi_linear.py` |
| file | `b185e2ab79c3` | `module_base.py` |
| file | `25e7c36a4f59` | `qwen2_mtp.py` |
| file | `7a4e7d81d61b` | `qwen3.py` |
| file | `bb7821abd0f9` | `qwen3_next.py` |
| file | `9c41912fd6af` | `qwen3_next_mtp.py` |

## 3. 顺带确认的 DSV41 外层信息

同一方法读取 `rtpllm_dsv41@15cb663c`：

```bash
$ git -C /home/admin/workspace/aop_lab/app_source/rtpllm_dsv41 ls-tree HEAD | awk '$2=="commit"'
160000 commit 581348164d9020e475e662b81b58b8fe2fbfb118	github-opensource
```

| 路径 | gitlink 哈希 |
|---|---|
| `github-opensource` | `581348164d9020e475e662b81b58b8fe2fbfb118` |
| `internal_source/.cursor/skills/kernelwiki` | `b6b4301f15e8ce6955a56776690643ce5db369e6` |
| `internal_source/.cursor/skills/ncu-report-skill` | `74a12918e9f64d78036f14da5f8765e435b949a4` |

## 4. 对镜像回执的更正

`REPLY_SM90_RTPLLM_MIRROR.md` 第 3 节第 1 条写的「GLM5 为 `19bd0e1b`」应改为 **`1fd591e6225b372b1b4fb1ba22fd8b13215a54a0`**，`19bd0e1b` 是 `.gitmodules` 的 blob。该 commit 在 `alibaba/rtp-llm` 上**存在**（非「上游不存在」），当初建 tree 失败是因为它不在被镜像的 `ehdbdns` 仓库对象库内。

## 5. 未做的事

按要求**未**下载子模块、未构建、未重新克隆外层、未改动任何工作树或分支指针。源码仍在原私有仓库位置；本回执只发布版本元数据。
