# SM90 执行者 · 取得 GLM 镜像的原始子模块提交

本任务只读取现有 Git 对象并发布回执，不需要 GPU、模型、权重、编译或启动服务。GLM 外层镜像为 `ehdbdns/rtpllm-glm5-cu13@078f7100`。其中 `19bd0e1b877afab3b3bc7ed0c9f98cfbf25b1b56` 是普通文档的 blob，当前镜像树没有 `github-opensource` 条目。移植需要原始外层提交实际记录的内层版本。

在上份回执指定的内部工作树执行以下只读命令。即使子模块未初始化，第一条 ls-tree 也能给出 gitlink，无需重新克隆外层。

```bash
set -eu
outer=/home/admin/workspace/aop_lab/app_source/rtpllm_glm5
src=$(git -C "$outer" rev-parse --verify '6fc70975^{commit}')
echo "outer_commit=$src"
git -C "$outer" ls-tree "$src" -- github-opensource
git -C "$outer" rev-parse "$src^{tree}"
```

1. 回传以上输出，保留模式、类型和完整 40 位哈希。如果条目是 `160000 commit`，这个哈希就是本次目标。若输出为空或类型异常，请在同一份回执记录原样输出和 `git -C "$outer" submodule status --cached`，不要推测哈希。
2. 如果子模块已有独立 checkout，可附该 checkout 的 HEAD 并注明是否等于 gitlink。在 gitlink 对应提交可读时，附上 `git -C "$outer/github-opensource" ls-tree <实际的40位提交> -- rtp_llm/eplb rtp_llm/models_py/model_desc` 的结果。跳过任何耗时的下载或构建。
3. 沿用此前回执的发布方式，在 `ehdbdns/gcmoe-sm90` 的 main 分支提交 `docs/trace_handover_20261119/REPLY_SM90_RTPLLM_GLM_INNER_PIN.md`。只发布上述版本元数据。源码留在现有私有仓库。原工作树与分支指针保持原样。
