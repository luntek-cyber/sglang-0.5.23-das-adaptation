# SGLang 0.5.23 DAS/HCU 适配

把 SGLang **上游 v0.5.23** 与 **DAS/HCU 分支 v0.5.22** 做三方合并，在 HCU（gfx936 / DTK 26.04 / torch 2.11）上完成构建与运行验证。产物在目标环境可同时服务 LLM TP2 与 MOSS-Image diffusion。

## 关键结论

- `sglang-diffusion` 不是独立 pip 包，而是 `pip install "sglang[diffusion]"` 的 extra；入口为 `sglang generate` / `sglang serve --model-type diffusion`。
- NVIDIA 安装文档里的「重装 torch 2.13 + flash-attn」步骤**不适用于 HCU/ROCm**，会破坏既有 torch 2.11 + DTK 环境。
- 策略：以上游 0.5.23 为 ours、0.5.22 为 base、DAS 分支为 theirs，用 `git merge-file` 三方合并，再在 HCU 现场补依赖与冲突修复。
- 合并包是**源码级产物**，保留冲突标记；可运行状态是现场补过补丁的安装树。

## 目录结构

```
README.md
docs/SGLANG_0.5.23_DAS_ADAPTATION.md   # 完整改动记录、合并统计、验证结果
scripts/
  merge_port.py                        # 三方合并 zip/tar（内存中）
  fix_pyproject.py                     # 依赖与 Python 版本对齐
  install_sglang.sh                    # 构建 wheel 并只替换 sglang
  install_final.py                     # 修正 wheel 元数据版本
  add_missing_upstream_files.py        # 回填上游 kernels/ops
  fix_quick_allreduce.py               # 补回 TP quick allreduce 开关
  patch_streaming_v2.py                # MOSS loader ABI 兼容
  patch_compile_v2.py                  # 放开 MOSS torch.compile 校验（性能实验）
  rcli.py / rshell.py                  # 远程执行/传输工具（仅用环境变量凭据）
configs/env.example.sh                 # 环境变量模板（不含真实凭据）
```

## 使用方法

### 1. 准备输入物

| 角色 | 文件 |
|---|---|
| base | `sglang-v0.5.22.tar.gz`（upstream tag `baa9befa...`） |
| theirs | `sglang-das-0.5.22.plugin.zip` |
| ours | `sglang-0.5.23.zip` |

### 2. 三方合并（本地）

```bash
python scripts/merge_port.py
# 产出 sglang-das-0.5.23.plugin.zip + 冲突报告
```

合并统计：DAS 新增 906 / 删除 78 / 修改 802；自动合并成功 662；仍存在冲突 543；DAS 改过但上游已移除未回填 139。

### 3. HCU 现场构建

```bash
cp configs/env.example.sh .env && source .env
# 解包到 $SGLANG_WORKDIR（zip 含符号链接，建议 Python 两遍解压）

cd "$SGLANG_WORKDIR/python/sglang/kernels/aot"
python setup_hip.py install

cd "$SGLANG_WORKDIR"
python scripts/fix_pyproject.py
bash scripts/install_sglang.sh
python scripts/install_final.py
python scripts/add_missing_upstream_files.py
# 再按 docs 第 4/5 节逐条执行冲突修复与功能补丁
python -c "import sglang; print(sglang.__version__)"   # 0.5.23
```

关键依赖约束：`torch==2.14.1 → >=2.11.0`、`requires-python >=3.11 → >=3.10`、`sglang-kernel 0.4.10 → 0.4.6.post1`；移除 CUDA-only 硬依赖（flashinfer_python、nvidia-cutlass-dsl、nvshmem4py 等）。装 wheel 时用 `--no-deps --force-reinstall`，只换 sglang。

### 4. 验证

```bash
# LLM TP2
sglang serve --model-path "$MODEL_ROOT/qwen3-8b" --tp 2 \
  --attention-backend triton --mem-fraction-static 0.35 --port 31999
# 36/36 CUDA graph capture 成功、推理正常 → 合并包可用

# Diffusion
sglang serve --model-type diffusion --pipeline MOSSImagePipeline \
  --backend sglang --num-gpus 1 --port 30000
```

## 已知风险

1. 合并包含 `<<<<<<<` 冲突标记，不能直接当干净源码树；可用状态是 HCU 上补过补丁的安装树。
2. 139 个「DAS 改过但 0.5.23 已移除」的文件未回填，用到相关功能时需按需恢复。
3. minimax-h3-image：0.5.23 原生 diffusion 注册不支持，diffusers modular 路线 OOM，暂无可用路径。
4. 升级 sglang/torch 后，MOSS loader ABI 与 torch.compile 放开补丁需重新验证。

## 脱敏说明

本目录所有主机名、账号、SSH 端口、内部绝对路径均已替换为 `<...>` / `${VAR}` 占位符；远程工具只读取 `SGLANG_SSH_HOST/PORT/USER/KEY_PATH` 环境变量。请通过 `configs/env.example.sh` 配置自己的环境，**不要提交任何凭据**。
