# SGLang 0.5.23 DAS/HCU 适配与改动记录

日期：2026-12-09 ~ 2026-12-11
目标机器：HCU gfx936 单机双卡（每卡 64GB），torch 2.11.0 + DTK 26.04
结论：0.5.23 上游源码 + 0.5.22 DAS/HCU 分支三方合并后，在 HCU 上完成编译、安装与运行验证，LLM TP2 与 diffusion(MOSS-Image) 均可正常服务；产物为 `sglang-das-0.5.23.plugin.zip`。

---

## 1. 背景与思路

需求来源是 sglang 官方文档的 "Install on NVIDIA GPUs" 页面。先确认了一个关键事实：

- 所谓 `sglang-diffusion` **不是一个独立 pip 包**，而是 `pip install "sglang[diffusion]"` 的一个 extra。
- 入口是 `sglang generate` / `sglang serve --model-type diffusion`，代码位于 `python/sglang/multimodal_gen/`（本地注册表约 119 个 HF 模型路径、69 个 pipeline）。
- NVIDIA CUDA 文档中的安装步骤（重装 torch 2.13、flash-attn 等）**不适用于 HCU/ROCm**，照做会破坏 torch 2.11 + dtk2604 的既有环境。

因此适配策略确定为：**保持上游 0.5.23 为新基线，把 0.5.22 DAS/HCU 分支的改动三方合并回放上去**，再在 HCU 现场完成构建与补丁修正。用户选择了"合并出 0.5.23 DAS 插件包（推荐）"路线。

## 2. 输入物

| 角色 | 文件 | 说明 |
|---|---|---|
| base（共同祖先） | `sglang-v0.5.22.tar.gz` | upstream v0.5.22，tag `baa9befa381511cd4d56f83980951e5a45fffc6d` |
| theirs（DAS 侧） | `sglang-das-0.5.22.plugin.zip` | HCU/DAS 分支树快照，2026-10-26 |
| ours（目标） | `sglang-0.5.23.zip` | upstream 0.5.23 |

产物：

- `sglang-das-0.5.23.plugin.zip`（约 52MB）
- `sglang-das-0.5.23-conflicts.md`（冲突清单报告，同时写入包内 `docs/internal/sglang-v0.5.23-das-port-report.md`）

## 3. 三方合并方法（`merge_port.py`）

核心用 `git merge-file` 做三方合并，全程在内存中读写 zip/tar，规避 Windows 路径与符号链接问题：

```python
rc, out = subprocess.run(["git", "merge-file", "-p", "--stdout", pt, pb, pd],
                         capture_output=True)   # pt=ours, pb=base, pd=theirs
```

分类处理逻辑：

1. **DAS 新增文件**（`set(D) - set(B)`）：目标无则直接加入；同路径内容不同则尝试三方合并，失败保留冲突标记。
2. **DAS 删除文件**（`set(B) - set(D)`）：目标未改动则删除；目标也改了则保留目标版本并记录冲突。
3. **DAS 修改文件**（`B[k] != D[k]`）：目标=基线则直接应用 DAS 版；目标=DAS 则 noop；两边都改则 `git merge-file` 自动合并，失败保留冲突标记。
4. **版本号对齐**：对 `python/sglang/version.py`、`python/pyproject.toml`、`python/sglang/kernels/aot/pyproject.toml` 等显式声明版本的文件做 `0.5.22 → 0.5.23` 字面替换（其余用 setuptools-scm 动态取版本）。
5. **写入说明与冲突报告**：`README_DAS_0.5.23.md` + 包内冲突报告。

### 合并统计

| 项 | 数量 |
|---|---|
| DAS 新增文件 | 906 |
| DAS 删除文件 | 78（与目标修改冲突 0） |
| DAS 修改文件：直接应用 / 无需改动 | 253 / 549 |
| 三方自动合并成功 | 662 |
| **仍存在冲突** | **543**（二进制 0） |
| DAS 改过但 0.5.23 上游已移除、未回填 | 139 |

> 注意：合并包中保留了 `<<<<<<< / ======= / >>>>>>>` 冲突标记（约 430+ 个 Python 文件受影响）。这些是"源码级合并产物"，**不等于最终可运行版本**。真正的可运行状态是在 HCU 机器上解包后，通过第 4/5 节现场补丁 + 编译形成的。

## 4. HCU 现场构建流程

在 HCU 机器 `<SGLANG_WORKDIR>/` 下完成：

1. **解包**（zip 内含符号链接/代理问题，用 Python 两遍解压，`--noproxy '*'` 或清空代理）。
2. **AOT kernel 构建**：`cd python/sglang/kernels/aot && python setup_hip.py install`。
3. **修正 `pyproject.toml`**（`fix_pyproject.py`）——关键，因为上游 0.5.23 依赖与 HCU 环境冲突：
   - `torch==2.14.1` → `torch>=2.11.0`（HCU 只有 2.11 + dtk2604）
   - `requires-python >=3.11` → `>=3.10`（HCU 是 Python 3.10）
   - `sglang-kernel==0.4.10` → `0.4.6.post1`
   - 移除 CUDA-only 硬依赖：`flashinfer_python`、`humming-kernels`、`nvidia-cutlass-dsl`、`nvidia-mathdx`、`nvshmem4py`、`cuda-python`、`flash-attn-4`、`quack-kernels`、`sgl-flash-mla`、`sgl-deep-gemm`、`sgl-deep-ep`、`transformers`、`torchcodec`、`tilelang`
   - **不要按 NVIDIA 文档装 torch 2.13**：该 wheel 在 HCU 源 404，且会破坏 dtk2604 环境。
4. **打 wheel**（`install_sglang.sh`）：`python -m build --wheel --no-isolation -Cfeatures=all_hip`，再 `pip install dist/*.whl --no-deps --force-reinstall`（只换 sglang，保留 sglang-kernel 与全部 HCU 依赖）。
5. **版本号修正**（`install_final.py`）：打出的 wheel 元数据版本为 `0.0.0.dev0`，patch 为 `0.5.23`。
6. **补回上游文件**（`add_missing_upstream_files.py`）：从 upstream0523 复制合并时缺失的 `kernels/ops/*.py` 到 src 与 site-packages。
7. **回填合并冲突**：`fix_imports2/3.py`、`fix_kernel_alias.py`、`fix_kvconfig.py`、`fix_logits_import.py`、`fix_namedtuple_imports.py`、`fix_triton_backend_imports*.py`、`fix_server_args*.py`、`patch_kernel_symbols.py`、`patch_missing_symbols_v2.py`、`fix_aiter*.py`、`fix_cudagraph.py`、`move_prefetch_call.py`、`fix_chat_encode_messages.py`、`fix_return_constraint.py`、`fix_template_tool_parser.py` 等，逐一修正合并遗留的符号/导入/命名元组/字段问题。

### 现场依赖版本（最终）

```
sglang                 0.5.23
sglang-kernel          0.4.6.post1+dtk2604.torch2110...
sglang-router          0.3.2+dtk2604.torch2110...
torch                  2.11.0
tokenspeed-mla         0.1.8
tokenspeed-triton      3.8.10.post20260906
```

## 5. 关键功能性补丁（合并之外，影响可运行性）

| 脚本 | 作用 | 验证 |
|---|---|---|
| `fix_quick_allreduce.py` | 补回 0.5.23 合并丢失的 `use_quick_custom_allreduce = get_bool_env_var("SGLANG_USE_QUICK_CUSTOM_ALLREDUCE", default="false")`（TP 自定义 allreduce 开关） | 补回后 Qwen3-8B TP2 36/36 CUDA graph 全部成功 |
| `patch_streaming_v2.py` | MOSS loader ABI 兼容：在 `component_loader.py`/`transformer_loader.py` 的 loader 签名中容忍 `streaming_state_dict_load: bool = False` 参数 | MOSS 模型加载不再因签名不匹配报错 |
| `patch_compile_v2.py` | 性能实验用：注释 MOSS `validate_server_args` 中 `enable_torch_compile` 的硬禁（"has not been validated"）；备份 `moss_image.py.bak_perfcompile` | 开启 torch.compile 后画质无损、−37%（见优化报告第 9/10 节） |

> minimax-h3-image 曾尝试用 diffusers modular 路线适配，因 0.5.23 原生不支持 image、且 OOM，最终放弃并清理补丁（`cleanup_h3.py`）。

## 6. 验证结果

### 6.1 LLM TP2（验证 0.5.23-das 可用）

- 模型：Qwen3-8B
- 参数：`--tp 2 --attention-backend triton --mem-fraction-static 0.35`，端口 31999
- 结果：服务正常启动，36/36 CUDA graph capture 成功，推理请求返回正常 → **确认 0.5.23-das 合并包可用**。

### 6.2 Diffusion / MOSS-Image

- `--model-type diffusion --pipeline MOSSImagePipeline --backend sglang --num-gpus 1 --port 30000`
- 双卡 SP 出现上下镜像伪影（Ulysses 序列拼接问题），切单卡后正常。
- 最终以 `--enable-torch-compile` 生产配置稳定运行，health 200，21.5s/张，画质无损（详见 `MOSS_IMAGE_PERF_REPORT.md`）。

## 7. 已知问题与风险

1. **合并包含冲突标记**：`sglang-das-0.5.23.plugin.zip` 是源码级三方合并产物，未逐个解冲突，直接拿它当干净源码树使用会有语法错误风险；可用状态是 HCU 上补过补丁的安装树。如需重新做干净包，应基于 HCU 上已验证的 installed tree 反向导出。
2. **版本升级需重验**：torch.compile 放开、MOSS loader ABI 补丁都是针对 torch 2.11 + dtk2604 验证的，升级 sglang/torch 版本需在实验实例重测画质与稳定性。
3. **DAS 改过但 0.5.23 已移除的 139 个文件未回填**：目前服务路径未受影响，但若后续用到相关功能需按需从 0.5.22 分支回填。
4. **H3-Image 不支持**：0.5.23 原生 diffusion 注册表不支持 minimax-h3-image 的 image 生成，diffusers modular 路线 OOM，暂无可用路径。

## 8. 复现步骤（简版）

```bash
# 1. 三方合并（本地）
python merge_port.py            # 产出 sglang-das-0.5.23.plugin.zip + 冲突报告

# 2. HCU 解包到 <SGLANG_WORKDIR>/src
# 3. AOT kernel
cd python/sglang/kernels/aot && python setup_hip.py install

# 4. 修 pyproject + 构建 + 装 wheel（不装依赖）
python fix_pyproject.py && bash install_sglang.sh && python install_final.py
python add_missing_upstream_files.py

# 5. 逐条执行第 4 节冲突修复脚本 + 第 5 节功能补丁

# 6. 验证
python -c "import sglang; print(sglang.__version__)"   # 0.5.23
# TP2: sglang serve --tp 2 --attention-backend triton --mem-fraction-static 0.35 --port 31999
# diffusion: sglang serve --model-type diffusion --pipeline MOSSImagePipeline --num-gpus 1 --port 30000
```

## 附：相关文件索引

- 合并脚本：`_adapt_0523/merge_port.py`；冲突报告：`inference_code/sglang-das-0.5.23-conflicts.md`
- 构建/依赖：`install_sglang.sh`、`fix_pyproject.py`、`install_final.py`、`add_missing_upstream_files.py`
- 冲突修复：`fix_*.py`、`patch_kernel_symbols.py`、`patch_missing_symbols_v2.py` 等
- 功能补丁：`fix_quick_allreduce.py`、`patch_streaming_v2.py`、`patch_compile_v2.py`
- MOSS 优化与验证：`MOSS_IMAGE_PERF_REPORT.md`（profile、优化收益、并发、精度验证）
