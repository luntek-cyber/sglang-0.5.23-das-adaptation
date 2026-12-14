import re
p = "<SGLANG_WORKDIR>/src/python/pyproject.toml"
s = open(p, encoding="utf-8").read()
s = s.replace('"torch==2.14.1",', '"torch>=2.11.0",')
s = s.replace('requires-python = ">=3.11"', 'requires-python = ">=3.10"')
s = s.replace('"sglang-kernel==0.4.10",', '"sglang-kernel==0.4.6.post1",')
# remove CUDA-only hard deps unavailable/irrelevant on HCU
drop_prefixes = (
    "flashinfer_python", "humming-kernels", "nvidia-cutlass-dsl", "nvidia-mathdx",
    "nvshmem4py", "cuda-python", "flash-attn-4", "quack-kernels", "sgl-flash-mla",
    "sgl-deep-gemm", "sgl-deep-ep", "transformers", "torchcodec", "tilelang",
)
lines = []
for line in s.splitlines(True):
    stripped = line.strip().strip('"').split("==")[0].split("[")[0]
    if any(stripped.startswith(d) for d in drop_prefixes):
        continue
    lines.append(line)
s = "".join(lines)
open(p, "wb").write(s.encode("utf-8"))
print("patched", p)
print([l for l in s.splitlines() if "torch" in l or "requires-python" in l or "sglang-kernel" in l][:12])
