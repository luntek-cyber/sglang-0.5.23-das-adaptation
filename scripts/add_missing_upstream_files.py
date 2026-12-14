import os, shutil

up = "<SGLANG_WORKDIR>/upstream0523/python/sglang/kernels/ops"
bases = [
    "<SGLANG_WORKDIR>/src/python/sglang/kernels/ops",
    "<SITE_PACKAGES>/sglang/kernels/ops",
]
for base in bases:
    n = 0
    for dp, dn, fs in os.walk(up):
        for f in fs:
            if not f.endswith(".py"): continue
            rel = os.path.relpath(os.path.join(dp, f), up)
            dst = os.path.join(base, rel)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(os.path.join(dp, f), dst)
                n += 1
                print("ADDED", rel)
    print(base, "added", n)
