import sys, base64
sys.path.insert(0, '<SOURCE_DIR>')
from rcli import client

remote_py = r'''
import os, shutil
p = "<SITE_PACKAGES>/sglang/multimodal_gen/configs/pipeline_configs/moss_image.py"
bak = p + ".bak_perfcompile"
if not os.path.exists(bak):
    shutil.copy2(p, bak)
lines = open(p).readlines()
out = []
i = 0
patched = False
while i < len(lines):
    line = lines[i]
    if "if server_args.enable_torch_compile:" in line and "[PERF-EXP]" not in "".join(lines[max(0,i-1):i]):
        indent = line[:len(line)-len(line.lstrip())]
        out.append(indent + "# [PERF-EXP] torch.compile unblocked for benchmarking\n")
        out.append(indent + "# " + line.lstrip())
        # comment the next line (the raise), if it is a raise
        if i+1 < len(lines) and "raise ValueError" in lines[i+1]:
            out.append("# " + lines[i+1])
            i += 1
        patched = True
    else:
        out.append(line)
    i += 1
if patched:
    open(p, "w").writelines(out)
print("patched:", patched)
txt = open(p).read()
print("active raise still present:", 'raise ValueError("MOSSImage torch.compile support has not been validated.")' in txt.replace("#         raise","X").replace("#            raise","X").replace("#     raise","X"))
for n,l in enumerate(open(p),1):
    if "torch_compile" in l or "PERF-EXP" in l:
        print(f"  {n}: {l.rstrip()}")
'''

b64 = base64.b64encode(remote_py.encode()).decode()
cmd = "echo %s | base64 -d > /tmp/_patch2.py && python3 /tmp/_patch2.py" % b64
c = client()
try:
    stdin, stdout, stderr = c.exec_command(cmd, timeout=60)
    print(stdout.read().decode('utf-8', 'replace'))
    err = stderr.read().decode('utf-8', 'replace')
    if err.strip():
        print("STDERR:", err[-1500:])
finally:
    c.close()
