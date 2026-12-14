import sys, base64
sys.path.insert(0, '<SOURCE_DIR>')
from rcli import client

SCRIPT = "\n".join([
    'import ast, os, shutil',
    'B="<SITE_PACKAGES>/sglang/multimodal_gen/runtime/loader/component_loaders"',
    'files=[B+"/component_loader.py", B+"/transformer_loader.py"]',
    'NEEDLE="        dtype: torch.dtype,\\n        *,\\n        component_starts_on_cpu: bool,"',
    'REPL="        dtype: torch.dtype,\\n        *,\\n        streaming_state_dict_load: bool = False,\\n        component_starts_on_cpu: bool,"',
    'for path in files:',
    '    if not os.path.exists(path): print("SKIP",path); continue',
    '    src=open(path).read()',
    '    bak=path+".bak_moss"',
    '    if not os.path.exists(bak): shutil.copy(path,bak)',
    '    cnt=src.count(NEEDLE)',
    '    print("OCC", path.split("/")[-1], cnt)',
    '    if cnt==0: continue',
    '    new=src.replace(NEEDLE,REPL)',
    '    ast.parse(new)',
    '    open(path,"w").write(new)',
    '    print("PATCHED", path.split("/")[-1])',
    'print("DONE")',
])

b64 = base64.b64encode(SCRIPT.encode()).decode()
cmd = 'echo ' + b64 + ' | base64 -d > /tmp/psv2.py && python /tmp/psv2.py 2>&1 | tail -20'
c = client()
try:
    stdin, stdout, stderr = c.exec_command(cmd, timeout=90)
    print(stdout.read().decode('utf-8', 'replace'))
    err = stderr.read().decode('utf-8', 'replace')
    if err.strip(): print('STDERR:', err[-600:])
finally:
    c.close()
