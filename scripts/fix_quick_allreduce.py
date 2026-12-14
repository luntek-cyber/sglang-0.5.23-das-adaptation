"""Restore use_quick_custom_alldefine definition lost in the 0.5.23 merge."""
import sys

path = sys.argv[1]
s = open(path, encoding="utf-8").read()
if "use_quick_custom_allreduce = get_bool_env_var(" in s:
    print("already present:", path)
    sys.exit(0)

anchor = "_is_musa = is_musa()\n"
if anchor not in s:
    print("ANCHOR NOT FOUND:", path)
    sys.exit(2)

addition = (
    anchor
    + '\nuse_quick_custom_allreduce = get_bool_env_var(\n'
    + '    "SGLANG_USE_QUICK_CUSTOM_ALLREDUCE", default="false"\n'
    + ')\n'
)
s = s.replace(anchor, addition, 1)
open(path, "w", encoding="utf-8").write(s)
print("patched:", path)
