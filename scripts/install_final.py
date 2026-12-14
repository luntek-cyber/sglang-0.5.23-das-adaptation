import zipfile, os, shutil, subprocess

base = "<SGLANG_WORKDIR>/src/python/dist"
whl = os.path.join(base, "sglang-0.0.0.dev0-py3-none-any.whl")
new_whl = os.path.join(base, "sglang-0.5.23-py3-none-any.whl")

with zipfile.ZipFile(whl) as zin, zipfile.ZipFile(new_whl, "w", zipfile.ZIP_DEFLATED) as zout:
    for i in zin.infolist():
        data = zin.read(i.filename)
        if i.filename == "sglang/_version.py":
            t = data.decode("utf-8")
            t = t.replace("__version__ = version = '0.0.0.dev0'", "__version__ = version = '0.5.23'")
            t = t.replace("__version_tuple__ = version_tuple = (0, 0, 0, 'dev0')", "__version_tuple__ = version_tuple = (0, 5, 23)")
            data = t.encode("utf-8")
        elif i.filename.endswith(".dist-info/METADATA"):
            data = data.decode("utf-8").replace("0.0.0.dev0", "0.5.23").encode("utf-8")
        zout.writestr(i, data)

# rename dist-info dir inside zip is complex; pip uses METADATA Version, plus dir name
# simpler: rename entries by rewriting with corrected dist-info path
tmp = new_whl + ".tmp"
with zipfile.ZipFile(new_whl) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for i in zin.infolist():
        name = i.filename.replace("sglang-0.0.0.dev0.dist-info", "sglang-0.5.23.dist-info")
        zout.writestr(name, zin.read(i.filename))
os.replace(tmp, new_whl)
print("patched wheel", new_whl, os.path.getsize(new_whl))
