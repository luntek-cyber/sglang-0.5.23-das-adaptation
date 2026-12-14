#!/bin/bash
set -x
cd ${SGLANG_WORKDIR}/src

# uninstall old sglang only, keep sglang-kernel and all HCU deps
pip uninstall -y sglang

# build wheel (no isolation: use installed HCU torch)
cd python
rm -rf dist build sglang.egg-info
python -m build --wheel --no-isolation -Cfeatures=all_hip 2>&1 | tail -40
ls -lh dist/*.whl

# install without touching dependencies
pip install dist/sglang-*.whl --no-deps --force-reinstall
echo "INSTALL_DONE"
python -c "import sglang; print('SGLANG_VERSION', sglang.__version__); print(sglang.__file__)"
