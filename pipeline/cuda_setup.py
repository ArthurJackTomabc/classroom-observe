# -*- coding: utf-8 -*-
"""注册 pip 安装的 CUDA 运行库目录（cublas/cudnn），供 ctranslate2 / onnxruntime 使用。

必须在 import ctranslate2 / onnxruntime 之前调用。
"""
import glob
import os

_DIRS = []
_HANDLES = []  # add_dll_directory 句柄必须保活，GC 会撤销注册


def _add(d):
    if d in _DIRS:
        return
    try:
        _HANDLES.append(os.add_dll_directory(d))
    except (AttributeError, OSError):
        pass
    os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    _DIRS.append(d)


def setup():
    import site
    candidates = []
    try:
        candidates += site.getsitepackages()
    except Exception:
        pass
    pkg = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    candidates.append(os.path.join(pkg, "Lib", "site-packages"))
    for root in candidates:
        if not os.path.isdir(root):
            continue
        for d in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            _add(d)
        _ct = os.path.join(root, "ctranslate2")
        if os.path.isdir(_ct):
            _add(_ct)
    return list(_DIRS)


if __name__ == "__main__":
    print(setup())
