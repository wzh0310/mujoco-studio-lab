# -*- coding: utf-8 -*-
"""测试环境准备：离屏渲染 + 仓库内模块可导入。"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")

for path in (str(ROOT), str(ROOT / "envs")):
    if path not in sys.path:
        sys.path.insert(0, path)
