#!/usr/bin/env python3
"""Compatibility entrypoint for the official MuJoCo Menagerie UR5e viewer.

This compatibility wrapper delegates to ``ur5e_official_kinematics.py`` so the
visual model and kinematic truth source both come from the official MuJoCo
Menagerie asset.
"""

from __future__ import annotations

import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "01_kinematics"))

from ur5e_official_kinematics import main  # noqa: E402


if __name__ == "__main__":
    main()
