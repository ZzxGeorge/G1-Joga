# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#

from distutils.core import setup

from setuptools import find_packages

setup(
    name="LeggedLab",
    packages=find_packages(),
    version="0.1.0",
    install_requires=[
        "IsaacLab",
        "wrapt==1.16.0",  # Isaac Sim 5.1 kernel pins this version.
        "pynput",
        "mujoco==3.3.2",
        "mujoco-python-viewer",
        "matplotlib",
        "wandb",
        "tensorboard",
    ],
)
