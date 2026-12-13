"""Small helpers so the same scripts run on macOS and Linux.

auto_device(): "0" (NVIDIA CUDA) -> "mps" (Apple GPU) -> "cpu".
setup_gl():    on Linux without a display, render MuJoCo offscreen with EGL
               (set MUJOCO_GL=osmesa yourself if there is no GPU/EGL).
"""

import os
import platform

IS_MAC = platform.system() == "Darwin"
IS_LINUX = platform.system() == "Linux"
IS_APPLE_SILICON = IS_MAC and platform.machine() == "arm64"


def auto_device(requested=None):
    if requested not in (None, "", "auto"):
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def has_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def setup_gl(offscreen_video=False):
    """Call before mujoco is imported. Leaves an existing MUJOCO_GL alone."""
    if not IS_LINUX or "MUJOCO_GL" in os.environ:
        return os.environ.get("MUJOCO_GL")
    if offscreen_video or not has_display():
        os.environ["MUJOCO_GL"] = "egl"
    return os.environ.get("MUJOCO_GL")
