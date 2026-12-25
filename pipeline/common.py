"""Shared helpers for the pipeline stages."""
import os
import re
import shutil


def natural_sort_key(s):
    """Sort 'segment_2_10.mp4' after 'segment_2_9.mp4'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def mp4_files(folder):
    return sorted([f for f in os.listdir(folder) if f.endswith(".mp4")], key=natural_sort_key)


def configure_ffmpeg():
    """Point MoviePy at the system ffmpeg if one is on PATH (e.g. Homebrew on macOS).

    Set FFMPEG_BINARY in the environment to override.
    """
    binary = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if binary:
        import moviepy.config as mpy_config
        mpy_config.change_settings({"FFMPEG_BINARY": binary})
