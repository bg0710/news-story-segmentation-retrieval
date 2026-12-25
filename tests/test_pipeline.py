"""Checks that run without the ASR/NLP models: python -m pytest tests  (or python tests/test_pipeline.py)."""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from a_remove_commercials import find_dominant_box, presence_track, runs_of_ones  # noqa: E402
from b_silence_segmentation import plan_cuts  # noqa: E402
from c_merge_stories import group_clips  # noqa: E402


def make_broadcast(path, fps=5, w=640, h=360):
    """News (caption strip at the bottom) 0-60 s, commercial 60-100 s, news 100-160 s."""
    rng = np.random.default_rng(0)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(160 * fps):
        t = k / fps
        news = not (60 <= t < 100)
        frame = np.full((h, w, 3), 60 + int(40 * np.sin(t)), np.uint8)
        frame[60:240] = rng.integers(0, 40, (180, w, 3), dtype=np.uint8) + 80   # moving "studio" content
        if news:
            y0, y1 = int(0.78 * h), int(0.88 * h)
            frame[y0:y1, 40:600] = 230
            for x in range(50, 590, 5):                                         # glyph-like strokes
                frame[y0 + 6:y1 - 6, x:x + 2] = 20
        vw.write(frame)
    vw.release()
    return fps


def test_commercial_removal():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "broadcast.mp4")
        fps = make_broadcast(path)
        box, _ = find_dominant_box(path)
        assert box is not None and box[1] >= int(0.75 * 360) - 10, box
        track, fps_read = presence_track(path, box, 3000)
        runs = [(s / fps_read, e / fps_read) for s, e in runs_of_ones(track)]
        long_runs = [r for r in runs if r[1] - r[0] >= 30]
        assert len(long_runs) == 2, runs
        assert abs(long_runs[0][1] - 60) < 1 and abs(long_runs[1][0] - 100) < 1, long_runs


def test_plan_cuts_needs_visual_change():
    silences = [(9.8, 10.2), (19.8, 20.2), (29.8, 30.2)]
    # visual change only in the clip that ends at 20 s -> one cut at 20 s
    clips = plan_cuts(40.0, silences, 5, lambda s, e: s < 20 <= e + 1e-9 and e >= 20)
    assert clips == [(0.0, 20.0), (20.0, 40.0)], clips


def test_merge_rule():
    names = [f"s{i}.mp4" for i in range(9)]
    kw = {
        "s0.mp4": ["vijay mallya"], "s1.mp4": ["kingfisher", "vijay mallya"],
        "s2.mp4": ["mumbai"],            # no overlap, but s3 links back -> bridged
        "s3.mp4": ["kingfisher"],
        "s4.mp4": [],                    # hard cut
        "s5.mp4": ["virat kohli"], "s6.mp4": ["pune", "virat kohli"],
        "s7.mp4": ["bihar"], "s8.mp4": ["patna"],   # no overlap in look-ahead -> new story
    }
    stories, _ = group_clips(names, kw)
    assert stories == [["s0.mp4", "s1.mp4", "s2.mp4", "s3.mp4"], ["s5.mp4", "s6.mp4"],
                       ["s7.mp4"], ["s8.mp4"]], stories


if __name__ == "__main__":
    for f in (test_commercial_removal, test_plan_cuts_needs_visual_change, test_merge_rule):
        f()
        print("PASS", f.__name__)
