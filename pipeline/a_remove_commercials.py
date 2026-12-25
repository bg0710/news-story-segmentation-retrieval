"""Stage A: remove commercials using the channel's dominant text box.

News segments carry a persistent caption band (headline strip / ticker) in the
top or bottom part of the frame; commercials usually do not.

Pass 1: vertical-edge map (Sobel x) of every frame; contours in the top band
(10-25 % of height) and bottom band (75-90 %) give candidate boxes. Boxes are
quantised to a 10-pixel grid and counted; the most frequent one is the
channel's dominant text box.

Pass 2: for every frame, the edge energy inside that box decides
"text box present". Runs of present frames are news; runs shorter than
--min-news seconds are dropped. Each news run is saved as newscut_NNN.mp4.

Usage:
    python a_remove_commercials.py recording.mp4 out/news_only --plot out/textbox.png
"""
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np


def detect_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    abs_edges = np.uint8(np.absolute(edges))
    blur = cv2.GaussianBlur(abs_edges, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 50, 255, cv2.THRESH_BINARY)
    return thresh


def candidate_text_boxes(edge_img, h, min_area=500):
    boxes = []
    for y0, y1 in ((0.10, 0.25), (0.75, 0.90)):
        off = int(h * y0)
        roi = edge_img[off:int(h * y1), :]
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, hh = cv2.boundingRect(cnt)
            if w * hh > min_area:
                boxes.append((x, y + off, w, hh))
    return boxes


def find_dominant_box(video_path):
    cap = cv2.VideoCapture(video_path)
    counts = defaultdict(int)
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        edge = detect_edges(frame)
        for x, y, w, h in candidate_text_boxes(edge, edge.shape[0]):
            counts[(x // 10, y // 10, w // 10, h // 10)] += 1
        n += 1
        if n % 500 == 0:
            print(f"  pass 1: {n} frames")
    cap.release()
    if not counts:
        return None, 0
    key = max(counts, key=counts.get)
    return tuple(k * 10 for k in key), counts[key]


def presence_track(video_path, box, text_threshold):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    x0, y0, w0, h0 = box
    present = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        roi = detect_edges(frame)[y0:y0 + h0, x0:x0 + w0]
        present.append(1 if np.sum(roi) > text_threshold else 0)
    cap.release()
    return present, fps


def runs_of_ones(track):
    segs, start = [], None
    for i, v in enumerate(track):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(track)))
    return segs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out_dir")
    ap.add_argument("--text-threshold", type=float, default=3000,
                    help="edge energy inside the box that counts as 'present' (default 3000)")
    ap.add_argument("--min-news", type=float, default=60, help="shortest news run kept, seconds (default 60)")
    ap.add_argument("--plot", help="save the presence track as a PNG")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Pass 1: finding the dominant text box")
    box, hits = find_dominant_box(args.video)
    if box is None:
        raise SystemExit("No text boxes found in any frame.")
    print(f"  dominant box (x, y, w, h) = {box}, seen in {hits} frames")

    print("Pass 2: tracking its presence")
    track, fps = presence_track(args.video, box, args.text_threshold)
    segments = runs_of_ones(track)

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = np.arange(len(track)) / fps
        plt.figure(figsize=(14, 3))
        plt.plot(t / 60, track, color="mediumseagreen", lw=0.8)
        plt.yticks([0, 1], ["absent", "present"]); plt.xlabel("Time (min)")
        plt.title("Dominant text box presence"); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(args.plot, dpi=150)

    from common import configure_ffmpeg
    configure_ffmpeg()
    from moviepy.editor import VideoFileClip
    video = VideoFileClip(args.video)
    kept = 0
    for idx, (s, e) in enumerate(segments, 1):
        t0, t1 = s / fps, e / fps
        if t1 - t0 < args.min_news:
            continue
        out = os.path.join(args.out_dir, f"newscut_{idx:03d}.mp4")
        print(f"  news {t0:8.1f}-{t1:8.1f} s -> {os.path.basename(out)}")
        video.subclip(t0, t1).write_videofile(out, codec="libx264", audio_codec="aac", verbose=False, logger=None)
        kept += 1
    video.close()
    print(f"{kept} news segments saved to {args.out_dir} ({len(segments) - kept} short runs dropped)")


if __name__ == "__main__":
    main()
