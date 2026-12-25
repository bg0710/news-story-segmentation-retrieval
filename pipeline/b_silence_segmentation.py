"""Stage B: split each news segment at speech pauses that coincide with a visual change.

1. Audio is resampled to 16 kHz mono and run through WebRTC VAD in 30 ms frames.
   Non-speech runs of at least --silence seconds are pauses; the midpoint of each
   pause is a candidate cut.
2. A cut is accepted only if the picture changes inside the clip it closes:
   frames 1 s apart (central 20-80 % of the height, so captions are ignored)
   must differ by a mean absolute grey level above --visual-threshold.
   Otherwise the clip keeps growing to the next pause.
3. Candidate clips shorter than --min-len seconds are not cut either.

Output: segment_<i>_<j>.mp4 for news segment i, and an audio plot per input.

Usage:
    python b_silence_segmentation.py out/news_only out/clips
"""
import argparse
import os

import cv2
import librosa
import numpy as np
import webrtcvad

from common import configure_ffmpeg, mp4_files


def vad_silences(y, sr, mode, min_silence, frame_ms=30):
    vad = webrtcvad.Vad(mode)
    flen = int(sr * frame_ms / 1000)
    regions, start = [], None
    for i in range(len(y) // flen):
        pcm = (y[i * flen:(i + 1) * flen] * 32768).astype(np.int16).tobytes()
        if not vad.is_speech(pcm, sr):
            if start is None:
                start = i * frame_ms / 1000
        elif start is not None:
            end = i * frame_ms / 1000
            if end - start >= min_silence:
                regions.append((start, end))
            start = None
    return regions


def visual_change(path, start, end, threshold, step=1.0):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    prev = None
    for f in range(int(start * fps), int(end * fps), max(1, int(fps * step))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            break
        h = frame.shape[0]
        gray = cv2.cvtColor(frame[int(0.2 * h):int(0.8 * h)], cv2.COLOR_BGR2GRAY)
        if prev is not None and np.mean(cv2.absdiff(prev, gray)) > threshold:
            cap.release()
            return True
        prev = gray
    cap.release()
    return False


def plan_cuts(duration, silences, min_len, has_change):
    """Return [(start, end)] clips. has_change(start, end) -> bool."""
    bounds = [0.0] + [(s + e) / 2 for s, e in silences] + [duration]
    clips, cur = [], bounds[0]
    for b in bounds[1:]:
        if b - cur < min_len:
            continue
        if has_change(cur, b):
            clips.append((cur, b))
            cur = b
    if cur < duration:
        clips.append((cur, duration))
    return clips


def plot_audio(y, sr, silences, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(len(y)) / sr
    plt.figure(figsize=(12, 3.5))
    plt.plot(t, y, lw=0.4)
    for s, e in silences:
        plt.axvspan(s, e, color="red", alpha=0.3)
    plt.title("Audio with detected pauses (red)"); plt.xlabel("Time (s)"); plt.ylabel("Amplitude")
    plt.tight_layout(); plt.savefig(path, dpi=130); plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("in_dir"); ap.add_argument("out_dir")
    ap.add_argument("--vad-mode", type=int, default=3, help="WebRTC VAD aggressiveness 0-3 (3 = strictest speech test)")
    ap.add_argument("--silence", type=float, default=0.3, help="shortest pause that can be a cut, s (default 0.3)")
    ap.add_argument("--min-len", type=float, default=10, help="shortest clip, s (default 10)")
    ap.add_argument("--visual-threshold", type=float, default=20, help="mean grey-level change (default 20)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    configure_ffmpeg()
    from moviepy.editor import VideoFileClip

    for i, name in enumerate(mp4_files(args.in_dir)):
        path = os.path.join(args.in_dir, name)
        clip = VideoFileClip(path)
        y, sr = librosa.load(path, sr=16000, mono=True)
        sil = vad_silences(y, sr, args.vad_mode, args.silence)
        plot_audio(y, sr, sil, os.path.join(args.out_dir, f"segment_{i}_audio_plot.png"))
        cuts = plan_cuts(clip.duration, sil, args.min_len,
                         lambda s, e: visual_change(path, s, e, args.visual_threshold))
        print(f"{name}: {len(sil)} pauses -> {len(cuts)} clips")
        for j, (s, e) in enumerate(cuts):
            clip.subclip(s, e).write_videofile(os.path.join(args.out_dir, f"segment_{i}_{j}.mp4"),
                                               codec="libx264", audio_codec="aac", verbose=False, logger=None)
        clip.close()


if __name__ == "__main__":
    main()
