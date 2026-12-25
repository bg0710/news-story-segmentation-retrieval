"""Stage C: merge clips into stories by named-entity overlap with a 5-clip look-ahead.

Phase 1: each clip is transcribed with Whisper (base.en). spaCy (en_core_web_sm)
extracts PERSON, ORG, GPE, LOC and EVENT entities as that clip's keywords.

Phase 2: clips are walked in order, building the current story and its keyword set.
  * A clip with no keywords is a hard cut. It closes the current story and is itself dropped.
  * A clip sharing any keyword with the story joins it.
  * Otherwise the story ends only if none of the next 5 clips (this one included)
    shares a keyword with it. If one does, this clip joins the story anyway, which
    bridges short off-topic shots such as a reporter's sign-off.
Stories shorter than --min-story seconds are discarded; the rest are written as story_N.mp4.

Logs: phase1_transcripts_keywords.csv and phase2_merge_logs.csv in the clip folder.

Usage:
    python c_merge_stories.py out/clips out/stories
"""
import argparse
import os

from common import configure_ffmpeg, mp4_files

ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "EVENT"}


def shares(k1, k2):
    return any(w in k2 for w in k1)


def group_clips(names, keywords, lookahead=5):
    """Pure merging rule. Returns (stories, log); stories is a list of lists of clip names."""
    stories, log = [], []
    cur, cur_kw = [], set()
    i = 0
    while i < len(names):
        name, kw = names[i], keywords.get(names[i], [])
        if not kw:                                            # hard cut
            if cur:
                stories.append(cur)
            log.append((name, "None", "None (hard cut)", True))
            cur, cur_kw = [], set()
        elif not cur:
            cur, cur_kw = [name], set(kw)
        elif shares(cur_kw, kw):
            cur.append(name)
            log.append((name, cur[-2], ", ".join(cur_kw & set(kw)), False))
            cur_kw.update(kw)
        else:
            ahead = names[i:i + lookahead]
            if any(shares(cur_kw, keywords.get(n, [])) for n in ahead):
                log.append((name, cur[-1], "", False))
                cur.append(name)
                cur_kw.update(kw)
            else:
                stories.append(cur)
                log.append((name, "None", "", True))
                cur, cur_kw = [name], set(kw)
        i += 1
    if cur:
        stories.append(cur)
    return stories, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("in_dir"); ap.add_argument("out_dir")
    ap.add_argument("--lookahead", type=int, default=5)
    ap.add_argument("--min-story", type=float, default=60, help="shortest story kept, s (default 60)")
    ap.add_argument("--whisper", default="base.en")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import pandas as pd
    import spacy
    import whisper
    from tqdm import tqdm
    configure_ffmpeg()
    from moviepy.editor import VideoFileClip, concatenate_videoclips

    model = whisper.load_model(args.whisper)
    nlp = spacy.load("en_core_web_sm")
    names = mp4_files(args.in_dir)

    keywords, rows = {}, []
    for n in tqdm(names, desc="transcribe"):
        text = model.transcribe(os.path.join(args.in_dir, n), language="en")["text"].strip()
        kw = sorted({e.text.lower() for e in nlp(text).ents if e.label_ in ENTITY_TYPES})
        keywords[n] = kw
        rows.append({"segment": n, "transcript": text, "keywords": " | ".join(kw)})
    pd.DataFrame(rows).to_csv(os.path.join(args.in_dir, "phase1_transcripts_keywords.csv"), index=False)

    stories, log = group_clips(names, keywords, args.lookahead)
    pd.DataFrame(log, columns=["segment", "matched_with", "common_keywords", "new_story_confirmed"]) \
        .to_csv(os.path.join(args.in_dir, "phase2_merge_logs.csv"), index=False)

    k = 1
    for story in stories:
        clips = [VideoFileClip(os.path.join(args.in_dir, n)) for n in story]
        clips = [c for c in clips if c.duration > 0]
        total = sum(c.duration for c in clips)
        if clips and total >= args.min_story:
            concatenate_videoclips(clips).write_videofile(
                os.path.join(args.out_dir, f"story_{k}.mp4"), codec="libx264", audio_codec="aac")
            print(f"story_{k}.mp4: {len(story)} clips, {total:.0f} s")
            k += 1
        else:
            print(f"skipped short story ({total:.0f} s): {story}")
        for c in clips:
            c.close()


if __name__ == "__main__":
    main()
