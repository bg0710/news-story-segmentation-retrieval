"""Stage D: title, summarise and index each story.

For every story_N.mp4:
  * transcribe it with Whisper (base.en); stories with fewer than 10 words are skipped;
  * summarise with BART (facebook/bart-large-cnn) in 500-word chunks, 10-60 tokens
    per chunk, keeping the first three chunk summaries;
  * name the file after the first 40 characters of the summary
    (e.g. vijay_malaya_who_owes_banks_9000_crore.mp4);
  * save the middle frame as a thumbnail (.jpg);
  * write news_index.csv with filename, summary and named-entity keywords.

The stories are copied to the output folder first, so the input is left untouched.

Usage:
    python d_index_stories.py out/stories out/library
"""
import argparse
import os
import re
import shutil

from common import configure_ffmpeg, mp4_files

ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "EVENT"}


def slugify(text):
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "_", text)


def chunks(text, max_words=500):
    w = text.split()
    return [" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("in_dir"); ap.add_argument("out_dir")
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--summariser", default="facebook/bart-large-cnn")
    args = ap.parse_args()

    import pandas as pd
    import spacy
    import whisper
    from PIL import Image
    from tqdm import tqdm
    from transformers import pipeline
    configure_ffmpeg()
    from moviepy.editor import VideoFileClip

    os.makedirs(args.out_dir, exist_ok=True)
    for n in mp4_files(args.in_dir):
        dst = os.path.join(args.out_dir, n)
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(args.in_dir, n), dst)

    asr = whisper.load_model(args.whisper)
    nlp = spacy.load("en_core_web_sm")
    summarizer = pipeline("summarization", model=args.summariser)

    records = []
    for n in tqdm(mp4_files(args.out_dir), desc="index"):
        path = os.path.join(args.out_dir, n)
        text = asr.transcribe(path, language="en")["text"].strip()
        if len(text.split()) < 10:
            continue
        keywords = sorted({e.text.lower() for e in nlp(text).ents if e.label_ in ENTITY_TYPES})
        parts = [summarizer(c, max_length=60, min_length=10, do_sample=False)[0]["summary_text"]
                 for c in chunks(text)]
        summary = " ".join(parts[:3])
        new = f"{slugify(summary[:40])}.mp4"
        new_path = os.path.join(args.out_dir, new)
        if new != n:
            os.rename(path, new_path)
        clip = VideoFileClip(new_path)
        Image.fromarray(clip.get_frame(clip.duration / 2)).save(new_path[:-4] + ".jpg")
        clip.close()
        records.append({"filename": new, "summary": summary, "keywords": ", ".join(keywords)})

    pd.DataFrame(records).to_csv(os.path.join(args.out_dir, "news_index.csv"), index=False)
    print(f"Indexed {len(records)} stories -> {os.path.join(args.out_dir, 'news_index.csv')}")


if __name__ == "__main__":
    main()
