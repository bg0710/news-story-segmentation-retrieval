# Multimodal News Story Segmentation and Retrieval

Turns an hour-long recording of a TV news broadcast into a searchable library of stories. The pipeline:
1. removes the commercials;
2. splits the news at speech pauses that coincide with a change of picture;
3. merges the clips into stories by matching the named entities in their transcripts;
4. titles and summarises each story.

A small GUI then lets you search the stories by keyword and play them.

B.Tech final-year project, Electrical Engineering, Jorhat Engineering College (2024–25).

![Pipeline](docs/figures/pipeline.png)

## Stages

| Stage | Script | Method |
|---|---|---|
| A. Commercial removal | `pipeline/a_remove_commercials.py` | Vertical-edge (Sobel-x) map of every frame. Contours in the top (10–25 %) and bottom (75–90 %) bands are counted on a 10-px grid, and the most frequent box is taken as the channel's caption strip. Frames where that box has edge energy are news; news runs under 60 s are dropped. |
| B. Clip segmentation | `pipeline/b_silence_segmentation.py` | WebRTC VAD on 16 kHz audio in 30 ms frames. Every pause ≥ 0.3 s is a candidate cut, kept only if the picture changes inside the clip (mean grey-level difference > 20 between frames 1 s apart, central 60 % of the frame) and the clip is ≥ 10 s. |
| C. Story merging | `pipeline/c_merge_stories.py` | Whisper `base.en` transcript → spaCy entities (PERSON, ORG, GPE, LOC, EVENT). A clip joins the story if it shares an entity. If it doesn't, the story still continues as long as one of the next 5 clips shares one. A clip with no entities is a hard cut. Stories under 60 s are dropped. |
| D. Titling & indexing | `pipeline/d_index_stories.py` | BART (`facebook/bart-large-cnn`) summary in 500-word chunks; the filename is taken from the summary; middle-frame thumbnail; `news_index.csv`. |
| E. GUI | `pipeline/e_gui.py` | Tkinter browser: thumbnail, title and summary per story, any-word search over keywords, summary and title, and a Play button. |

<p align="center"><img src="docs/figures/textbox_presence.png" width="95%" alt="Caption-box presence over a recording"></p>

*Stage A on a full recording: the caption box is present (1) through the news and drops out during the commercial breaks.*

## Results

The system was tested on hour-long recordings of Indian national English news channels, captured with a TV tuner card.

**Commercial removal** (8 recordings, 51 news and 52 ad segments in the ground truth):

| TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 44 | 9 | 7 | 0.83 | 0.86 | 0.85 |

**Clip segmentation** (test recording 1): 7 news segments totalling 43.3 min were split into 86 clips, an average of 30 s per clip.

**Story merging** (test recording 1, 7 stories in the ground truth). 6 stories were produced, and **5 of the 6 (83.3 %)** contain a single topic. The one failure merged two stories that ran in parallel. At clip level:

| TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 74 | 10 | 7 | 0.88 | 0.91 | 0.90 |

The clip-level precision, recall and F1 above are recomputed from the TP/FP/FN counts. The table in the original thesis had arithmetic slips (it listed 88.88, 0.86 and 0.92).

**Example output.** A story about Vijay Mallya was filed as `vijay_malaya_who_owes_banks_9000_crore.mp4`, with the summary *"Vijay Malaya, who owes banks 9,000 crore rupees, was seen at an event at Silverstone in UK promoting a new Formula One car…"*. Its keywords include *kingfisher airlines, formula one, silverstone, central bureau of investigation*.

<p align="center">
  <img src="docs/figures/gui_search_poll.png" width="48%" alt="GUI search: poll">
  <img src="docs/figures/gui_search_vijay.png" width="48%" alt="GUI story list">
</p>

### What the merge log shows

Whisper spells the same name differently from clip to clip: *vijay malaya*, *vijay malia*, *vijay mahalya*, *vijay mahalaya*. Exact keyword matching still held this story together, because each clip also shared other entities (*formula one*, *kingfisher airlines*, *india*), and the 5-clip look-ahead bridged the clips that shared none. Fuzzy or embedding-based matching (for example Sentence-BERT) is the natural next step.

## Run it

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cd pipeline
python a_remove_commercials.py recording.mp4 ../out/news --plot ../out/textbox.png
python b_silence_segmentation.py ../out/news ../out/clips
python c_merge_stories.py ../out/clips ../out/stories
python d_index_stories.py ../out/stories ../out/library
python e_gui.py ../out/library
```

Every threshold has a command-line flag (`--help`). Model-free checks run with `python tests/test_pipeline.py`. They cover:
- caption-box commercial removal on a synthetic broadcast;
- the cut-planning rule;
- the merge rule, including the look-ahead bridge and the hard cut.

The broadcast recordings themselves are not included because they are copyrighted channel footage.

## Repository

```
pipeline/            the five stages (a–e) + common helpers
tests/               model-free tests (synthetic video, cut and merge rules)
docs/figures/        pipeline diagram, stage outputs, GUI screenshots
docs/News_Story_Segmentation_Technical_Report.pdf   technical report
docs/report_source/  LaTeX source
requirements.txt
```

## Credits

Bhargab Gogoi (wrote the pipeline code), with Darsana Phukan, Himasree Haloi and Pallab Sonowal.
Supervisor: Dr. Pranabjyoti Haloi, Department of Electrical Engineering, Jorhat Engineering College.

MIT License.
