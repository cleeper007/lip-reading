# LipScope video evaluation

The baseline is commit `4cf38e1`. Both versions used the same Auto-AVSR model and local DistilGPT2 reranker. These scores include video decoding, detection, tracking, alignment, motion filtering and transcription. All clips were evaluated silently with no supplied mouth coordinates.

## Samples

- **Talks A and B** use the [LRS3 test videos](https://www.kaggle.com/datasets/ahmedmohamed365/lrs3-trainval) with one clip per source video ID. Their 224 × 224 frames are already centered on a speaker's face. LipScope had to locate the mouth. They do not test finding people in wide scenes.
- **GRID** uses the [Sheffield GRID corpus](https://zenodo.org/records/3625687), 20 original 360 × 288 camera views each from speakers 3 and 4. The MPEG videos were converted to lossless H.264 without spatial cropping. The references come from the word alignments with silence and pause markers removed. These are scripted six-word commands with isolated letters and digits. No grammar or list of possible commands was provided to the model.

The samples are convenience subsets. They do not establish performance on arbitrary recordings. Development used separate GRID speakers 1 and 2, 11 LRS2 broadcast snippets and 20 other LRS3 talk clips. We selected the alignment adjustment on development examples. The first 80 talk clips then exposed tracking failures and two clips shorter than 20 frames. Those observations informed the second detection pass and shorter minimum. The next 60 talk clips were set apart to check the final settings. No model weights were trained. Distinct video IDs do not guarantee distinct people.

## Scoring

Every rejected or blank clip counted as a deletion of its entire reference. A lower word error rate is better. The denominator is the total reference word count. Exact means no edits. The paired CSV includes filenames, input hashes, error counts, status and updated face coverage. The hashes of transcoded GRID files can vary by FFmpeg build. The GRID clip IDs are the speaker and original filename stem.

| Set | Clips | Words | Previous WER | Updated WER | Previous exact | Updated exact | Improved | Worse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Talks A | 80 | 626 | 29.71% | 25.72% | 23 | 25 | 18 | 7 |
| Talks B | 60 | 467 | 36.19% | 30.41% | 16 | 22 | 18 | 5 |
| All talks | 140 | 1093 | 32.48% | 27.72% | 39 | 47 | 36 | 12 |
| GRID | 40 | 240 | 55.83% | 51.25% | 0 | 1 | 14 | 7 |

The 60-clip check includes one multiple-face rejection and one blank result. The changes improved the talk subset overall, but some readings became worse. The high GRID error rate makes this unsuitable for transcribing letter and number sequences reliably.
