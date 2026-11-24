# Audiovisual Sound Event Localization

Sound event localization with four microphones and a 360-degree camera: for each of 13 sound classes, whether it is active and where it is on the panorama, 10 times per second. Built for the DCASE 2026 Challenge, Task 3, audiovisual track, where it took 3rd place in the ranking; its AP75 was the highest of all 15 systems in the official evaluation. Research internship at the KIST AI and Robotics Institute, Humanoid Research Center (2026).

![A 360-degree camera above a spherical microphone array, of which four microphones are used, and one map per class showing where each sound is on the panorama](docs/situation.png)

On the development test clips, mask output and reranking raised the mAP from 0.0013 to 0.021 without retraining the detector, 70 times the official baseline's 0.0003.

**Technical summary**

- **Diagnosis before changes.** The baseline detector proposes most events; its ranking and its output form are what fail.
- **Low-threshold candidates.** Up to 100 candidates per frame with scores down to 0.01, so under-confident true events stay in the list.
- **Learned reranker.** Gradient boosting on 16 features of each candidate predicts whether it matches a reference event.
- **Mask output.** Each box writes its energy map as nine points instead of a single peak; in one example the overlap with the reference field rises from 0.27 to 0.84.

## Problem and users

A robot that lives with people has to know what sound occurred and where: speech, laughter, music, a telephone or a door, often several at once. Earlier KIST work localized speech; this task maps 13 sound classes on the panorama of a 360° camera with four microphones. From audio alone the predicted energy field is close to noise, with a correlation of 0.08 to 0.10 with the reference. Stacked with the video frame, it reaches 0.44.

## Design requirements

- **Four microphones and one camera.** A tetrahedral subset of four of the 32 capsules of a spherical microphone array, and the 360° camera above it.
- **Every class, 10 times per second.** A location field on the panorama for each class, every 100 ms.
- **Fixed audio front end.** The official audio front end is used as provided.
- **Submission format.** One JSON file per clip, with every result file under the 20 MB limit.

## System architecture

![System](docs/system.png)

The dashed box is the official baseline detector, trained here on the development training clips; boxes with a solid colored outline are code in this repository, and gray boxes are inputs. The baseline turns the four microphone signals into nine acoustic maps with its frozen UpLAM front end and stacks them with the 360° video frame into a 12-channel input for a Mask R-CNN variant, which predicts a box, a class, a score and a 28 × 28 energy map for each instance.

- **Existing tools:** the [official baseline](https://github.com/iranroman/DCASE2026_Task3_SAISELD_baseline) (audio front end, detector model, scoring script), scikit-learn.
- **Developed for this project:** the detector training on the development clips, the candidate dump, the reranker and its features, and the mask output.

## Diagnosis: candidates exist, ranking and output fail

With every proposal kept, the baseline's detector localizes 71% of the events at IoU 0.25, while its mAP is 0.0003. The candidates are there; the decision rule and the output form are not right for the scorer. One threshold either admits background detections or rejects true events, and a single peak covers little of the dense reference field. So the detector keeps up to 100 candidates per frame, with scores as low as 0.01 (`ranking/dump_detections.py`), and the ranking and the output are rebuilt in later stages.

## Reranking by match probability

![Features of one candidate feed gradient boosting; ranking by match probability instead of detector score raises the mAP from 0.011 to 0.021](docs/reranker.png)

`ranking/rerank.py` computes 16 features for each candidate: the detector score, the box geometry (area, elevation, aspect ratio), co-detection counts, seven statistics of its energy map, NMS dominance and two acoustic gates. A gradient-boosting classifier, cross-fitted over clip folds so that no clip is scored by a model trained on it, predicts whether the candidate matches a reference event. That probability replaces the detector's score, and the mAP rises from 0.011 to 0.021.

## Mask output: nine points per box

![The 28 by 28 energy map of one box sampled on a 3 by 3 grid; one detection drawn by the official scoring script as the reference, as peak pixels and as the 3 by 3 mask](docs/mask.png)

The reference field is dense, so each kept box is written as a mask instead of a single peak: its 28 × 28 energy map sampled on a 3 × 3 grid inside the box, nine points with position and intensity (`ranking/write_masks.py`). Drawn by the official scoring script, the soft IoU of one detection with the reference rises from 0.27 with peak pixels to 0.84 with the mask. The 3 × 3 grid gives the overlap of a denser grid and keeps every result file under the 20 MB limit.

## Results

**Development set.** The detector is trained on the 90 development training clips and scored on the 78 development test clips with the official scoring script. The reranker is cross-fitted over three folds of the 78 test clips, so each clip is ranked by a model trained on the other folds.

| Output on the development test clips | mAP |
|---|---:|
| Official baseline | 0.0003 |
| Peak pixels, detector score | 0.0013 |
| 3 × 3 mask, detector score | 0.011 |
| 3 × 3 mask, ranked by match probability | 0.021 |

The mask output brings the largest step, and reranking doubles the result; neither step retrains the detector.

**Official evaluation.** The submission was four systems: ranking by detector score or by match probability, each with one or three boxes per frame and class. The reranker is fit on the development rooms, so the detector-score systems cover the case where it does not carry over to the rooms of the evaluation set. On the 79 evaluation clips, the submission took 3rd place in the [ranking](https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes-results) with a detector-score system, which keeps the low-threshold candidates and writes the 3 × 3 mask. Its mAP was 0.0116, and its AP75 (0.0009) was the highest of all 15 systems.

## Repository structure

| Path | Contents |
|---|---|
| `detector/train.py`, `detector/common.py` | Detector training on the development clips with the baseline recipe |
| `ranking/dump_detections.py` | Up to 100 candidates per frame with scores down to 0.01 |
| `ranking/rerank.py` | Candidate features and the cross-fitted gradient-boosting reranker |
| `ranking/write_masks.py` | Nine-point masks, one JSON file per clip |
| `docs/` | Figures |

## Setup and run

Software: Python 3 with the packages in `requirements.txt`, on top of the [official DCASE 2026 Task 3 baseline](https://github.com/iranroman/DCASE2026_Task3_SAISELD_baseline). Set `BASELINE_DIR` to the baseline repository and `DCASE_LABELS` to the development labels, and extract the 360° video frames as JPEG files into `work/frames_dev`.

```sh
python detector/train.py --freeze_mode baseline --energy_mult 1 --frames_per_epoch 0 \
    --frames_base "$PWD/work/frames_dev" --rgb_mode dropout --tag m2e   # the submission uses epoch 4
python ranking/dump_detections.py work/checkpoints/m2e_ep4.pth 78     # the 78 development test clips
python ranking/rerank.py m2e_ep4
python ranking/write_masks.py m2e_ep4                                 # one JSON file per clip
```
