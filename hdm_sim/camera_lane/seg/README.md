# Walkway CNN (shadow-robust segmentation)

The colour rules (`segment_adaptive`) learn the walkway colour from the floor just ahead. They fail
when the light changes across the frame: big roof/building shadows become "off walkway" (false edges),
fully shaded paving gives no edges, sun patches and cracks give speckles, faded paint is missed.
This folder trains a small CNN that labels each pixel **0 other, 1 walkway, 2 yellow line**, with
heavy synthetic shadow / sun augmentation, and runs it in plain Rust on the Pi 5 CPU.

All data stays on this machine (`hdm_ws/data/seg_dataset`, clips with people; the labelling
server listens on 127.0.0.1 only).

| file | what |
|---|---|
| `make_dataset.py` | picks frames (~every 3.5 s) from the clips, pre-labels with the colour rules, test split = 30 s blocks (index % 4 == 3) |
| `label_server.py` + `label_tool.html` | browser tool to correct the pre-labels (brush, polygon, undo, hide overlay) |
| `model.py` | network: 24.8 k parameters, 28.6 MFLOPs at 160 × 90 input; export with BN folded to `seg_model.bin` (`SEG1`) |
| `train.py` | `--labels corrected|pre|mixed`, augmentation (shadows, sun, exposure, white balance, tilt/roll/scale) |
| `infer_np.py` | numpy inference (no PyTorch at run time), reference for the Rust port |
| `evaluate.py` | old colour rules vs CNN on the test frames: IoU, shade/sun walkway recall, false walkway; side-by-side pictures |

Rust: `hdm_core::seg_cnn` (inference) and `hdm_core::camera::Mode::Cnn` (`CameraConfig.seg_model`);
node: `camera_lane_node --ros-args -p mode:=cnn -p seg_model:=/path/seg_model.bin`.
Python: `process_video.py CLIP --mode cnn --seg-model /path/seg_model.bin`.

## Steps

```bash
# 1. correct labels (test frames are listed first; ~30-60 s per frame)
python3 label_server.py            # open http://127.0.0.1:8766/
# 2. train on your labels (your labels where done, else pre-labels: --labels mixed)
../../../.venv_cnn/bin/python train.py --labels corrected --out ../../runs/seg_cnn_1
# 3. compare with the colour rules on the held-out frames
../../../.venv_cnn/bin/python evaluate.py ../../runs/seg_cnn_1/seg_model.bin
```

## Checks done (2026-12-07)

* numpy vs PyTorch: max logit difference 6e-6, classes identical (20 frames).
* Rust `seg_cnn` vs PyTorch: classes identical on 20 frames (57 600 pixels each).
* Whole camera pipeline in `cnn` mode, Rust vs Python: identical points on 16 frames.
* Speed, one core of a Ryzen 5 5600H: CNN 7.4 ms, whole camera frame 10.5 ms (320 × 180).
  Pi 5 (Cortex-A76) not measured; expect a few times slower (ต้องตรวจสอบ on the Pi).

## Interim model (labels = the old colour rules only), 2026-12-07

`runs/seg_cnn_pre` was trained on the pre-labels alone (no human corrections), to test the chain.
Lane output on the 4 clips (`seg/compare_clips.py`, no ground truth: found share, jumps > 30 cm, wobble):

| clip | old rules found % | CNN (paint from CNN) | CNN + paint rule (`--cnn-paint both`) |
|---|---|---|---|
| IMG_0596 | 91.6 | 90.9 | 92.7 |
| IMG_0602 | 65.7 | 57.4 | 59.8 |
| IMG_0606 | 87.9 | 79.8 | 94.1 (but more jumps: 352 vs 251) |
| IMG_0607 | 87.7 | 85.9 | 87.8 |

Pictures: fewer false objects, sky / trees no longer walkway, fully shaded paving found (IMG_0596 46 s);
but the big shadow at IMG_0606 44 s is still "off walkway" (it learned that from the old labels) and the
CNN's yellow class makes blobs on sun patches. No overall gain can be claimed: it needs the corrected
labels. `--cnn-paint rule|both` exist in Python only (Rust = `cnn`).

## Faster labelling: new-model pre-labels + review notes (2026-12-07)

1. `train.py --labels mixed --repeat-corrected 6` (your frames count 6x, the rest from the old labels)
2. `make_prelabels_v2.py MODEL.bin` → `prelabels_v2/` for frames not yet corrected (CNN, sky forced
   "other", yellow only on straight floor lines). `prelabels/` (the old-model baseline) is untouched.
3. Claude reviews them and writes `data/seg_dataset/notes.json` (`{stem: {ok, note}}`); the tool shows
   ○ = probably right (check, save) and ⚠ = needs fixing, with the note. Restart `label_server.py` after
   step 2 the first time (it picks `prelabels_v2` at start).
Repeat 1–2 after each batch of corrections: the remaining pre-labels get better each round.
First round (19 corrected frames, all train ones from IMG_0596): 78 of 137 marked ○, 59 ⚠ — mostly
IMG_0606 (bright far concrete, building shadows and the pusher's shadow still "other").

## All labels + external data (SANPO), 2026-12-08

All 156 frames corrected. External data: SANPO (Google Research, CC BY 4.0), `fetch_sanpo.py` -> 583
human-annotated chest-camera frames from 80 sessions whose lower middle is >= 60% walkable,
in `hdm_ws/data/external/sanpo` (203 MB, local). Labels: walkable (sidewalk, crosswalk, paved trail,
other walkable) = 1, unlabelled = ignore, else 0. SANPO has no yellow line, so `train.py --ext`
uses a partial-label loss there: walkable pixel -> -log(p_walk + p_line), other -> -log p_other,
weight `--ext-weight` 0.5; our frames x6. Test set = our 28 frames only.

| model | IoU walk | IoU line | pix acc | shade rec | sun rec | false walk |
|---|---|---|---|---|---|---|
| old colour rules | 80.3 | 26.1 | 88.4 | 51.1 | 88.7 | 7.4 |
| `seg_cnn_round2` (part labels) | 85.8 | 48.5 | 91.8 | 70.8 | 91.4 | 5.0 |
| **`seg_cnn_full`** (all 156) | 88.8 | 49.0 | 93.2 | 78.2 | 95.5 | 6.5 |
| `seg_cnn_sanpo` (ours + SANPO) | 89.6 | 46.1 | 93.6 | 79.6 | 96.3 | 6.3 |
| `seg_cnn_sanpo_ft` (SANPO model, 50 ep. ours only, `--init`) | 89.4 | 47.9 | 93.6 | 76.8 | 95.9 | 6.0 |

Our full labels gave the big gain; SANPO changes are 1-3 points either way on 28 test frames (not
conclusive; line IoU drops). Kept `seg_cnn_full`. Yellow arrows labelled as yellow line is correct
(they are paint); the lane fitter is what must ignore them (see ../README.md, hybrid section).
Paint blobs wider than `paint_max_width` (0.35 m on the ground) are dropped (sun patches).

