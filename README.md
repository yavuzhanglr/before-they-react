# Before They React

**Multimodal Forecasting of NPC Movement and Dialogue in Gameplay**  
Yavuzhan Güler · Computer Engineering · Akdeniz University

Can the soundtrack help predict how a character will react? This repository reproduces the paper's experiments from frozen inputs. It includes training code, labels, features, fold checkpoints and reference scores. The desktop demo includes short gameplay excerpts. The verification and training commands run on CPU without fetching footage, pretrained weights or data after package installation.

## Run the desktop demo on Windows

1. Select **Code → Download ZIP** on GitHub. Extract the outer ZIP completely to a short local path. Leave the archives in `media/` and `reference/` intact.
2. Install [64-bit Python 3.12](https://www.python.org/downloads/windows/) with pip, Tcl/Tk and the Python launcher. Double-click **START.bat**. The first launch needs internet for Python packages and the 346 MB frozen VideoMAE encoder. Keep the console open. The script checks the media and checkpoint archives and restores them under `demo/`.
3. In the main window click **NPC motion**, select target **16**, and click **Play observation → Predict → Reveal 2 seconds**. Compare the four probability columns and open **Pilot results** for aggregate scores. For dialogue, use the original window and **Dialogue results**. Use normal playback speed for sound.
4. On subsequent launches use **START.bat** again. No separate dataset download or training is required.

The selected movement point sets a crop for 16 frames in the first three seconds. The GRU and Transformer heads score the clip using the frozen encoder and the matching sound track. Reference labels are for grading. Dialogue uses a separate action cutoff and separate weights. Its compressed excerpts can produce slightly different probabilities from the original recording. Reproduction below uses the original experiment features.

The 100 MP4 movement excerpts, paired WAVs and 8 MP4 dialogue excerpts are trimmed and resized from the OpenMOSS recording identified below. Source timestamps appear in the data manifests and dialogue annotations. The original full recording is excluded. The demo uses a separate copy of the runtime modules so it can load clips directly. The research commands do not require the app.

## Windows · Double-click to reproduce the paper

1. Install [64-bit Python 3.12 for Windows](https://www.python.org/downloads/windows/) with pip and the Python launcher if you do not already have it.
2. On GitHub select **Code → Download ZIP**. Extract the entire ZIP to a writable folder such as `C:\NPC`. Leave the two archives inside `reference` zipped.
3. Double-click **reproduce.bat** next to this README. The first run needs internet to install packages. No administrator access, GPU, gameplay files or separate model download is required.
4. Leave the window open until it prints **SUCCESS** or an error. Training takes several minutes and can go quiet between folds. The window waits for a keypress when done.

Each double-click creates or reuses a local Python environment, checks dependencies and runs the full training command `python reproduce.py --train`. It trains new models from the supplied features, generates the figures, runs 13 tests and compares the results with the archived scores. The frozen VideoMAE encoder is not retrained. To open the desktop video player, double-click START.bat.

**Where to look:** Open the newest `runs\train-...` folder. The console prints its exact path. The two charts are `results\movement.png` and `results\dialogue.png`. Each run has its own folder.

**Troubleshooting:** If setup fails, read the first error in the window. Check Python 3.12, internet access and write permission. For an incompatible local environment, extract a fresh copy. If the comparison reports a difference, keep the output directory for inspection.

### Optional PowerShell commands

For manual setup and verification of the existing checkpoints without retraining, open PowerShell beside this README and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

For the same full training run as the batch file, use

```powershell
.\.venv\Scripts\python.exe reproduce.py --train
```

## Run on Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
.venv/bin/python reproduce.py --train
```

## What runs

- **Verification** unpacks the archived weights locally and runs 13 tests. These check dataset alignment, fold membership, training statistics, isolation of input branches, predictions from the saved heads, confusion matrices and scores. It regenerates the figures from archived reports. It does not train. Keep both ZIPs under `reference/` intact.
- **Training** fits new models on the supplied features using seed 17. It runs the original, corrected and speech-screened dialogue experiments and both movement analyses. It never initializes from the archived checkpoints. It runs the tests on the new results, then compares the confusion matrices, movement predictions, accuracy, macro F1 and delay MAE to the reference. This can take several minutes. A mismatch is reported and the new files are kept. Floating-point differences are possible across CPU and library versions.
- **Output** goes into a new timestamped directory under `runs/`. Look there for `benchmark.json` (movement), `folds/` (movement weights), `results/without_disputed.json`, `results/part_breakdown.csv`, and `results/{reply,audited,strict}/` (metrics, predictions and dialogue weights). The two PNG charts are under `results/`. The training run leaves archived results untouched.

## Main results

Pooled out-of-fold macro F1, rounded to three decimals. The same splits are used for all models in each row.

| Experiment | N | Majority | Video GRU | Audio GRU | Fusion GRU | Fusion Transformer |
|---|---:|---:|---:|---:|---:|---:|
| Movement, exclude overlapping clips | 105 | .014 | .434 | .369 | .436 | .425 |
| Movement, exclude recording part | 105 | .097 | .363 | .443 | .364 | .387 |
| Dialogue, original | 228 | .466 | .649 | .589 | .620 | — |
| Dialogue, corrected | 228 | .465 | .616 | .588 | .616 | — |
| Dialogue, speech screen | 134 | .481 | .518 | .574 | .592 | — |

Fusion's small movement advantage over video disappears when holding out a recording part. The strict dialogue model detected just 2 of 10 responses and made 5 false alarms. Its timing MAE was 0.549 seconds compared with 0.559 for the training median. The speech filter changes the population and cannot identify speakers.

### Movement

`benchmark.py` reads 105 marked targets in 100 five-second clips from 11 parts. Three seconds are observed and the following two define Approach, Ignore, Look or Retreat. Five clips have two targets. Training excludes all targets in the test clip and clips in the same part within the specified gap (5, 15 or 30 seconds). Key 9999 holds out the entire part. Ignore and Look tie overall, so removing the test clip often tips the training majority away from the true label. Targets 08 and 16 were revised after viewing predictions. The sensitivity analysis excludes both during fitting and evaluation.

`npc_visual.npy` stores 8 × 768 frozen VideoMAE features per target. `data/motion.npz` contains 8 × 80 log-mel features, 384 optical-flow features and target identifiers. The training code fits logistic baselines, three GRUs and a Transformer. Full-data fits are excluded from evaluation.

### Dialogue

`data/encounters.csv` and `data/features.npz` contain labels, synchronized video and audio features and frame timestamps. Each fold holds out one of six recording parts. The three-second observation ends 0.2 seconds after a controller action. A new protest or warning subtitle 0.3 to 3.2 seconds after that action counts as a response. `corrected.py` revises P029-45. `strict.py` excludes 29 earlier-subtitle cases and 65 uncertain cases using `data/speech.csv`. The neural heads predict class and delay. The pretrained video encoder stays frozen.

## Sources and boundaries

[OpenMOSS-Team/GTAVI-preview](https://huggingface.co/datasets/OpenMOSS-Team/GTAVI-preview/tree/c2997d4801ae6183cd04332cc95a44660f693b6a), recording obs-001, captured by the ZETA game agent. The source dataset license is included as Dataset-License.txt. Original game assets belong to their respective owners. Movement timestamps and URLs are in `data/motion_sources.csv`. Dialogue URLs and source checksums are in `data/encounters.csv` and `data/sources.json`. AI assistance was used for code, sample selection, annotation, analysis and writing. Labels remain provisional without independent verification. These are selected scenes from one recording. The study does not establish generalization to new locations, player intent or game defects.

### Optional extraction details

Reproducing the paper's model comparisons starts at the feature level. No extraction step is needed. For inspection, `btr/media.py` identifies the exact [VideoMAE checkpoint](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/tree/488eb9a0565f257b32866000305c8178965eb9f6) and implements frame sampling and log-mel extraction. `extract_features.py` implements the fixed movement crop and full-scene dialogue extraction. `cache_motion.py` recomputes sound and optical flow from the original paired MP4/WAV excerpts in a local npc folder. `speech_audit.py` documents the optional Silero VAD screen and subtitle strip sampling. These utilities require separate footage and extra packages. The full source recordings, pretrained encoder and VAD weights are excluded. The paired movement excerpts are in demo/npc after setup. Re-encoding source clips or using another decoder can change pixel-derived features.

The movement flow inputs were regenerated with PyAV 18.0.0. PyAV 16.0.1 gave 23 instead of 24 correct flow-baseline predictions at the five-second gap. Both reproduction commands use the included PyAV 18 features. See `requirements-extraction.txt` for optional packages.
