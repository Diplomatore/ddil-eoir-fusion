# RGB–Thermal Object Detection under DDIL Communication: Modality Dropout and the Zero-Padding Pitfall

**English** | [Türkçe](README.tr.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_dark.svg">
  <img alt="Left: ModDrop raises the DDIL loss average over the baseline in YOLOv8n and CFT on four test sets (+9.0/+8.3 segment-disjoint, +13.3/+11.4 full test, +10.0/+28.4 LLVIP, +12.5/+13.8 FLIR mAP50). Right: with zero-filled gaps ModDrop trails late fusion (−3.5) and BlockDrop (−11.5); with realistic concealment it leads late fusion (+4.7) and ties BlockDrop." src="assets/hero_light.svg">
</picture>

## Key findings
1. **Training with one camera randomly switched off makes the detector much harder to break.** We call this ModDrop:
   during training, one of the two cameras is blanked now and then, so the network learns to keep working when a camera
   really drops out. It helped both detectors we tried (the small YOLOv8n and the larger CFT), on the held-out M3FD test
   set and on two datasets the models never saw (LLVIP, FLIR). The model stays the same size and runs just as fast.
2. **How you simulate the loss decides which method looks best.** Most robustness tests fill the missing parts of an
   image with black. In that setting, a simple late-fusion baseline and a block-masking augmentation (BlockDrop) both
   seem to beat ModDrop. Fill the same gaps the way a real receiver would, by copying from a neighbouring frame or by
   decoding an actual H.264 stream, and the picture flips: ModDrop comes out ahead or level. We saw this first on the
   validation set and then again on the test set.
3. **The gain survives a real codec.** Roughly 58 % of ModDrop's advantage under partial loss remains when the frames go
   through a real H.264 decoder. Our takeaway: test link-loss robustness with realistic concealment, not with black stripes.

> `<PAPER_CITATION — authors, title, journal, year, DOI (to be filled after acceptance)>`

## Results

**ModDrop − baseline, DDIL loss average (Δ mAP50, mean of 3 seeds, all 3/3 seeds positive)**

| Architecture | M3FD test, segment-disjoint (456 frames) | M3FD test, full (831) | LLVIP | FLIR |
|---|---|---|---|---|
| YOLOv8n mid-fusion | **+9.01** (p .0012) | +13.34 (Holm p .0009) | +9.96 (Holm p .027) | +12.49 (Holm p .001) |
| CFT | **+8.34** (p .0043) | +11.38 (Holm p .0024) | +28.35 (Holm p .001) | +13.84 (Holm p .0008) |

Segment-disjoint = test frames that share no recording segment with training (pre-registered primary subset; seed-paired
t-test). Holm p: pre-registered families T1 (M3FD) and T2 (LLVIP/FLIR).

**Packet loss: how the gap filling changes each comparison (M3FD full test, Δ mAP50)**

| Gap filling | ModDrop − baseline | ModDrop − late fusion | BlockDrop − ModDrop |
|---|---|---|---|
| zero (black) | +7.94 | −3.47 | **+11.53** |
| gray | +6.44 | −1.06 | −0.15 |
| previous row | +4.09 | +0.28 | −0.03 |
| temporal copy | +3.13 | **+4.71** | — |
| real H.264 codec | +4.63 | — | −1.39 (1 seed) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder_dark.svg">
  <img alt="Packet-loss mAP50 per gap filling: ModDrop ranks 3rd of 4 under zero fill and 1st under previous-row and temporal-copy fill; with a real H.264 codec ModDrop 42.2, BlockDrop 40.6 (1 seed), baseline 37.6." src="assets/ladder_light.svg">
</picture>

Late-fusion columns come from the shared prediction pipeline (block bootstrap); the codec row from a separate run
(H.264 QP 23, FFmpeg concealment). Full tables: `results/tahlil-K5.md`; every plotted number with its JSON key:
`assets/data/figure_values.csv`.

## Pipeline

```mermaid
flowchart LR
  A["RGB + thermal<br/>frame pair"] --> B{"DDIL loss"}
  B -->|"whole camera"| C["blackout<br/>(RGB or IR)"]
  B -->|"packet / slice"| D["lost slices<br/>30 % · 50 %"]
  D --> E["gap filling<br/>zero · gray · previous row ·<br/>temporal copy · real H.264"]
  C --> F["fusion detector<br/>YOLOv8n / CFT<br/>± ModDrop"]
  E --> F
  F --> G["mAP50"]
```

## Protocol
- **Replicate first.** Baselines were reproduced against literature values before any variant (`results/replikasyon.md`).
- **Pre-registered.** Each manipulation was a hypothesis card with one changed factor, expected effect and kill rule,
  written before its run (`hypotheses/H*.md`); rejected cards are kept.
- **Locked test.** Selection on validation only; the test set was opened once in K5 (`runs_meta/**/test_kilitli.json`).
- **Statistics.** 3 seeds, seed-paired tests, block-bootstrap CIs, Holm correction (`results/analysis/k5_tahlil.json`).
- **Staged runs.** smoke → pre-flight → full, each checked against an expectation file (`queues/*.beklenti.json`).

Limitations: one codec setting, n = 3 seeds, synthetic packet loss, M3FD segment overlap, CFT replication gap
(`results/karar.md`).

## Repository layout
| Path | Content |
|---|---|
| `scripts/` | data preparation, DDIL/degradation generator (`bozulma.py`), competitor bridges, evaluator, K5 analysis |
| `variants/` | one folder per hypothesis; competitor code is never edited |
| `hypotheses/` | pre-registered hypothesis cards H01–H16 |
| `queues/` | run queues (`*.jsonl`) and expectation files |
| `runs_meta/` | per-run metadata (metrics, stamps, configs); no predictions or weights |
| `results/` | leaderboards, analyses, K5 decision (`karar.md`) |
| `assets/` | README figures and their generator (`assets/scripts/make_figures.py`) |
| `colab/`, `env/`, `tools/` | L4 notebooks, pinned environments, run wrapper / queue runner / checkers |
| `baselines/`, `data/` | competitor setup and patches; data manifest, splits, leakage reports (no images) |
| `logbook/`, `notes/` | experiment log and notes (Turkish) |

Folder and document names are in English. Most working documents and the Python file names are in Turkish. Record files (run stamps, queues, result JSON) keep the original Turkish paths; `PATH_MAP.json` maps them to the current names. `PROVENANCE.json` lists, for every file, its original SHA-256 in the experiment workspace and its SHA-256 here; run records are byte-identical or differ only by path placeholders. Check with `python tools/verify_provenance.py`.

## Reproduction
1. Environment: `env/SETUP.md` (Python 3.11, torch 2.5.1+cu121).
2. Competitors: `bash baselines/fetch.sh`, weights as in `baselines/SETUP.md`.
3. Data: download M3FD, LLVIP, FLIR-aligned from official sources; prepare with `scripts/veri_hazirla.py`,
   `scripts/ood_hazirla.py`; check against `data/data_manifest.md`.
4. Runs: `python tools/kuyruk.py kos <queue> --kademeli`.
5. Figures: `python assets/scripts/make_figures.py` (matplotlib; reads only `results/analysis/k5_tahlil.json`).

## Data and licences
Datasets are not redistributed and no dataset images are shown here. M3FD: no explicit data licence (cite Liu et al.,
CVPR 2022). LLVIP: non-commercial academic use, citation required. FLIR-aligned: see its terms. DAMSDet split lists:
Apache-2.0. Competitor code: CFT and YOLOv11-RGBT (AGPL-3.0), DAMSDet (Apache-2.0), fetched at pinned commits.
Personal paths were replaced by placeholders (`<WS>`, `<DRIVE_KOK>`); see `SANITIZATION_CHANGES.json`. No numbers were changed.

## Contact
Kürşat Küçükay (corresponding author), OSTİM Technical University.
