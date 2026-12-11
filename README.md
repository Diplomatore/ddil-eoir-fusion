# RGB–Thermal Object Detection under DDIL Communication: Modality Dropout and the Zero-Padding Pitfall

**English** | [Türkçe](README.tr.md)

This repository holds the code, pre-registered hypothesis cards, run queues, run metadata and frozen result
files of the study below. Data, model weights and the competitors' code are **not** included.

> `<PAPER_CITATION — authors, title, journal, year, DOI (to be filled after acceptance)>`

## Summary
Fusion detectors that combine an RGB and a thermal (IR) camera are usually trained and evaluated on complete
frame pairs. Under DDIL (Denied, Disrupted, Intermittent, Limited) links, one stream may be lost entirely or
arrive with missing slices. We ask how a fusion detector should be trained for such links, and how such losses
should be simulated when it is evaluated.

- **Finding 1, modality dropout helps.** Randomly switching off one camera during training (ModDrop) improves
  the DDIL loss average over the baseline in two architectures (dual-stream YOLOv8n mid-fusion and CFT):
  **+9.0 / +8.3 mAP50** on the segment-disjoint M3FD test subset (full test +13.3 / +11.4; Holm-adjusted
  p = .0009 / .0024). The gain holds in 4/4 comparisons on two out-of-distribution sets (LLVIP, FLIR) and
  ~58 % of it survives real H.264 slice loss. Parameters and latency are unchanged.
- **Finding 2, zero padding misleads.** When lost image regions are filled with black (zero) pixels, a
  training-free late-fusion baseline appears ahead and a block-dropout augmentation appears best. With
  realistic concealment (temporal copy, a real decoder) the ranking reverses: ModDrop beats or ties late fusion.
  The ranking error was reproduced separately on validation and test.

Scope: the contribution is a verified training recipe plus an evaluation protocol, not a new architecture.
Limitations: one codec setting (QP 23, FFmpeg concealment), n = 3 seeds, synthetic packet loss, M3FD segment
overlap, and a CFT replication gap (see `sonuclar/karar.md`).

## Experimental protocol
- **Replicate first, then improve.** Baselines were reproduced against literature values before any variant
  was run (`sonuclar/replikasyon.md`, `rakip/TESHIS-kalib-2026-12-06.md`).
- **Pre-registration.** Every manipulation was written as a hypothesis card before its run
  (`hipotezler/H*.md`): the single changed factor, mechanism, expected direction and size, and a kill rule.
  Rejected hypotheses are kept.
- **Locked test set.** All selection used validation only. The test set was opened once in K5 under an
  explicit lock (`DDIL_TEST_KILIDI=ACIK`; results in `runs_meta/**/test_kilitli.json`).
- **Seeds and statistics.** ≥3 seeds, seed-paired comparisons, block bootstrap CIs, Holm correction for the
  pre-registered family (`sonuclar/tahlil-K5.md`, `sonuclar/analiz/k5_tahlil.json`).
- **Staged runs.** Every queue ran smoke → pre-flight → full, with an expectation file written before the
  run and checked automatically after each stage (`kuyruk/*.beklenti.json`, `tools/beklenti_kontrol.py`).

## Repository layout
| Path | Content |
|---|---|
| `scripts/` | data preparation, DDIL/degradation generator (`bozulma.py`, `BOZULMA.md`), competitor bridges, evaluator, K5 analysis |
| `varyantlar/` | variants (one folder per hypothesis); competitor code is never edited |
| `hipotezler/` | pre-registered hypothesis cards H01–H16, pruning and priority notes |
| `kuyruk/` | run queues (`*.jsonl`) and expectation files (`*.beklenti.json`) |
| `runs_meta/` | per-run metadata (metrics.json, stamps, configs); predictions and weights excluded |
| `sonuclar/` | leaderboards, per-round analyses, K5 decision (`karar.md`), figures' source data |
| `colab/` | Colab notebooks and the package builder used on NVIDIA L4 |
| `rakip/` | competitor setup notes, compatibility patches (`YAMALAR.md`), fetch script (`getir.sh`) |
| `data/` | data manifest, splits, integrity/leakage reports (no images) |
| `env/` | pinned environments (`requirements*.lock`, measured hardware) |
| `tools/` | run wrapper with heartbeat, queue runner, expectation checker, leaderboard, replication gate |
| `gunluk/`, `notlar/`, `orkestrasyon_durumu.md` | experiment log, literature anchor, chronological work log (Turkish) |

Most working documents are in Turkish; code identifiers and this README are in English.

## Reproduction
1. Environment: `env/KURULUM.md` (Python 3.11, torch 2.5.1+cu121; Colab L4 lock files in `env/`).
2. Competitors: `bash rakip/getir.sh`, then weights as described in `rakip/KURULUM.md`.
3. Data: download M3FD, LLVIP and FLIR-aligned from their official sources and prepare them with
   `scripts/veri_hazirla.py` and `scripts/ood_hazirla.py`; check against `data/data_manifest.md`.
4. Runs: queues in `kuyruk/` are executed with `python tools/kuyruk.py kos <queue> --kademeli`.

## Data and licences
Datasets are not redistributed. M3FD: no explicit data licence (cite Liu et al., CVPR 2022). LLVIP:
non-commercial academic use, citation required. FLIR-aligned: see its terms. DAMSDet split lists: Apache-2.0.
Competitor code: CFT and YOLOv11-RGBT (AGPL-3.0), DAMSDet (Apache-2.0), fetched at pinned commits.

Path placeholders such as `<WS>` (repository root) and `<DRIVE_KOK>` replace personal absolute paths; the
changed files and their before/after SHA-256 are listed in `HIJYEN_DEGISIKLIKLERI.json`. No numbers were changed.

## Contact
Kürşat Küçükay (corresponding author), OSTİM Technical University.
