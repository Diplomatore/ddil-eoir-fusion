# Leaderboard — metrik `val_map50_paket_ort` (yüksek iyi), baseline `yolov8_dual_md`

| # | varyant | n seed | ort ± std | min / max | Δ vs baseline | p (eşleştirilmiş) | durum |
|---|---|---|---|---|---|---|---|
| 1 | yolov8_dual_md_dilim | 3 | 31 ± 0.629 | 30.45 / 31.68 | +9.371 | p=0.00422 (n=3) | OK |
| 2 | h09b_duman_yerel_K0 | 1 | 30.3 ± 0 | 30.3 / 30.3 | +8.671 | p=— (n=1) | YETERSİZ SEED (<3) |
| 3 | h09b_h01_K0 | 3 | 27.24 ± 1.01 | 26.36 / 28.35 | +5.618 | p=0.00699 (n=3) | OK |
| 4 | yolov8_dual_rgbcoco_md | 3 | 26.53 ± 0.882 | 25.51 / 27.06 | +4.904 | p=0.0189 (n=3) | OK |
| 5 | cft_ft20_md | 3 | 26.27 ± 1.06 | 25.52 / 27.48 | +4.648 | p=0.0254 (n=3) | OK |
| 6 | h09_kapi_C4 | 3 | 25.79 ± 1.63 | 24.53 / 27.63 | +4.168 | p=0.0899 (n=3) | OK |
| 7 | h09_kapi_C3 | 3 | 21.98 ± 2.26 | 19.51 / 23.93 | +0.3573 | p=0.853 (n=3) | OK |
| 8 | h09_h01_ref | 3 | 21.63 ± 0.705 | 20.89 / 22.3 | +0.004959 | p=0.0391 (n=3) | OK |
| 9 | h09b_h01_noop | 3 | 21.63 ± 0.705 | 20.89 / 22.3 | +0.004959 | p=0.0391 (n=3) | OK |
| 10 | yolov8_dual_md | 3 | 21.62 ± 0.706 | 20.89 / 22.3 | +0 | p=— (n=3) | BASELINE |
| 11 | cft_ft20 | 3 | 21.58 ± 1.77 | 20.37 / 23.61 | -0.04494 | p=0.971 (n=3) | OK |
| 12 | h09_kapi_C1 | 3 | 21.22 ± 2.25 | 18.86 / 23.34 | -0.4088 | p=0.833 (n=3) | OK |
| 13 | h09_kapi_C2 | 3 | 20.84 ± 1.4 | 19.23 / 21.71 | -0.7808 | p=0.57 (n=3) | OK |
| 14 | yolov8_dual_kapi | 3 | 20.76 ± 2.25 | 18.18 / 22.35 | -0.8671 | p=0.656 (n=3) | OK |
| 15 | h09_kapi_C0 | 3 | 20.76 ± 2.25 | 18.18 / 22.35 | -0.8678 | p=0.656 (n=3) | OK |
| 16 | h09_duman_yerel_C3 | 1 | 19.44 ± 0 | 19.44 / 19.44 | -2.187 | p=— (n=1) | YETERSİZ SEED (<3) |
| 17 | h09_duman_yerel_C0 | 1 | 18.92 ± 0 | 18.92 / 18.92 | -2.705 | p=— (n=1) | YETERSİZ SEED (<3) |
| 18 | cft_ft20_duman_yerel | 1 | 0.02089 ± 0 | 0.02089 / 0.02089 | -21.6 | p=— (n=1) | YETERSİZ SEED (<3) |
| 19 | cft_ft20_md_duman_yerel | 1 | 0.0111 ± 0 | 0.0111 / 0.0111 | -21.61 | p=— (n=1) | YETERSİZ SEED (<3) |
| 20 | yolov8_dual_md_duman | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 21 | yolov8_dual_md_duman_yerel | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 22 | yolov8_dual_kapi_duman_yerel | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 23 | yolov8_dual_kapi_duman | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 24 | yolov8_dual_md_dilim_duman | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 25 | yolov8_dual_md_dilim_duman_yerel | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 26 | yolov8_dual_md_dilim_kapi_duman_yerel | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 27 | yolov8_dual_rgbcoco_md_duman_yerel | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |
| 28 | yolov8_dual_rgbcoco_md_duman | 1 | 0 ± 0 | 0 / 0 | -21.62 | p=— (n=1) | YETERSİZ SEED (<3) |

_Yalnız damgalı (rc=0, metrics var) koşumlar sayıldı. n<3 varyant makaleye giremez._
