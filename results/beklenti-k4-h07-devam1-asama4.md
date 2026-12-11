# Beklenti Kapısı — kuyruk `k4-h07-devam1` aşama 4 → **GEÇTİ (uyarılı)**
*2026-12-09 09:45* · metrik `val_map50` (max) · beklenti: `k4-h07-devam1.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_rgbcoco_md | 2 | 38.96 | 39.34, 38.58 | 3475.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | yolov8_dual_rgbcoco_md: seed'ler farklı |
| 🟡 UYARI | min_kosum | 2 başarılı koşum (en az 3) |
| 🟢 OK | aralik | yolov8_dual_rgbcoco_md: ort 38.96 ∈ [0.0, 43.7] (hypotheses/H07.md tavan (a)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s1 val_tutma__rgb_karartma=0.7385 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s2 val_tutma__rgb_karartma=0.7527 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s1 val_tutma__ir_karartma=0.7576 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s2 val_tutma__ir_karartma=0.8641 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s1 val_map50__rgb_karartma=29.05 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s2 val_map50__rgb_karartma=29.04 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s1 epoch_sure_sn=30.84 ∈ [1,38.425] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s2 epoch_sure_sn=30.94 ∈ [1,38.425] |
