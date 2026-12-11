# Beklenti Kapısı — kuyruk `k4-h07` aşama 4 → **GEÇTİ (uyarılı)**
*2026-12-09 09:45* · metrik `val_map50` (max) · beklenti: `k4-h07.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_rgbcoco_md | 1 | 36.67 | 36.67 | 3414.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟡 UYARI | min_kosum | 1 başarılı koşum (en az 3) |
| 🟢 OK | aralik | yolov8_dual_rgbcoco_md: ort 36.67 ∈ [0.0, 43.7] (hipotezler/H07.md tavan (a)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s0 val_tutma__rgb_karartma=0.7839 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s0 val_tutma__ir_karartma=0.8899 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s0 val_map50__rgb_karartma=28.74 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md/s0 epoch_sure_sn=30.94 ∈ [1,38.425] |
