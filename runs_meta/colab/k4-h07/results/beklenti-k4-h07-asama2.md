# Beklenti Kapısı — kuyruk `k4-h07` aşama 2 → **GEÇTİ**
*2026-12-08 21:57* · metrik `val_map50` (max) · beklenti: `k4-h07.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_rgbcoco | 1 | 39.03 | 39.03 | 3342.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_rgbcoco: ort 39.03 ∈ [30.26, 43.7] (hypotheses/H07.md patoloji kapısı (taban s0 33.26 − 3.0) ve tavan (a) (CFT taban val 41.71 + 2)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s0 epoch_sure_sn=30.23 ∈ [1,38.55] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s0 val_tutma__paket_kaybi_p30=0.5469 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s0 val_tutma__paket_kaybi_p50=0.4202 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s0 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s0 h07_yuklenen_tensor=150 ∈ [150,150] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s0 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s0 val_baskinlik_D=-0.1537 ∈ [-1.5,1.5] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
