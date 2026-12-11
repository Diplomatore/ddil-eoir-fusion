# Beklenti Kapısı — kuyruk `k4-h07` aşama 3 → **GEÇTİ**
*2026-12-09 01:45* · metrik `val_map50` (max) · beklenti: `k4-h07.beklenti.json` · 5 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_rgbcoco | 2 | 37.82 | 36.55, 39.09 | 3301.9 |
| yolov8_rgb_coco | 3 | 35.33 | 35.34, 34.65, 36.02 | 2359.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | yolov8_dual_rgbcoco: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | yolov8_rgb_coco: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 5 başarılı koşum (en az 5) |
| 🟢 OK | aralik | yolov8_dual_rgbcoco: ort 37.82 ∈ [0.0, 43.7] (hipotezler/H07.md tavan (a) (ortalama); seed başı aşağıda ikincil_aralik) |
| 🟢 OK | aralik | yolov8_rgb_coco: ort 35.33 ∈ [0.0, 43.7] (hipotezler/H07.md tavan (a)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s1 val_map50=36.55 ∈ [2.0,43.7] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s2 val_map50=39.09 ∈ [2.0,43.7] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s0 val_map50=35.34 ∈ [2.0,43.7] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s1 val_map50=34.65 ∈ [2.0,43.7] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s2 val_map50=36.02 ∈ [2.0,43.7] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s1 val_tutma__paket_kaybi_p30=0.5918 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s2 val_tutma__paket_kaybi_p30=0.5563 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s0 val_tutma__paket_kaybi_p30=0.6414 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s1 val_tutma__paket_kaybi_p30=0.6662 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s2 val_tutma__paket_kaybi_p30=0.6147 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s1 val_tutma__paket_kaybi_p50=0.444 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s2 val_tutma__paket_kaybi_p50=0.5249 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s0 val_tutma__paket_kaybi_p50=0.5355 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s1 val_tutma__paket_kaybi_p50=0.5565 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s2 val_tutma__paket_kaybi_p50=0.5418 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s1 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s2 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s0 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s1 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s2 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s1 epoch_sure_sn=30.02 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco/s2 epoch_sure_sn=30.03 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s0 epoch_sure_sn=20.73 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s1 epoch_sure_sn=20.73 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco/s2 epoch_sure_sn=20.73 ∈ [1,75] |
