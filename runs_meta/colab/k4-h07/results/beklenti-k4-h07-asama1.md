# Beklenti Kapısı — kuyruk `k4-h07` aşama 1 → **GEÇTİ**
*2026-12-08 21:01* · metrik `val_map50` (max) · beklenti: `k4-h07.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_rgbcoco_duman | 1 | 0 | 0 | 143.2 |
| yolov8_dual_rgbcoco_md_duman | 1 | 0 | 0 | 50.0 |
| yolov8_rgb_coco_duman | 1 | 0.9727 | 0.9727 | 48.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_rgbcoco_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı (mAP50 yüzde); 2 epoch'ta ~0 (yerel duman 0.0 / 0.0 / 1.17)) |
| 🟢 OK | aralik | yolov8_dual_rgbcoco_md_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı (mAP50 yüzde); 2 epoch'ta ~0 (yerel duman 0.0 / 0.0 / 1.17)) |
| 🟢 OK | aralik | yolov8_rgb_coco_duman: ort 0.9727 ∈ [0.0, 100.0] (metrik tanımı (mAP50 yüzde); 2 epoch'ta ~0 (yerel duman 0.0 / 0.0 / 1.17)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_duman/s0 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md_duman/s0 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco_duman/s0 h07_agirlik_pin_ok=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_duman/s0 h07_yuklenen_tensor=150 ∈ [150,319] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md_duman/s0 h07_yuklenen_tensor=150 ∈ [150,319] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco_duman/s0 h07_yuklenen_tensor=319 ∈ [150,319] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_duman/s0 param_sayisi=4.362e+06 ∈ [3006818,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_rgbcoco_md_duman/s0 param_sayisi=4.362e+06 ∈ [3006818,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_coco_duman/s0 param_sayisi=3.007e+06 ∈ [3006818,4362434] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
