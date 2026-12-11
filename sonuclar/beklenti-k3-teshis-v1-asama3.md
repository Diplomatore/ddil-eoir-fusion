# Beklenti Kapısı — kuyruk `k3-teshis-v1` aşama 3 → **GEÇTİ**
*2026-12-06 12:26* · metrik `val_map50` (max) · beklenti: `k3-teshis-v1.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_kalib_v2 | 1 | 82.5 | 82.5 | 11102.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_kalib_v2: ort 82.5 ∈ [78.1, 82.76] (k3-yolo-v2-devam1.beklenti.json aşama 3 ile aynı: Ning vd. 2025 Sensors T3/6 79.7; Wan vd. 2025 YOLOv11-RGBT T11 orta-füzyon YOLOv8n 81.16 (yayımlanan checkpoint train_metrics mAP50=0.81155 ile doğrulandı); tolerans ±1.6 (literatur-cipa §4.3) → [79.7−1.6, 81.16+1.6]) |
| 🟢 OK | ikincil_aralik | yolov8_dual_kalib_v2/s0 epoch_sure_sn=36.68 ∈ [1,75] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
