# Beklenti Kapısı — kuyruk `k3-yolo-v2` aşama 1 → **GEÇTİ**
*2026-12-02 20:48* · metrik `val_map50` (max) · beklenti: `k3-yolo-v2.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_duman | 1 | 0 | 0 | 68.2 |
| yolov8_rgb_duman | 1 | 0 | 0 | 45.4 |
| yolov8_ir_duman | 1 | 0 | 0 | 45.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 beklenir (yerel duman 2026-11-23: 0.00)) |
| 🟢 OK | aralik | yolov8_rgb_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 beklenir (yerel duman 2026-11-23: 0.00)) |
| 🟢 OK | aralik | yolov8_ir_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 beklenir (yerel duman 2026-11-23: 0.00)) |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
