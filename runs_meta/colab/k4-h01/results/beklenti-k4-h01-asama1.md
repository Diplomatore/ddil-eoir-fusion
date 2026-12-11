# Beklenti Kapısı — kuyruk `k4-h01` aşama 1 → **GEÇTİ**
*2026-12-07 04:48* · metrik `val_map50_karartma_ort` (max) · beklenti: `k4-h01.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_md_duman | 1 | 0 | 0 | 155.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_md_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 beklenir (k3 dumanları 0.00)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_duman/s0 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_duman/s0 val_map50_ddil_ort=0 ∈ [0.0,100.0] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
