# Beklenti Kapısı — kuyruk `k4-h02` aşama 1 → **GEÇTİ**
*2026-12-08 05:18* · metrik `val_map50_ddil_ort` (max) · beklenti: `k4-h02.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_kapi_duman | 1 | 0 | 0 | 156.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_kapi_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 beklenir (k4-h01 dumanı 0.00)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi_duman/s0 param_sayisi=4.492e+06 ∈ [4491608,4491608] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi_duman/s0 kapi_ozdeslik_maks_fark=0 ∈ [0.0,0.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi_duman/s0 val_map50_paket_ort=0 ∈ [0.0,100.0] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
