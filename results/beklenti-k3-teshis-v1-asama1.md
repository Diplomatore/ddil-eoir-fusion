# Beklenti Kapısı — kuyruk `k3-teshis-v1` aşama 1 → **GEÇTİ**
*2026-12-06 08:42* · metrik `val_map50` (max) · beklenti: `k3-teshis-v1.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_teshis_duman | 1 | 0 | 0 | 122.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_teshis_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 beklenir (yerel duman 2026-11-23: 0.00)) |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
