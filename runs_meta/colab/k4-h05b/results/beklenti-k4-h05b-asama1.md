# Beklenti Kapısı — kuyruk `k4-h05b` aşama 1 → **GEÇTİ**
*2026-12-09 07:13* · metrik `val_map50_paket_ort` (max) · beklenti: `k4-h05b.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_md_dilim_duman | 1 | 0 | 0 | 146.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_md_dilim_duman: ort 0 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 (yerel duman 0.00)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 md_oran_rgb_tam=0.0625 ∈ [0.02,0.15] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 md_oran_rgb_blok=0.1016 ∈ [0.02,0.15] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 md_oran_ir_tam=0.09375 ∈ [0.02,0.15] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 md_oran_ir_blok=0.05469 ∈ [0.02,0.15] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 md_ikisi_birden=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 md_blok_piksel_orani_ort=0.428 ∈ [0.2,0.6] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim_duman/s0 val_map50_paket_p30_eksi_p50=0 ∈ [-100.0,100.0] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
