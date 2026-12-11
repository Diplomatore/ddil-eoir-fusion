# Beklenti Kapısı — kuyruk `k4-h05b` aşama 3 → **GEÇTİ**
*2026-12-09 09:08* · metrik `val_map50_paket_ort` (max) · beklenti: `k4-h05b.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_md_dilim | 1 | 31.68 | 31.68 | 3431.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | yolov8_dual_md_dilim: ort 31.68 ∈ [0.0, 100.0] (mekanik (metrik tanımı, yüzde). Tavan (b) bilerek burada DEĞİL → ozel_kurallar (UYARI; _degisiklik_gunlugu)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 val_map50=35.59 ∈ [30.548746893178574,100.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 val_tutma__paket_kaybi_p30=0.9165 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 val_tutma__paket_kaybi_p50=0.8637 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_oran_rgb_tam=0.07466 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_oran_rgb_blok=0.07507 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_oran_ir_tam=0.07521 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_oran_ir_blok=0.07512 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_ikisi_birden=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_blok_piksel_orani_ort=0.4006 ∈ [0.38,0.42] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_oran_temiz=0.6999 ∈ [0.68,0.72] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 md_tam_genislik_bant_orani=0.001897 ∈ [0.0,0.01] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s2 epoch_sure_sn=31.05 ∈ [1,75] |
