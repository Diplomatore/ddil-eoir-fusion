# Beklenti Kapısı — kuyruk `k4-h05b` aşama 2 → **GEÇTİ**
*2026-12-09 08:11* · metrik `val_map50_paket_ort` (max) · beklenti: `k4-h05b.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_md_dilim | 1 | 30.86 | 30.86 | 3471.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | yolov8_dual_md_dilim: ort 30.86 ∈ [0.0, 100.0] (mekanik (metrik tanımı, yüzde). Tavan (b) bilerek burada DEĞİL → ozel_kurallar (UYARI; _degisiklik_gunlugu)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 val_map50=36.2 ∈ [33.270862504683336,100.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_oran_rgb_tam=0.07542 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_oran_rgb_blok=0.07512 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_oran_ir_tam=0.07472 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_oran_ir_blok=0.07454 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_ikisi_birden=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_blok_piksel_orani_ort=0.3985 ∈ [0.38,0.42] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_oran_temiz=0.7002 ∈ [0.68,0.72] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 md_tam_genislik_bant_orani=0.00204 ∈ [0.0,0.01] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s1 epoch_sure_sn=31.15 ∈ [1,75] |
