# Beklenti Kapısı — kuyruk `k3-teshis-v1` aşama 2 → **GEÇTİ**
*2026-12-06 09:21* · metrik `val_map50` (max) · beklenti: `k3-teshis-v1.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_teshis_ram | 1 | 47.54 | 47.54 | 1124.0 |
| yolov8_dual_teshis_nocache | 1 | 62.93 | 62.93 | 1202.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | yolov8_dual_teshis_ram: ort 47.54 ∈ [15.0, 88.53] (Üst: rastgele 8:2 M3FD'de bildirilen en iyi YOLO-RGBT değeri YOLOv8x-P3 88.53 (Wan vd. 2025 T11) — 30 epoch'luk n-modelin bunu aşması sızıntı/metrik hatası işaretidir. Alt: Wan'ın 300-ep eğrisinde ep30 = 62.81, bizim hatalı 300-ep eğrimizde ep30 = 45.21 (checkpoint train_results / runs/20261205-215217 results.csv); 30-ep tam çizelge için yalnız 'öğreniyor' kanıtı olarak ~%25'e gevşetildi (kısaltılmış eğitim)) |
| 🟢 OK | aralik | yolov8_dual_teshis_nocache: ort 62.93 ∈ [15.0, 88.53] (aynı gerekçe (Wan T11 tavanı; kısaltılmış eğitim gevşetmesi)) |
| 🟢 OK | yon_vs | yolov8_dual_teshis_nocache vs yolov8_dual_teshis_ram: yönlü fark +15.4, beklenen + (en az 3.0) |
| 🟢 OK | ikincil_aralik | yolov8_dual_teshis_ram/s0 epoch_sure_sn=32.52 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_dual_teshis_nocache/s0 epoch_sure_sn=36.45 ∈ [1,75] |
| 🟢 OK | sure_orani | yolov8_dual_teshis_nocache/yolov8_dual_teshis_ram süre oranı 1.07 ≤ 2.5 |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
