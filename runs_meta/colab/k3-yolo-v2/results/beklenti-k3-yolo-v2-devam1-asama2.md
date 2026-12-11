# Beklenti Kapısı — kuyruk `k3-yolo-v2-devam1` aşama 2 → **GEÇTİ**
*2026-12-05 21:52* · metrik `val_map50` (max) · beklenti: `k3-yolo-v2-devam1.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_onucus | 2 | 22.67 | 22.65, 22.69 | 940.9 |
| yolov8_rgb_onucus | 1 | 14.66 | 14.66 | 709.9 |
| yolov8_ir_onucus | 1 | 22.25 | 22.25 | 705.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | yolov8_dual_onucus: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | yolov8_dual_onucus: ort 22.67 ∈ [15.0, 80.2] (Üst: sahne bölmesindeki en iyi bildirilen değer DAMSDet 80.2 (Guo vd. 2024 T1) — 20 epoch'luk YOLOv8n'in bunu aşması sızıntı işaretidir. Alt: tam koşum beklentisi ≈55-70 (YOLOv7-RGB 69.0/IR 60.5 aynı bölme, DAMSDet T1; zxSplit sahne bölmesinde YOLOv5 RGB 60.2/IR 57.2, EME T3); 20/300 epoch ve sıfırdan eğitim için ~%25'e gevşetildi → yalnız 'öğreniyor' kanıtı) |
| 🟢 OK | aralik | yolov8_rgb_onucus: ort 14.66 ∈ [12.0, 80.2] (aynı gerekçe; tek modalite (YOLOv7-RGB 69.0, DAMSDet T1) — kısaltılmış eğitim gevşetmesi) |
| 🟢 OK | aralik | yolov8_ir_onucus: ort 22.25 ∈ [10.0, 80.2] (aynı gerekçe; IR-only daha düşük (YOLOv7-IR 60.5, DAMSDet T1) — kısaltılmış eğitim gevşetmesi) |
| 🟢 OK | ikincil_aralik | yolov8_dual_onucus/s0 val_tutma__paket_kaybi_p50=0.3252 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_onucus/s1 val_tutma__paket_kaybi_p50=0.3589 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_onucus/s0 val_tutma__paket_kaybi_p50=0.4499 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_ir_onucus/s0 val_tutma__paket_kaybi_p50=0.5624 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_onucus/s0 epoch_sure_sn=27.24 ∈ [1,60] |
| 🟢 OK | ikincil_aralik | yolov8_dual_onucus/s1 epoch_sure_sn=27.24 ∈ [1,60] |
| 🟢 OK | ikincil_aralik | yolov8_rgb_onucus/s0 epoch_sure_sn=20.01 ∈ [1,60] |
| 🟢 OK | ikincil_aralik | yolov8_ir_onucus/s0 epoch_sure_sn=20.02 ∈ [1,60] |
| 🟢 OK | sure_orani | yolov8_rgb_onucus/yolov8_dual_onucus süre oranı 0.75 ≤ 1.3 |
| 🟢 OK | sure_orani | yolov8_ir_onucus/yolov8_dual_onucus süre oranı 0.75 ≤ 1.3 |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
