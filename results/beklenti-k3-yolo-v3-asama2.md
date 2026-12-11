# Beklenti Kapısı — kuyruk `k3-yolo-v3` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-06 20:17* · metrik `val_map50` (max) · beklenti: `k3-yolo-v3.beklenti.json` · 9 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_rgb | 3 | 25.88 | 23.92, 26.45, 27.28 | 2403.0 |
| yolov8_ir | 3 | 31.83 | 30.92, 32.71, 31.87 | 2357.2 |
| yolov8_dual | 3 | 32.67 | 33.26, 32.42, 32.33 | 3365.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | yolov8_rgb: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | yolov8_ir: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | yolov8_dual: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 9 başarılı koşum (en az 9) |
| 🔴 İHLAL | aralik | yolov8_dual: ort 32.67 ∉ [45.0, 80.2] (Üst: DAMSDet 80.2 (sahne bölmesi SOTA, Guo vd. 2024 T1). Alt: sahne/segment bölmelerinde tek-modalite YOLO 57-69 (YOLOv7-RGB 69.0/IR 60.5 DAMSDet T1; YOLOv5 RGB 60.2/IR 57.2 zxSplit EME T3); YOLOv8n daha küçük ve ön-eğitimsiz → ~7-10 puan pay; 2026-11-26: 300→100 ep (kullanıcı kararı, koşum öncesi) → ön-eğitimsiz YOLOv8n 100 epoch'ta yakınsama tamamlanmayabilir, alt sınır 5 puan gevşetildi (yalnız patoloji alt sınırı; kalibrasyon kapısı uygulama doğruluğunu 300 ep'te ayrıca sınar)) |
| 🔴 İHLAL | aralik | yolov8_rgb: ort 25.88 ∉ [40.0, 80.2] (aynı; tek modalite RGB; 2026-11-26: 300→100 ep (kullanıcı kararı, koşum öncesi) → ön-eğitimsiz YOLOv8n 100 epoch'ta yakınsama tamamlanmayabilir, alt sınır 5 puan gevşetildi (yalnız patoloji alt sınırı; kalibrasyon kapısı uygulama doğruluğunu 300 ep'te ayrıca sınar)) |
| 🔴 İHLAL | aralik | yolov8_ir: ort 31.83 ∉ [35.0, 80.2] (aynı; tek modalite IR (YOLOv7-IR 60.5); 2026-11-26: 300→100 ep (kullanıcı kararı, koşum öncesi) → ön-eğitimsiz YOLOv8n 100 epoch'ta yakınsama tamamlanmayabilir, alt sınır 5 puan gevşetildi (yalnız patoloji alt sınırı; kalibrasyon kapısı uygulama doğruluğunu 300 ep'te ayrıca sınar)) |
| 🟢 OK | ikincil_aralik | yolov8_rgb/s0 val_tutma__paket_kaybi_p50=0.4477 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_ir/s0 val_tutma__paket_kaybi_p50=0.5801 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual/s0 val_tutma__paket_kaybi_p50=0.3958 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb/s1 val_tutma__paket_kaybi_p50=0.5354 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_ir/s1 val_tutma__paket_kaybi_p50=0.5641 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual/s1 val_tutma__paket_kaybi_p50=0.4533 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb/s2 val_tutma__paket_kaybi_p50=0.4664 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_ir/s2 val_tutma__paket_kaybi_p50=0.5634 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual/s2 val_tutma__paket_kaybi_p50=0.3807 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_rgb/s0 epoch_sure_sn=20.94 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_ir/s0 epoch_sure_sn=20.73 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_dual/s0 epoch_sure_sn=30.84 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_rgb/s1 epoch_sure_sn=21.04 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_ir/s1 epoch_sure_sn=20.63 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_dual/s1 epoch_sure_sn=30.64 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_rgb/s2 epoch_sure_sn=21.14 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_ir/s2 epoch_sure_sn=20.73 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_dual/s2 epoch_sure_sn=30.54 ∈ [1,75] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
