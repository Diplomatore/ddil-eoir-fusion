# Beklenti Kapısı — kuyruk `k3-yolo-v2-devam1` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-06 00:46* · metrik `val_map50` (max) · beklenti: `k3-yolo-v2-devam1.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_kalib | 1 | 73.85 | 73.85 | 10454.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🔴 İHLAL | aralik | yolov8_dual_kalib: ort 73.85 ∉ [78.1, 82.76] (Ning vd. 2025 Sensors T3/6 çift-omurga YOLOv8n 79.7; Wan vd. 2025 YOLOv11-RGBT T11 orta-füzyon YOLOv8n 81.16; tolerans ±1.6 (bağımsız gruplar arası yarı-aralık, literatur-cipa §4.3) → [79.7−1.6, 81.16+1.6]. Not: liste aynı değil (Liang 8:2 yayımlanmamış) → protokol düzeyi replikasyon) |
| 🟢 OK | ikincil_aralik | yolov8_dual_kalib/s0 val_tutma__paket_kaybi_p50=0.4153 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kalib/s0 epoch_sure_sn=32.81 ∈ [1,70] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
