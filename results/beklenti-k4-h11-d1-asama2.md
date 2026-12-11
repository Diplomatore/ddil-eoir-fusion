# Beklenti Kapısı — kuyruk `k4-h11-d1` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-08 14:56* · metrik `h11_ana` (max) · beklenti: `k4-h11-d1.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h11_h05_ref | 1 | 30.46 | 30.46 | 75.3 |
| h11_h01_ref | 1 | 22.3 | 22.3 | 77.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h11_h05_ref: ort 30.46 ∈ [30.436225009673205, 30.456225009673208] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=1) 30.446225: 20261208-100019_yolov8_dual_md_dilim_s0 p30 31.097800 p50 29.794650) |
| 🟢 OK | aralik | h11_h01_ref: ort 22.3 ∈ [22.286860451401736, 22.30686045140174] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=1) 22.296860: 20261207-044840_yolov8_dual_md_s0 p30 23.277856 p50 21.315865) |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.001164 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.001109 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_h05_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=0.01839 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=0.005105 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
