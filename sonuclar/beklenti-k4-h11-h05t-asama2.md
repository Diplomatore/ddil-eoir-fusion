# Beklenti Kapısı — kuyruk `k4-h11-h05t` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-09 13:52* · metrik `h11_ana` (max) · beklenti: `k4-h11-h05t.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h11_h05_ref | 2 | 31.27 | 30.87, 31.68 | 70.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h11_h05_ref: ort 31.27 ∈ [31.25948768836727, 31.279487688367272] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=2) 31.269488: 20261209-071317_yolov8_dual_md_dilim_s1 p30 31.708353 p50 30.006459; 20261209-081111_yolov8_dual_md_dilim_s2 p30 32.621245 p50 30.741894) |
| 🔴 İHLAL | ikincil_aralik | h11_h05_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=0.01962 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=0.002912 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=-0.002016 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=-0.002537 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h05_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
