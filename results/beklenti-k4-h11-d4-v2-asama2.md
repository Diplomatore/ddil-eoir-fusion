# Beklenti Kapısı — kuyruk `k4-h11-d4-v2` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-09 01:21* · metrik `h11_ana` (max) · beklenti: `k4-h11-d4-v2.beklenti.json` · 9 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h11_cft_ref | 3 | 21.57 | 20.56, 21.43, 22.73 | 190.6 |
| h11_kolA_ref | 3 | 26.32 | 25.57, 25.88, 27.5 | 189.3 |
| h11_kolB_ref | 3 | 21.59 | 20.37, 20.78, 23.61 | 188.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🔴 İHLAL | aralik | h11_cft_ref: ort 21.57 ∉ [21.53809587776105, 21.558095877761055] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=3) 21.548096: 20261207-081613_cft_s0 p30 24.452245 p50 16.680650; 20261207-124014_cft_s1 p30 25.722020 p50 17.162196; 20261207-170535_cft_s2 p30 25.239974 p50 20.031489) |
| 🔴 İHLAL | aralik | h11_kolA_ref: ort 26.32 ∉ [26.26185553127431, 26.281855531274314] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=3) 26.271856: 20261207-220321_cft_ft20_md_s0 p30 28.210560 p50 22.826692; 20261208-000219_cft_ft20_md_s1 p30 28.790106 p50 22.847155; 20261208-020110_cft_ft20_md_s2 p30 29.738151 p50 25.218469) |
| 🟢 OK | aralik | h11_kolB_ref: ort 21.59 ∈ [21.56932280369883, 21.589322803698835] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=3) 21.579323: 20261207-230312_cft_ft20_s0 p30 24.229180 p50 16.505135; 20261208-010208_cft_ft20_s1 p30 24.154398 p50 17.365392; 20261208-030047_cft_ft20_s2 p30 26.013606 p50 21.208227) |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.007219 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=0.002244 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_cft_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=0.0842 ∉ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_kolA_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.09989 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=-0.006424 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_kolA_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=0.017 ∉ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_kolB_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.01694 ∉ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_kolB_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=0.02794 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=0.001878 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_cft_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=-0.01282 ∉ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_cft_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=-0.03319 ∉ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_cft_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=0.1014 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=-0.00409 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_kolA_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=0.1338 ∉ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_kolA_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=0.02078 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=-0.00429 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=0.002512 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=0.001939 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_cft_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolA_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_kolB_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 9 başarılı koşum (en az 9) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
