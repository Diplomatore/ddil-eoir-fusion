# Beklenti Kapısı — kuyruk `k4-h11-d2-v2` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-08 23:24* · metrik `h11_ana` (max) · beklenti: `k4-h11-d2-v2.beklenti.json` · 12 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h11_h01_ref | 2 | 21.29 | 20.89, 21.69 | 85.4 |
| h11_dual_ref | 3 | 15.98 | 16.69, 16.33, 14.94 | 83.3 |
| h11_rgb_ref | 3 | 12.96 | 10.99, 14.42, 13.48 | 66.1 |
| h11_ir_ref | 3 | 18.81 | 18.33, 19.37, 18.72 | 62.5 |
| h11_h02_ref | 1 | 18.18 | 18.18 | 63.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h11_h01_ref: ort 21.29 ∈ [21.27796305363843, 21.297963053638433] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=2) 21.287963: 20261207-054530_yolov8_dual_md_s1 p30 21.825827 p50 19.953716; 20261207-064208_yolov8_dual_md_s2 p30 23.017998 p50 20.354311) |
| 🟢 OK | aralik | h11_dual_ref: ort 15.98 ∈ [15.978472276681618, 15.998472276681618] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=3) 15.988472: 20261206-145017_yolov8_dual_s0 p30 20.211001 p50 13.164857; 20261206-170559_yolov8_dual_s1 p30 17.954413 p50 14.695134; 20261206-192142_yolov8_dual_s2 p30 17.597821 p50 12.307608) |
| 🟢 OK | aralik | h11_rgb_ref: ort 12.96 ∈ [12.961541355878927, 12.981541355878926] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=3) 12.971541: 20261206-133058_yolov8_rgb_s0 p30 11.272690 p50 10.707660; 20261206-154644_yolov8_rgb_s1 p30 14.734267 p50 14.159882; 20261206-180202_yolov8_rgb_s2 p30 14.230929 p50 12.723820) |
| 🟢 OK | aralik | h11_ir_ref: ort 18.81 ∈ [18.80097805967684, 18.820978059676843] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=3) 18.810978: 20261206-141059_yolov8_ir_s0 p30 18.711402 p50 17.935683; 20261206-162645_yolov8_ir_s1 p30 20.293421 p50 18.450059; 20261206-184217_yolov8_ir_s2 p30 19.519153 p50 17.956149) |
| 🟢 OK | aralik | h11_h02_ref: ort 18.18 ∈ [18.1727681263235, 18.192768126323504] (H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062); ref paket ort (seed ort., n=1) 18.182768: 20261208-051836_yolov8_dual_kapi_s0 p30 19.854538 p50 16.510998) |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=0.009186 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=0.003968 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.002238 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=0.003996 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=0.003726 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=-0.001505 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_rgb_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=-0.0498 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=0.001804 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.0009627 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p30=0.0006961 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_ir_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p30=-0.03405 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h02_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p30=0.001255 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=0.001181 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=0.009205 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=0.001775 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=-0.001302 ∈ [-0.01,0.01] |
| 🔴 İHLAL | ikincil_aralik | h11_dual_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=-0.03787 ∉ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=-0.002382 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=0.001669 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=0.001241 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=0.005786 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s1 h11_ref_fark__val_map50__paket_kaybi_p50=0.000977 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s2 h11_ref_fark__val_map50__paket_kaybi_p50=-0.0009449 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h02_ref/s0 h11_ref_fark__val_map50__paket_kaybi_p50=0.00011 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s1 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s2 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h02_ref/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h01_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_dual_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_rgb_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s1 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_ir_ref/s2 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_h02_ref/s0 h11_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 12 başarılı koşum (en az 12) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
