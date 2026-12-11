# Beklenti Kapısı — kuyruk `k4-h15-v2` aşama 2 → **GEÇTİ**
*2026-12-09 10:29* · metrik `h15_ana` (max) · beklenti: `k4-h15-v2.beklenti.json` · 5 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h15_h01 | 1 | 29.49 | 29.49 | 472.6 |
| h15_dual | 1 | 26.97 | 26.97 | 545.7 |
| h15_h01_sifirref | 1 | 21.32 | 21.32 | 34.2 |
| h15_dual_sifirref | 1 | 13.17 | 13.17 | 32.3 |
| h15_kahin_K0 | 1 | 30.46 | 30.46 | 571.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | h15_h01: ort 29.49 ∈ [0.0, 100.0] (mAP50 tanımı) |
| 🟢 OK | aralik | h15_dual: ort 26.97 ∈ [0.0, 100.0] (mAP50 tanımı) |
| 🟢 OK | aralik | h15_h01_sifirref: ort 21.32 ∈ [0.0, 100.0] (mAP50 tanımı) |
| 🟢 OK | aralik | h15_dual_sifirref: ort 13.17 ∈ [0.0, 100.0] (mAP50 tanımı) |
| 🟢 OK | aralik | h15_kahin_K0: ort 30.46 ∈ [0.0, 100.0] (mAP50 tanımı) |
| 🟢 OK | aralik | h15_h01_sifirref: ort 21.32 ∈ [21.310969909046417, 21.33096990904642] (hipotezler/H15.md tavan (a): H01 s0 / dual s0 paket_kaybi_p50 (sıfır) yeniden değerlendirmesi H11 yerel refinden > 0.01 → KIRMIZI BAYRAK, DUR; çıpa 20261208-145450_h11_h01_ref_s0 val_map50__paket_kaybi_p50 = 21.320970) |
| 🟢 OK | aralik | h15_dual_sifirref: ort 13.17 ∈ [13.156632195562706, 13.176632195562705] (hipotezler/H15.md tavan (a): H01 s0 / dual s0 paket_kaybi_p50 (sıfır) yeniden değerlendirmesi H11 yerel refinden > 0.01 → KIRMIZI BAYRAK, DUR; çıpa 20261208-231211_h11_dual_ref_s0 val_map50__paket_kaybi_p50 = 13.166632) |
| 🟢 OK | ikincil_aralik | h15_h01_sifirref/s0 h15_a_fark_maks=0 ∈ [0.0,0.01] |
| 🟢 OK | ikincil_aralik | h15_dual_sifirref/s0 h15_a_fark_maks=0 ∈ [0.0,0.01] |
| 🟢 OK | ikincil_aralik | h15_h01/s0 h15_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dual/s0 h15_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_h01_sifirref/s0 h15_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dual_sifirref/s0 h15_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_kahin_K0/s0 h15_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_h01/s0 h15_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dual/s0 h15_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_h01_sifirref/s0 h15_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dual_sifirref/s0 h15_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_kahin_K0/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_kahin_K0/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h15_kahin_K0/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_h01/s0 h15_C=-0.307 ∈ [-3.0,1.0] |
| 🟢 OK | ikincil_aralik | h15_dual/s0 h15_C=0.04683 ∈ [-3.0,1.0] |
| 🟢 OK | ikincil_aralik | h15_h01/s0 h15_f_tutma_maks=0.8567 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h15_dual/s0 h15_f_tutma_maks=0.8075 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h15_kahin_K0/s0 h15_f_tutma_maks=0.8502 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h15_h01/s0 h15_f_temiz_fark_maks=-5.055 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h15_dual/s0 h15_f_temiz_fark_maks=-6.403 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h15_kahin_K0/s0 h15_f_temiz_fark_maks=-5.285 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h15_kahin_K0/s0 h15_f_p50_maks=30 ∈ [0.0,31.0] |
| 🟢 OK | min_kosum | 5 başarılı koşum (en az 5) |
