# Beklenti Kapısı — kuyruk `k4-h13-v2` aşama 2 → **GEÇTİ**
*2026-12-09 01:13* · metrik `h13_ana` (max) · beklenti: `k4-h13-v2.beklenti.json` · 5 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h13_h01_noop | 1 | 24.53 | 24.53 | 272.8 |
| h13_h01_K0 | 1 | 28.65 | 28.65 | 273.4 |
| h13_h01_KR | 1 | 27.17 | 27.17 | 316.9 |
| h13_h01_Kp | 1 | 27.26 | 27.26 | 251.4 |
| h13_h01_K0kay | 1 | 26.69 | 26.69 | 293.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | h13_h01_noop: ort 24.53 ∈ [24.517466618195648, 24.53746661819565] (hipotezler/H13.md tavan (a): noop(f), H11'in aynı model/dolgu/YEREL cihaz koşumundan p30 ya da p50'de > 0.01 farklı → KIRMIZI BAYRAK, DUR (geçerlilik kapısı 2); çıpa: H11 d1 YEREL 20261208-145928_h11_h01_s0 h11_paket_ort__gri = 24.527467 (tahlil-H11-d1 24.53, kart körlük beyanı (2))) |
| 🟢 OK | sure_orani | h13_h01_K0/h13_h01_noop süre oranı 1.00 ≤ 3.0 |
| 🟢 OK | sure_orani | h13_h01_KR/h13_h01_noop süre oranı 1.16 ≤ 3.0 |
| 🟢 OK | sure_orani | h13_h01_Kp/h13_h01_noop süre oranı 0.92 ≤ 3.0 |
| 🟢 OK | sure_orani | h13_h01_K0kay/h13_h01_noop süre oranı 1.07 ≤ 3.0 |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_a_fark_maks=0 ∈ [0.0,0.01] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_b_fark_maks=0 ∈ [0.0,0.01] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_c_karsilastirilan=18 ∈ [18,18] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_c_karsilastirilan=18 ∈ [18,18] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_c_karsilastirilan=18 ∈ [18,18] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_c_karsilastirilan=18 ∈ [18,18] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_c_karsilastirilan=18 ∈ [18,18] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_kp_olcek_sapma_maks=1.703e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_kay_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_esleme_denetlenen=1680 ∈ [1680,1680] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_esleme_denetlenen=1680 ∈ [1680,1680] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_esleme_denetlenen=1680 ∈ [1680,1680] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_esleme_denetlenen=1680 ∈ [1680,1680] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_esleme_denetlenen=1680 ∈ [1680,1680] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_d_temiz_fark_maks=-4.881 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_d_temiz_fark_maks=-7.831 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_d_temiz_fark_maks=-6.929 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_d_temiz_fark_maks=-7.442 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_d_tutma_maks=0.8617 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_d_tutma_maks=0.7781 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_d_tutma_maks=0.8036 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_d_tutma_maks=0.7891 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_d_p50_maks=30.4 ∈ [0.0,31.0] |
| 🟢 OK | ikincil_aralik | h13_h01_KR/s0 h13_d_p50_maks=27.45 ∈ [0.0,31.0] |
| 🟢 OK | ikincil_aralik | h13_h01_Kp/s0 h13_d_p50_maks=28.36 ∈ [0.0,31.0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0kay/s0 h13_d_p50_maks=27.84 ∈ [0.0,31.0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_E_maks=2.041 ∈ [-100.0,6.0] |
| 🟢 OK | ikincil_aralik | h13_h01_noop/s0 h13_a_ref_eksik=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_h01_K0/s0 h13_b_ref_eksik=0 ∈ [0,0] |
| 🟢 OK | min_kosum | 5 başarılı koşum (en az 5) |
