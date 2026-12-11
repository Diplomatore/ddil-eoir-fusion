# Beklenti Kapısı — kuyruk `k4-ek-son` aşama 2 → **GEÇTİ**
*2026-12-10 02:21* · metrik `ek_son_ana` (max) · beklenti: `k4-ek-son.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h15_h05 | 1 | 28.65 | 28.65 | 385.4 |
| h14a0_dual_noop | 1 | 28.71 | 28.71 | 108.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | h15_h05: ort 28.65 ∈ [0.0, 100.0] (mAP50 tanımı (yüzde)) |
| 🟢 OK | aralik | h14a0_dual_noop: ort 28.71 ∈ [0.0, 100.0] (mAP50 tanımı (yüzde)) |
| 🟢 OK | ikincil_aralik | h15_h05/s1 h15_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_h05/s1 h15_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_h05/s1 h15_C=-0.832 ∈ [-3.0,1.0] |
| 🟢 OK | ikincil_aralik | h15_h05/s1 h15_f_tutma_maks=0.8224 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h15_h05/s1 h15_f_temiz_fark_maks=-6.43 ∈ [-100.0,-1.0] |
| 🟢 OK | ikincil_aralik | h14a0_dual_noop/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_dual_noop/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_dual_noop/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_dual_noop/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h14a0_dual_noop/s0 val_tutma__paket_kaybi_p50_zaman=0.811 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | h14a0_dual_noop/s0 h13_temiz_fark__paket_kaybi_p50_zaman=-6.288 ∈ [-100.0,-1.0] |
| 🟢 OK | sure_orani | h15_h05/h14a0_dual_noop süre oranı 3.56 ≤ 4.5 |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
