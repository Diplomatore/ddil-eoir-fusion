# Beklenti Kapısı — kuyruk `k4-h14-a0` aşama 2 → **GEÇTİ**
*2026-12-09 09:05* · metrik `h14_ana` (max) · beklenti: `k4-h14-a0.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h14a0_h01_noop | 1 | 31.45 | 31.45 | 138.7 |
| h14a0_h01_K0 | 1 | 31.63 | 31.63 | 159.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | h14a0_h01_noop: ort 31.45 ∈ [0.0, 100.0] (mAP50 tanımı (yüzde)) |
| 🟢 OK | aralik | h14a0_h01_K0: ort 31.63 ∈ [0.0, 100.0] (mAP50 tanımı (yüzde)) |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s0 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
