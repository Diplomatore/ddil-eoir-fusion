# Beklenti Kapısı — kuyruk `k4-h14-a0` aşama 3 → **GEÇTİ**
*2026-12-09 09:32* · metrik `h14_ana` (max) · beklenti: `k4-h14-a0.beklenti.json` · 10 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h14a0_h01_noop | 2 | 31.36 | 32.13, 30.6 | 139.2 |
| h14a0_h01_K0 | 2 | 30.51 | 31.79, 29.23 | 140.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | h14a0_h01_noop: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | h14a0_h01_K0: seed'ler farklı |
| 🟢 OK | aralik | h14a0_h01_noop: ort 31.36 ∈ [0.0, 100.0] (mAP50 tanımı (yüzde)) |
| 🟢 OK | aralik | h14a0_h01_K0: ort 30.51 ∈ [0.0, 100.0] (mAP50 tanımı (yüzde)) |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s1 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s1 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s2 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s2 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s1 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s1 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s2 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s2 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s1 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s1 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s2 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s2 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s1 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s1 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h14a0_h01_noop/s2 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | ikincil_aralik | h14a0_h01_K0/s2 h13_c_oran_fark_maks=0 ∈ [0.0,0.001] |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
