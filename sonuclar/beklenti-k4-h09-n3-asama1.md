# Beklenti Kapısı — kuyruk `k4-h09-n3` aşama 1 → **GEÇTİ**
*2026-12-08 23:56* · metrik `param_sayisi` (max) · beklenti: `k4-h09-n3.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h09_wbar | 2 | 4.492e+06 | 4.492e+06, 4.492e+06 | 38.2 |
| h09_birim | 2 | 4.492e+06 | 4.492e+06, 4.492e+06 | 14.4 |
| h09b_birim | 2 | 4.492e+06 | 4.492e+06, 4.492e+06 | 14.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |
| 🟢 OK | ikincil_aralik | h09_wbar/s1 wbar_kesisim_toplam=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h09_wbar/s2 wbar_kesisim_toplam=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h09_wbar/s1 val_wbar_n=300 ∈ [300,300] |
| 🟢 OK | ikincil_aralik | h09_wbar/s2 val_wbar_n=300 ∈ [300,300] |
| 🟢 OK | ikincil_aralik | h09_birim/s1 birim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s1 birim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09_birim/s2 birim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s2 birim_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09_birim/s1 c0_bit_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09_birim/s2 c0_bit_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09_birim/s1 c2_tam_bir=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09_birim/s2 c2_tam_bir=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s1 c5c6_sabitlenmeyen_c0_bit_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s2 c5c6_sabitlenmeyen_c0_bit_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s1 c5c6_sapma_maks=2.92e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h09b_birim/s2 c5c6_sapma_maks=2.874e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h09b_birim/s1 noop_bit_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s2 noop_bit_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s1 h01_kanal_h02_ile_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09b_birim/s2 h01_kanal_h02_ile_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h09_birim/s1 kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09b_birim/s1 kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09_birim/s2 kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09b_birim/s2 kanca_katman_sayisi=3 ∈ [3,3] |
