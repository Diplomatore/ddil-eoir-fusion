# Beklenti Kapısı — kuyruk `k4-h13b` aşama 1 → **GEÇTİ**
*2026-12-09 03:54* · metrik `h13b_ana` (max) · beklenti: `k4-h13b.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h13b_birim | 1 | 1 | 1 | 41.0 |
| h13b_duman_Kpters | 1 | 39.98 | 39.98 | 34.2 |
| h13b_duman_Kpikisi | 1 | 44 | 44 | 33.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h13b_birim: ort 1 ∈ [1, 1] (hypotheses/H13b.md kırmızı bayrak (a): Kp ↔ H13 Kp bit-eşit, noop ↔ kancasız bit-eşit, Kp-ters düşen dilim bit-eşit + kalan × (1 − p̂) ± 1e-6, Kp-ikisi iki dilim × (1 − p̂) ± 1e-6, p̂ özeti H13 h13_ayar.json phat_ozet ile ± 1e-12 → DUR (geçerlilik kapısı) — birim testi geçti = 1) |
| 🟢 OK | aralik | h13b_duman_Kpters: ort 39.98 ∈ [0.0, 100.0] (mAP50 tanımı (duman: yalnız kod yolu)) |
| 🟢 OK | aralik | h13b_duman_Kpikisi: ort 44 ∈ [0.0, 100.0] (mAP50 tanımı (duman: yalnız kod yolu)) |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | h13b_birim/s0 h13b_phat_fark_maks=0 ∈ [0.0,1e-12] |
| 🟢 OK | ikincil_aralik | h13b_birim/s0 h13b_olcek_goreli_sapma_maks=5.547e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpters/s0 h13b_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpikisi/s0 h13b_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpters/s0 h13b_olcek_sapma_maks=1.987e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpikisi/s0 h13b_olcek_sapma_maks=1.987e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpters/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpikisi/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpters/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13b_duman_Kpikisi/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
