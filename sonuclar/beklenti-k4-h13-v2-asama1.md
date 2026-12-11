# Beklenti Kapısı — kuyruk `k4-h13-v2` aşama 1 → **GEÇTİ**
*2026-12-09 00:49* · metrik `h13_ana` (max) · beklenti: `k4-h13-v2.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h13_birim | 1 | 1 | 1 | 42.8 |
| h13_duman_K0kay | 1 | 61.77 | 61.77 | 45.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h13_birim: ort 1 ∈ [1, 1] (hipotezler/H13.md geçerlilik kapısı (1): birim testi geçti = 1) |
| 🟢 OK | aralik | h13_duman_K0kay: ort 61.77 ∈ [0.0, 100.0] (mAP50 tanımı (duman: yalnız kod yolu)) |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_kay_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
