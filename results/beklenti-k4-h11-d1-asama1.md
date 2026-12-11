# Beklenti Kapısı — kuyruk `k4-h11-d1` aşama 1 → **GEÇTİ**
*2026-12-08 14:53* · metrik `h11_ana` (max) · beklenti: `k4-h11-d1.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h11_bayt | 1 | 0 | 0 | 268.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h11_bayt: ort 0 ∈ [0, 0] (H11.md tavan (b) + (c): herhangi bir uyuşmazlık → DUR, İNCELE) |
| 🟢 OK | ikincil_aralik | h11_bayt/s0 h11_bayt_fark_toplam=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_bayt/s0 h11_hash_fark_senaryo=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_bayt/s0 h11_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_bayt/s0 h11_sabit_degisti=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h11_bayt/s0 h11_oztest_gecti=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h11_bayt/s0 h11_n_goruntu=420 ∈ [420,420] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
