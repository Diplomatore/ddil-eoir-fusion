# Beklenti Kapısı — kuyruk `k4-ek-son` aşama 1 → **GEÇTİ**
*2026-12-10 02:12* · metrik `ek_son_ana` (max) · beklenti: `k4-ek-son.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| ek_son_onkontrol | 1 | 1 | 1 | 1.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | ek_son_onkontrol: ort 1 ∈ [1, 1] (variants/k4_final_extra/on_kontrol.py (1 = bütün denetimler tuttu)) |
| 🟢 OK | ikincil_aralik | ek_son_onkontrol/s0 ek_son_ihlal=0 ∈ [0,0] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
