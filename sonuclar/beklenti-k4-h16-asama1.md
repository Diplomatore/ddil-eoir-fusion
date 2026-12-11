# Beklenti Kapısı — kuyruk `k4-h16` aşama 1 → **GEÇTİ**
*2026-12-10 20:36* · metrik `h16_ana` (max) · beklenti: `k4-h16.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h16_h05_zaman | 1 | 30.2 | 30.2 | 133.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h16_h05_zaman: ort 30.2 ∈ [15.0, 34.27] (H16 tavan (c) alt = dual sıfır val altı; tavan (a) üst = H05 val temiz en düşük tohum (34.28)) |
| 🟢 OK | ikincil_aralik | h16_h05_zaman/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h16_h05_zaman/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
