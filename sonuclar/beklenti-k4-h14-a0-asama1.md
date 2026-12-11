# Beklenti Kapısı — kuyruk `k4-h14-a0` aşama 1 → **GEÇTİ**
*2026-12-09 09:00* · metrik `h14_ana` (max) · beklenti: `k4-h14-a0.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h14a0_bayt | 1 | 1 | 1 | 119.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h14a0_bayt: ort 1 ∈ [1, 1] (hipotezler/H14.md uygulama notu: ana 9 + H11 4 senaryo BAYT-AYNI kalmalı (H11 bayt testi genişletilir); duman testi (6)) |
| 🟢 OK | ikincil_aralik | h14a0_bayt/s0 h14_T_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h14a0_bayt/s0 h14_dolgu_modulu_farkli=0 ∈ [0,0] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
