# Beklenti Kapısı — kuyruk `k5-damsdet-v2` aşama 1 → **GEÇTİ**
*2026-12-09 20:53* · metrik `k5_map50` (max) · beklenti: `k5-damsdet-v2.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| damsdet_duman_resmi | 1 | 9 | 9 | 180.4 |
| damsdet_duman_ortak | 1 | 22 | 22 | 120.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | ikincil_aralik | damsdet_duman_resmi/s0 duman_preds_bicim_ok=9 ∈ [9,22] |
| 🟢 OK | ikincil_aralik | damsdet_duman_ortak/s0 duman_preds_bicim_ok=22 ∈ [9,22] |
| 🟢 OK | ikincil_aralik | damsdet_duman_resmi/s0 duman_resmi_esdeger=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | damsdet_duman_resmi/s0 duman_agirlik_eslesen_anahtar_orani=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | damsdet_duman_resmi/s0 duman_c50_goruntu_disi=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | damsdet_duman_resmi/s0 duman_bozulma_etkili=8 ∈ [4,21] |
| 🟢 OK | ikincil_aralik | damsdet_duman_ortak/s0 duman_bozulma_etkili=21 ∈ [4,21] |
