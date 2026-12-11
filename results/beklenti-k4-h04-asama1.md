# Beklenti Kapısı — kuyruk `k4-h04` aşama 1 → **GEÇTİ**
*2026-12-07 22:03* · metrik `val_map50_ddil_ort` (max) · beklenti: `k4-h04.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| cft_ft20_md_duman | 1 | 17.77 | 17.77 | 152.9 |
| cft_ft20_duman | 1 | 18.56 | 18.56 | 92.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | cft_ft20_md_duman: ort 17.77 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde)) |
| 🟢 OK | aralik | cft_ft20_duman: ort 18.56 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde)) |
| 🟢 OK | ikincil_aralik | cft_ft20_md_duman/s0 param_sayisi=2.062e+08 ∈ [206225635,206225635] |
| 🟢 OK | ikincil_aralik | cft_ft20_duman/s0 param_sayisi=2.062e+08 ∈ [206225635,206225635] |
| 🟢 OK | ikincil_aralik | cft_ft20_md_duman/s0 md_oran_ikisi=0 ∈ [0.0,0.0] |
| 🟢 OK | ikincil_aralik | cft_ft20_duman/s0 md_oran_ikisi=0 ∈ [0.0,0.0] |
| 🟢 OK | ikincil_aralik | cft_ft20_md_duman/s0 son_epoch=2 ∈ [2,2] |
| 🟢 OK | ikincil_aralik | cft_ft20_duman/s0 son_epoch=2 ∈ [2,2] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
