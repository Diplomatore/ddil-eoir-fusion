# Beklenti Kapısı — kuyruk `k4-h04` aşama 2 → **GEÇTİ**
*2026-12-08 00:02* · metrik `val_map50_ddil_ort` (max) · beklenti: `k4-h04.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| cft_ft20_md | 1 | 27.6 | 27.6 | 3589.5 |
| cft_ft20 | 1 | 20.91 | 20.91 | 3544.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | cft_ft20_md: ort 27.6 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde)) |
| 🟢 OK | aralik | cft_ft20: ort 20.91 ∈ [0.0, 100.0] (metrik tanımı gereği mAP50 ∈ [0,100] (yüzde)) |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 param_sayisi=2.062e+08 ∈ [206225635,206225635] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 param_sayisi=2.062e+08 ∈ [206225635,206225635] |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 md_oran_ikisi=0 ∈ [0.0,0.0] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 md_oran_ikisi=0 ∈ [0.0,0.0] |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 son_epoch=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 son_epoch=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 val_tutma__rgb_karartma=0.6371 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 val_tutma__rgb_karartma=0.2826 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 val_tutma__ir_karartma=0.8937 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 val_tutma__ir_karartma=0.7811 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 val_tutma__paket_kaybi_p30=0.7275 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 val_tutma__paket_kaybi_p30=0.6005 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 val_tutma__paket_kaybi_p50=0.5887 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 val_tutma__paket_kaybi_p50=0.4091 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | cft_ft20_md/s0 epoch_sure_sn=154.7 ∈ [1,235.67] |
| 🟢 OK | ikincil_aralik | cft_ft20/s0 epoch_sure_sn=154.1 ∈ [1,235.67] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
