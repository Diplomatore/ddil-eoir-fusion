# Beklenti Kapısı — kuyruk `k4-h01` aşama 2 → **GEÇTİ**
*2026-12-07 05:45* · metrik `val_map50_karartma_ort` (max) · beklenti: `k4-h01.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_md | 1 | 26.62 | 26.62 | 3407.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | yolov8_dual_md: ort 26.62 ∈ [16.4728, 30.855] (ALT: H01.md s0 kapısı Δ_s0(karartma ort.) ≥ +3.0 → taban s0 13.4728 + 3.0 (eşik gerekçesi kartta: tek-seed fark σ ≈ 0.9). ÜST: kart tavanları (a) IR karartma ≤ 27.88 ve (b) RGB karartma ≤ 33.83'ün ortalaması (bileşenler ayrıca aşağıda tek tek)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s0 val_map50=35.28 ∈ [31.264,36.264] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s0 val_map50__ir_karartma=22.49 ∈ [0.0,27.88] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s0 val_map50__rgb_karartma=30.75 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s0 val_tutma__paket_kaybi_p50=0.6041 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s0 val_map50_ddil_ort=24.46 ∈ [0.0,27.0804] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s0 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s0 epoch_sure_sn=30.74 ∈ [1,75] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
