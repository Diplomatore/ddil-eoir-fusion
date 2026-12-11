# Özel Beklenti Kapısı (§6 tavan) — k4-h05,k4-h01,k3-yolo-v3 aşama 2 → **İHLAL**
*2026-12-08 10:56* · beklenti `k4-h05.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_dual_md(n=3), yolov8_dual_md_dilim(n=1), yolov8_dual_md_dilim_duman(n=1), yolov8_dual_md_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| İHLAL | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_paket_ort − yolov8_dual_md.val_map50_paket_ort) = +8.149 (n=1; s0 +8.15) ∉ [0.8, 8.0] | H05.md s0 kapısı Δ_s0(paket ort.) ≥ +0.8; tavan (b) ≤ +8 (s0-eşli) |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_karartma_ort − yolov8_dual_md.val_map50_karartma_ort) = -0.929 (n=1; s0 -0.93) ∈ [-3.0, +∞] | H05.md s0 kapısı Δ_s0(karartma ort.) ≥ −3.0 |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50 − yolov8_dual_md.val_map50) = -1.006 (n=1; s0 -1.01) ∈ [-2.0, 3.0] | H05.md s0 kapısı Δ_s0(temiz) ≥ −2.0; tavan (d) ≤ +3 (s0-eşli) |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_ddil_ort − yolov8_dual_md.val_map50_ddil_ort) = +3.610 (n=1; s0 +3.61) ∈ [-∞, 5.0] | H05.md tavan (e) Δ DDIL ≤ +5 (s0-eşli) |
| OK | esli_fark_fark | Δ̄(val_map50__paket_kaybi_p30) − Δ̄(val_map50__paket_kaybi_p50) [yolov8_dual_md_dilim − yolov8_dual_md] = -0.659 (n=1; s0 -0.66) ∈ [-∞, 3.0] | H05.md tavan (f) Δp30 − Δp50 ≤ +3 (s0-eşli) |
| OK | esli_oran | yolov8_dual_md_dilim.epoch_sure_sn / yolov8_dual_md.epoch_sure_sn = 30.64/30.74 = 0.997 (n=1) ∈ [-∞, 1.25] | H05.md s0 kapısı epoch_sure_sn ≤ 1.25 × H01 s0 |
| OK | metrik_aralik | yolov8_dual_md_dilim.param_sayisi=4.362e+06 (n=1) ∈ [4362434, 4362434] | H05.md 'Yan etkiler' (değişmemeli) |
