# Özel Beklenti Kapısı (§6 tavan) — k4-h05b,k4-h05,k4-h01,k3-yolo-v3 aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-09 09:08* · beklenti `k4-h05b.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_dual_md(n=3), yolov8_dual_md_dilim(n=3), yolov8_dual_md_dilim_duman(n=2), yolov8_dual_md_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| UYARI | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_paket_ort − yolov8_dual_md.val_map50_paket_ort) = +9.371 (n=3; s0 +8.15, s1 +9.97, s2 +10.00) ∉ [-∞, 8.0] | H05.md tavan (b): Δ̄(paket ort.) > +8.0 — SEVİYE UYARI (k4-h05'te İHLAL): karar dışı; teşhis tahlil-H11-d1'de kapalı (sıfır-imza). Kural ve eşik aynen. _degisiklik_gunlugu (1) |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50 − yolov8_dual_md.val_map50) = +0.323 (n=3; s0 -1.01, s1 -0.07, s2 +2.04) ∈ [-∞, 3.0] | H05.md tavan (d): Δ̄(temiz) > +3 (tek seed farkı tetiklemez — tur-1 dersi) |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_ddil_ort − yolov8_dual_md.val_map50_ddil_ort) = +4.441 (n=3; s0 +3.61, s1 +4.60, s2 +5.12) ∈ [-∞, 5.0] | H05.md tavan (e): Δ̄(DDIL) > +5.0 |
| OK | esli_fark_fark | Δ̄(val_map50__paket_kaybi_p30) − Δ̄(val_map50__paket_kaybi_p50) [yolov8_dual_md_dilim − yolov8_dual_md] = -0.538 (n=3; s0 -0.66, s1 -0.17, s2 -0.78) ∈ [-∞, 3.0] | H05.md tavan (f) geometri tutarlılığı: Δ̄p30 − Δ̄p50 > +3 |
| OK | capraz_tavan | yolov8_dual_md_dilim.val_map50__ir_karartma=22.09 (n=3) − yolov8_rgb.val_map50=25.88 (n=3) = -3.79 ≤ 2.0 | H05.md tavan (c) IR karartma > 27.88 = RGB-only + 2 (ortalamalar; referans k3-yolo-v3) |
| OK | capraz_tavan | yolov8_dual_md_dilim.val_map50__rgb_karartma=30.37 (n=3) − yolov8_ir.val_map50=31.83 (n=3) = -1.46 ≤ 2.0 | H05.md tavan (c) RGB karartma > 33.83 = IR-only + 2 (ortalamalar; referans k3-yolo-v3) |
| OK | seed_aralik | yolov8_dual_md_dilim.val_tutma__paket_kaybi_p30 her seed [-∞, 0.95]: s0=0.9072, s1=0.8758, s2=0.9165 | H05.md tavan (a): herhangi bir seed'de > 0.95 |
| OK | seed_aralik | yolov8_dual_md_dilim.val_tutma__paket_kaybi_p50 her seed [-∞, 0.95]: s0=0.8692, s1=0.8288, s2=0.8637 | H05.md tavan (a): herhangi bir seed'de > 0.95 |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_paket_ort − yolov8_dual_md.val_map50_paket_ort) = +9.371 (n=3; s0 +8.15, s1 +9.97, s2 +10.00) ∈ [2.15, +∞] | H05.md ÖLDÜR (i): Δ̄(paket ort.) < MDE_paket 2.15 (formül ebeveyn_degerleri.MDE_paket) |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_ddil_ort − yolov8_dual_md.val_map50_ddil_ort) = +4.441 (n=3; s0 +3.61, s1 +4.60, s2 +5.12) ∈ [0.0, +∞] | H05.md ÖLDÜR (ii): Δ̄(DDIL) < 0 |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_karartma_ort − yolov8_dual_md.val_map50_karartma_ort) = -0.488 (n=3; s0 -0.93, s1 -0.77, s2 +0.24) ∈ [-2.0, +∞] | H05.md ÖLDÜR (iii): Δ̄(karartma ort.) < −2.0 (eşit bütçe bedelinin üst sınırı) |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50 − yolov8_dual_md.val_map50) = +0.323 (n=3; s0 -1.01, s1 -0.07, s2 +2.04) ∈ [-1.0, +∞] | H05.md ÖLDÜR (iv): Δ̄(temiz) < −1.0 (koruma) |
| OK | esli_oran | yolov8_dual_md_dilim.epoch_sure_sn / yolov8_dual_md.epoch_sure_sn = 30.95/30.88 = 1.002 (n=3) ∈ [-∞, 1.25] | H05.md ÖLDÜR (v): epoch_sure_sn > 1.25 × H01 |
| OK | esli_oran | yolov8_dual_md_dilim.gecikme_ms / yolov8_dual_md.gecikme_ms = 11.79/11.51 = 1.024 (n=3) ∈ [-∞, 1.5] | H05.md ÖLDÜR (v): gecikme_ms > 1.5 × H01 |
| OK | esli_fark | Δ̄(yolov8_dual_md_dilim.val_map50_bozulma_ort − yolov8_dual_md.val_map50_bozulma_ort) = +2.155 (n=3; s0 +1.59, s1 +2.27, s2 +2.60) ∈ [0.0, +∞] | H05.md TUT koşulu Δ̄(mPC) ≥ 0 (bilgi; durma sayacı: mPC < +1.0 → topic.md K5 kuralı) |
| OK | metrik_aralik | yolov8_dual_md_dilim.param_sayisi=4.362e+06 (n=3) ∈ [4362434, 4362434] | H05.md 'Yan etkiler' (değişmemeli) |
