# Özel Beklenti Kapısı (§6 tavan) — k4-h05,k4-h01,k3-yolo-v3 aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-08 10:56* · beklenti `k4-h05.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_dual_md(n=3), yolov8_dual_md_dilim(n=1), yolov8_dual_md_dilim_duman(n=1), yolov8_dual_md_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50_paket_ort / yolov8_dual_md.val_map50_paket_ort seed ['1', '2'] (eşli n=1, en az 3) | H05.md tavan (b): Δ̄(paket ort.) > +8.0 |
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50 / yolov8_dual_md.val_map50 seed ['1', '2'] (eşli n=1, en az 3) | H05.md tavan (d): Δ̄(temiz) > +3 (tek seed farkı tetiklemez — tur-1 dersi) |
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50_ddil_ort / yolov8_dual_md.val_map50_ddil_ort seed ['1', '2'] (eşli n=1, en az 3) | H05.md tavan (e): Δ̄(DDIL) > +5.0 |
| UYARI | esli_fark_fark | veri eksik: yolov8_dual_md_dilim / yolov8_dual_md val_map50__paket_kaybi_p30, val_map50__paket_kaybi_p50 seed ['1', '2'] (eşli n=1, en az 3) | H05.md tavan (f) geometri tutarlılığı: Δ̄p30 − Δ̄p50 > +3 |
| OK | capraz_tavan | yolov8_dual_md_dilim.val_map50__ir_karartma=21.00 (n=1) − yolov8_rgb.val_map50=25.88 (n=3) = -4.88 ≤ 2.0 | H05.md tavan (c) IR karartma > 27.88 = RGB-only + 2 (ortalamalar; referans k3-yolo-v3) |
| OK | capraz_tavan | yolov8_dual_md_dilim.val_map50__rgb_karartma=30.38 (n=1) − yolov8_ir.val_map50=31.83 (n=3) = -1.46 ≤ 2.0 | H05.md tavan (c) RGB karartma > 33.83 = IR-only + 2 (ortalamalar; referans k3-yolo-v3) |
| UYARI | seed_aralik | veri eksik: yolov8_dual_md_dilim.val_tutma__paket_kaybi_p30 seed ['1', '2'] (n=1, en az 3) | H05.md tavan (a): herhangi bir seed'de > 0.95 |
| UYARI | seed_aralik | veri eksik: yolov8_dual_md_dilim.val_tutma__paket_kaybi_p50 seed ['1', '2'] (n=1, en az 3) | H05.md tavan (a): herhangi bir seed'de > 0.95 |
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50_paket_ort / yolov8_dual_md.val_map50_paket_ort seed ['1', '2'] (eşli n=1, en az 3) | H05.md ÖLDÜR (i): Δ̄(paket ort.) < MDE_paket 2.15 (formül ebeveyn_degerleri.MDE_paket) |
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50_ddil_ort / yolov8_dual_md.val_map50_ddil_ort seed ['1', '2'] (eşli n=1, en az 3) | H05.md ÖLDÜR (ii): Δ̄(DDIL) < 0 |
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50_karartma_ort / yolov8_dual_md.val_map50_karartma_ort seed ['1', '2'] (eşli n=1, en az 3) | H05.md ÖLDÜR (iii): Δ̄(karartma ort.) < −2.0 (eşit bütçe bedelinin üst sınırı) |
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50 / yolov8_dual_md.val_map50 seed ['1', '2'] (eşli n=1, en az 3) | H05.md ÖLDÜR (iv): Δ̄(temiz) < −1.0 (koruma) |
| UYARI | esli_oran | veri eksik: yolov8_dual_md_dilim.epoch_sure_sn / yolov8_dual_md.epoch_sure_sn seed ['1', '2'] (eşli n=1, en az 3) | H05.md ÖLDÜR (v): epoch_sure_sn > 1.25 × H01 |
| UYARI | esli_oran | veri eksik: yolov8_dual_md_dilim.gecikme_ms / yolov8_dual_md.gecikme_ms seed ['1', '2'] (eşli n=1, en az 3) | H05.md ÖLDÜR (v): gecikme_ms > 1.5 × H01 |
| UYARI | esli_fark | veri eksik: yolov8_dual_md_dilim.val_map50_bozulma_ort / yolov8_dual_md.val_map50_bozulma_ort seed ['1', '2'] (eşli n=1, en az 3) | H05.md TUT koşulu Δ̄(mPC) ≥ 0 (bilgi; durma sayacı: mPC < +1.0 → topic.md K5 kuralı) |
| OK | metrik_aralik | yolov8_dual_md_dilim.param_sayisi=4.362e+06 (n=1) ∈ [4362434, 4362434] | H05.md 'Yan etkiler' (değişmemeli) |
