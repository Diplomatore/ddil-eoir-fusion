# Özel Beklenti Kapısı (§6 tavan) — k4-h02b,k4-h02,k4-h01,k3-yolo-v3 aşama 3 → **GEÇTİ**
*2026-12-08 14:10* · beklenti `k4-h02b.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_dual_kapi(n=3), yolov8_dual_kapi_duman(n=2), yolov8_dual_md(n=3), yolov8_dual_md_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | seed_aralik | yolov8_dual_kapi.val_tutma__paket_kaybi_p50 her seed [0.0, 0.95]: s0=0.4716, s1=0.5656, s2=0.5908 | H02.md tavan (a) (cipa §6 kural 2), seed başına |
| OK | seed_aralik | yolov8_dual_kapi.val_tutma__paket_kaybi_p30 her seed [0.0, 0.95]: s0=0.5671, s1=0.6463, s2=0.6556 | H02.md tavan (a), seed başına |
| OK | capraz_tavan | yolov8_dual_kapi.val_map50__ir_karartma=22.94 (n=3) − yolov8_rgb.val_map50=25.88 (n=3) = -2.94 ≤ 2.0 | H02.md tavan (b) IR karartma > RGB-only + 2 = 27.88; referans k3-yolo-v3 |
| OK | capraz_tavan | yolov8_dual_kapi.val_map50__rgb_karartma=30.93 (n=3) − yolov8_ir.val_map50=31.83 (n=3) = -0.90 ≤ 2.0 | H02.md tavan (b) RGB karartma > IR-only + 2 = 33.83; referans k3-yolo-v3 |
| OK | esli_fark | Δ̄(yolov8_dual_kapi.val_map50_ddil_ort − yolov8_dual_md.val_map50_ddil_ort) = -0.323 (n=3; s0 -2.12, s1 +1.88, s2 -0.73) ∈ [-∞, 8.0] | H02.md tavan (c) Δ̄ DDIL > +8 (seed-eşli, s0 k4-h02 + s1/s2 k4-h02b; ebeveyn k4-h01) |
| OK | esli_fark | Δ̄(yolov8_dual_kapi.val_map50 − yolov8_dual_md.val_map50) = +0.559 (n=3; s0 -0.27, s1 +0.61, s2 +1.34) ∈ [-∞, 3.0] | H02.md tavan (d) Δ̄ temiz > +3 (cipa §6 kural 4) |
| OK | esli_fark | Δ̄(yolov8_dual_kapi.val_map50 − yolov8_dual_md.val_map50) = +0.559 (n=3; s0 -0.27, s1 +0.61, s2 +1.34) ∈ [-3.0, +∞] | patoloji bilgisi: temiz çöküşü (ONCELIK K.1 's0 kapısı keşifte yalnız patoloji') — H06 etkileşim hücresi için |
