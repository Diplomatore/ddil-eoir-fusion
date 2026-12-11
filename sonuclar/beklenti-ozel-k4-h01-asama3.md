# Özel Beklenti Kapısı (§6 tavan) — k4-h01,k3-yolo-v3 aşama 3 → **GEÇTİ**
*2026-12-07 07:39* · beklenti `k4-h01.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_dual_md(n=3), yolov8_dual_md_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | capraz_tavan | yolov8_dual_md.val_map50__ir_karartma=22.38 (n=3) − yolov8_rgb.val_map50=25.88 (n=3) = -3.51 ≤ 2.0 | H01.md tavan (a) / cipa §6 kural 1 — referans RGB-only k3-yolo-v3'te (defter hücre 6: --kuyruklar k4-h01,k3-yolo-v3) |
| OK | capraz_tavan | yolov8_dual_md.val_map50__rgb_karartma=31.06 (n=3) − yolov8_ir.val_map50=31.83 (n=3) = -0.78 ≤ 2.0 | H01.md tavan (b) / cipa §6 kural 1 |
| OK | capraz_tavan | yolov8_dual_md.val_map50_ddil_ort=24.17 (n=3) − yolov8_dual.val_map50_ddil_ort=15.16 (n=3) = +9.02 ≤ 12.0 | H01.md tavan (d) Δ̄ DDIL > +12 (aynı seed kümesi {0,1,2} → ort farkı = seed-eşli Δ̄; aşama 3 bitince 3 seed) |
| OK | capraz_tavan | yolov8_dual_md.val_map50=35.03 (n=3) − yolov8_dual.val_map50=32.67 (n=3) = +2.37 ≤ 3.0 | H01.md tavan (e) Δ̄ temiz > +3 |
| OK | metrik_aralik | yolov8_dual_md.epoch_sure_sn=30.88 (n=3) ∈ [1, 38.5] | H01.md 'Yan etkiler': epoch_sure_sn ebeveyn 30.8 s; > 1.25× (38.5 s) ise uyarı |
| OK | metrik_aralik | yolov8_dual_md.param_sayisi=4.362e+06 (n=3) ∈ [4362434, 4362434] | H01.md 'Yan etkiler' |
