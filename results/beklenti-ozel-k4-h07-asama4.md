# Özel Beklenti Kapısı (§6 tavan) — k4-h07,k4-h07-devam1,k3-yolo-v3 aşama 4 → **GEÇTİ**
*2026-12-09 09:45* · beklenti `k4-h07.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_dual_rgbcoco(n=3), yolov8_dual_rgbcoco_duman(n=1), yolov8_dual_rgbcoco_md(n=3), yolov8_dual_rgbcoco_md_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_coco(n=3), yolov8_rgb_coco_duman(n=1), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | seed_aralik | yolov8_dual_rgbcoco_md.val_map50 her seed [0.0, 43.7]: s0=36.67, s1=39.34, s2=38.58 | hypotheses/H07.md tavan (a), seed başı |
| OK | seed_aralik | yolov8_dual_rgbcoco.val_map50 her seed [0.0, 43.7]: s0=39.03, s1=36.55, s2=39.09 | hypotheses/H07.md tavan (a) |
| OK | seed_aralik | yolov8_rgb_coco.val_map50 her seed [0.0, 43.7]: s0=35.34, s1=34.65, s2=36.02 | hypotheses/H07.md tavan (a) |
| OK | seed_aralik | yolov8_dual_rgbcoco_md.val_tutma__paket_kaybi_p50 her seed [0.0, 0.95]: s0=0.7213, s1=0.6423, s2=0.6113 | hypotheses/H07.md tavan (c) |
| OK | seed_aralik | yolov8_dual_rgbcoco_md.val_tutma__paket_kaybi_p30 her seed [0.0, 0.95]: s0=0.7522, s1=0.7332, s2=0.7114 | hypotheses/H07.md tavan (c) |
| OK | seed_aralik | yolov8_dual_rgbcoco_md.val_map50_karartma_ort her seed [0.0, 33.83]: s0=30.69, s1=29.43, s2=31.19 | bilgi; tavan (b) karartma ort. tutma ≤ 0.92 on_kapi/tahlil betiğinde oran olarak |
| OK | capraz_tavan | yolov8_dual_rgbcoco_md.val_map50__ir_karartma=31.92 (n=3) − yolov8_rgb_coco.val_map50=35.33 (n=3) = -3.41 ≤ 2.0 | hypotheses/H07.md tavan (d) IR karartma ≤ tanı kolu temiz ort. + 2 |
| OK | seed_aralik | yolov8_dual_rgbcoco_md.val_map50__rgb_karartma her seed [0.0, 33.83]: s0=28.74, s1=29.05, s2=29.04 | hypotheses/H07.md tavan (d) RGB karartma ≤ IR-only + 2 |
