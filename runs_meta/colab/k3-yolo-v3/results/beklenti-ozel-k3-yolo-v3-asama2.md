# Özel Beklenti Kapısı (§6 tavan) — k3-yolo-v3 aşama 2 → **GEÇTİ**
*2026-12-06 20:17* · beklenti `k3-yolo-v3.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | capraz_tavan | yolov8_dual.val_map50__ir_karartma=9.11 (n=3) − yolov8_rgb.val_map50=25.88 (n=3) = -16.77 ≤ 2.0 | §6 tavan kuralı 1 |
| OK | capraz_tavan | yolov8_dual.val_map50__rgb_karartma=19.53 (n=3) − yolov8_ir.val_map50=31.83 (n=3) = -12.30 ≤ 2.0 | §6 tavan kuralı 1 |
| OK | metrik_aralik | yolov8_rgb.val_tutma__ir_karartma=1 (n=3) ∈ [0.999, 1.001] | mekanik: RGB-only model IR görmez → IR kararmasında temizle birebir aynı olmalı (yerel doğrulama 2026-11-23: 11.46=11.46) |
| OK | metrik_aralik | yolov8_ir.val_tutma__rgb_karartma=1 (n=3) ∈ [0.999, 1.001] | mekanik: IR-only model RGB görmez |
