# Özel Beklenti Kapısı (§6 tavan) — k3-yolo-v2,k3-yolo-v2-devam1 aşama 4 → **GEÇTİ (uyarılı)**
*2026-12-06 00:46* · beklenti `k3-yolo-v2.beklenti.json` · varyantlar: yolov8_dual_duman(n=1), yolov8_dual_kalib(n=1), yolov8_dual_onucus(n=3), yolov8_ir_duman(n=1), yolov8_ir_onucus(n=1), yolov8_rgb_duman(n=1), yolov8_rgb_onucus(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| UYARI | capraz_tavan | veri yok: yolov8_dual.val_map50__ir_karartma (n=0) / yolov8_rgb.val_map50 (n=0) | §6 tavan kuralı 1 |
| UYARI | capraz_tavan | veri yok: yolov8_dual.val_map50__rgb_karartma (n=0) / yolov8_ir.val_map50 (n=0) | §6 tavan kuralı 1 |
| UYARI | metrik_aralik | veri yok: yolov8_rgb.val_tutma__ir_karartma | mekanik: RGB-only model IR görmez → IR kararmasında temizle birebir aynı olmalı (yerel doğrulama 2026-11-23: 11.46=11.46) |
| UYARI | metrik_aralik | veri yok: yolov8_ir.val_tutma__rgb_karartma | mekanik: IR-only model RGB görmez |
