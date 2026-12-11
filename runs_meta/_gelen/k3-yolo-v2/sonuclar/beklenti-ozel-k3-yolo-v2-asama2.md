# Özel Beklenti Kapısı (§6 tavan) — k3-yolo-v2,k3-yolo-v2-devam1 aşama 2 → **GEÇTİ**
*2026-12-06 00:46* · beklenti `k3-yolo-v2.beklenti.json` · varyantlar: yolov8_dual_duman(n=1), yolov8_dual_kalib(n=1), yolov8_dual_onucus(n=3), yolov8_ir_duman(n=1), yolov8_ir_onucus(n=1), yolov8_rgb_duman(n=1), yolov8_rgb_onucus(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | capraz_tavan | yolov8_dual_onucus.val_map50__ir_karartma=4.17 (n=3) − yolov8_rgb_onucus.val_map50=14.66 (n=1) = -10.49 ≤ 2.0 | literatur-cipa §6 tavan kuralı 1: IR tamamen kararmışken füzyon ≤ RGB-only + 2.0 (M3FD füzyon kazancı rastgele bölmede +3…+4, Wan 2025 T11; sahne bölmesinde ≤0, DAMSDet T1) |
| OK | capraz_tavan | yolov8_dual_onucus.val_map50__rgb_karartma=13.70 (n=3) − yolov8_ir_onucus.val_map50=22.25 (n=1) = -8.55 ≤ 2.0 | §6 tavan kuralı 1 (RGB kararması ↔ IR-only) |
