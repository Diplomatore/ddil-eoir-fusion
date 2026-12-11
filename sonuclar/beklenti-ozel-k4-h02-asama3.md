# Özel Beklenti Kapısı (§6 tavan) — k4-h02,k4-h01,k3-yolo-v3 aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-08 06:17* · beklenti `k4-h02.beklenti.json` · varyantlar: yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_dual_kapi(n=1), yolov8_dual_kapi_duman(n=1), yolov8_dual_md(n=3), yolov8_dual_md_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | capraz_tavan | yolov8_dual_kapi.val_map50_ddil_ort=22.34 (n=1) − yolov8_dual_md.val_map50_ddil_ort=24.17 (n=3) = -1.83 ≤ 8.0 | H02.md tavan (c): Δ DDIL (H01'e göre) > +8 — Δ̄ (3 seed, seed-eşli: aynı seed kümesi {0,1,2} → ort farkı = Δ̄); referans k4-h01 |
| OK | capraz_tavan | yolov8_dual_kapi.val_map50=35.01 (n=1) − yolov8_dual_md.val_map50=35.03 (n=3) = -0.02 ≤ 3.0 | H02.md tavan (d): Δ temiz > +3 (cipa §6 kural 4) — Δ̄; referans k4-h01. Tek seed farkı (ör. s1 tipi +3.85) bunu TETİKLEMEZ (tur-1 dersi) |
| OK | capraz_tavan | yolov8_dual_kapi.val_map50__ir_karartma=21.00 (n=1) − yolov8_rgb.val_map50=25.88 (n=3) = -4.88 ≤ 2.0 | H02.md tavan (b) IR karartma > 27.88 = RGB-only 25.88 + 2 (cipa §6 kural 1; ortalamalar); referans k3-yolo-v3 |
| OK | capraz_tavan | yolov8_dual_kapi.val_map50__rgb_karartma=31.98 (n=1) − yolov8_ir.val_map50=31.83 (n=3) = +0.15 ≤ 2.0 | H02.md tavan (b) RGB karartma > 33.83 = IR-only 31.83 + 2 (cipa §6 kural 1; ortalamalar); referans k3-yolo-v3 |
| OK | metrik_aralik | yolov8_dual_kapi.val_tutma__paket_kaybi_p50=0.4716 (n=1) ∈ [0.0, 0.95] | H02.md tavan (a) (cipa §6 kural 2), 3-seed ortalaması |
| OK | metrik_aralik | yolov8_dual_kapi.val_tutma__paket_kaybi_p30=0.5671 (n=1) ∈ [0.0, 0.95] | H02.md tavan (a) (cipa §6 kural 2), 3-seed ortalaması |
| OK | metrik_aralik | yolov8_dual_kapi.param_sayisi=4.492e+06 (n=1) ∈ [4491608, 4491608] | H02.md 'Yan etkiler' (≈ 4.49 M); birim_test T2 |
| OK | metrik_aralik | yolov8_dual_kapi.epoch_sure_sn=31.86 (n=1) ∈ [1, 46.315] | H02.md ÖLDÜR (iv): epoch_sure_sn > 1.5 × H01 (3-seed ort. 30.8767 → 46.315). Karar kuralı → seviye UYARI (bilgi); kararı deney-tahlilci verir |
| OK | metrik_aralik | yolov8_dual_kapi.gecikme_ms=13.22 (n=1) ∈ [0, 17.2714] | H02.md ÖLDÜR (iv): gecikme_ms > 1.5 × H01 (3-seed ort. 11.5143 → 17.2714). Karar kuralı → UYARI; kararı deney-tahlilci verir |
| UYARI | metrik_aralik | yolov8_dual_kapi.gecikme_ms=13.22 (n=1) ∉ [0, 13.1] | H02.md 'Yan etkiler': gecikme_ms hedef ≤ 13.1 (ebeveyn ≈ 11.9) |
