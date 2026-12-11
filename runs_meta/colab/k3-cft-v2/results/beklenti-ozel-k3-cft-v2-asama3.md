# Özel Beklenti Kapısı (§6 tavan) — k3-cft-v2,k3-yolo-v3 aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-07 21:32* · beklenti `k3-cft-v2.beklenti.json` · varyantlar: cft(n=3), yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| UYARI | capraz_tavan | cft.val_map50__ir_karartma=32.62 (n=3) − yolov8_rgb.val_map50=25.88 (n=3) = +6.74 > 2.0 → GÖRÜLMEMİŞ KADAR İYİ: bozulma uygulanmıyor/sızıntı/kol karışması soruşturması | §6 tavan kuralı 1 (IR kararmasında füzyon ≤ RGB-only YOLOv8 + 2). UYARI düzeyi: CFT (yolov5l, COCO ön-eğitimli, 206M param) ile YOLOv8n (ön-eğitimsiz, 3M) aynı omurga değil; aşılırsa İNCELE (bozulma CFT girdisine uygulanıyor mu?) |
| OK | capraz_tavan | cft.val_map50__rgb_karartma=9.61 (n=3) − yolov8_ir.val_map50=31.83 (n=3) = -22.23 ≤ 2.0 | §6 tavan kuralı 1 (RGB kararması ↔ IR-only); UYARI gerekçesi yukarıdaki gibi |
| OK | metrik_aralik | cft.val_rpc=0.5059 (n=3) ∈ [0.0, 0.95] | Michaelis vd. 2019: standart dedektörler bozulmada temizin %30-60'ına iner; dropout'suz CFT'nin 8 senaryo ortalamasında %95 üstü tutması beklenmez |
