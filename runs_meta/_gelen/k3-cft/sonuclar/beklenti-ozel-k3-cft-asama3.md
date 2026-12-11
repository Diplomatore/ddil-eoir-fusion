# Özel Beklenti Kapısı (§6 tavan) — k3-cft,k3-yolo-v3 aşama 3 → **GEÇTİ (uyarılı)**
*2026-12-06 22:26* · beklenti `k3-cft.beklenti.json` · varyantlar: cft_duman(n=1), cft_onucus(n=2), yolov8_dual(n=3), yolov8_dual_duman(n=1), yolov8_ir(n=3), yolov8_ir_duman(n=1), yolov8_rgb(n=3), yolov8_rgb_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| UYARI | capraz_tavan | veri yok: cft.val_map50__ir_karartma (n=0) / yolov8_rgb.val_map50 (n=3) | §6 tavan kuralı 1 (IR kararmasında füzyon ≤ RGB-only YOLOv8 + 2). UYARI düzeyi: CFT (yolov5l, COCO ön-eğitimli, 206M param) ile YOLOv8n (ön-eğitimsiz, 3M) aynı omurga değil; aşılırsa İNCELE (bozulma CFT girdisine uygulanıyor mu?) |
| UYARI | capraz_tavan | veri yok: cft.val_map50__rgb_karartma (n=0) / yolov8_ir.val_map50 (n=3) | §6 tavan kuralı 1 (RGB kararması ↔ IR-only); UYARI gerekçesi yukarıdaki gibi |
| UYARI | metrik_aralik | veri yok: cft.val_rpc | Michaelis vd. 2019: standart dedektörler bozulmada temizin %30-60'ına iner; dropout'suz CFT'nin 8 senaryo ortalamasında %95 üstü tutması beklenmez |
