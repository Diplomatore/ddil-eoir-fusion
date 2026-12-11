# H07 — RGB dalını COCO ile başlatıp baskınlığı kaydırmak (`yolov8_dual_rgbcoco`, `yolov8_dual_rgbcoco_md`, tanı `yolov8_rgb_coco`)

**Ebeveynden farkı (tek cümle):** dual YOLOv8n'nin RGB dalı (yaml katman 2–10) rastgele yerine COCO `yolov8n.pt`'nin `model.0–8`
tensörleriyle (BN istatistikleri dahil) başlatılır; geri kalan her şey ebeveynle aynı (Kol N ← taban `yolov8_dual`, Kol D ← H01
`yolov8_dual_md`, p_d 0.30). Tanı kolu: RGB-only YOLOv8n, Ultralytics'in standart COCO aktarımı (ebeveyn `yolov8_rgb`). Kart: `hipotezler/H07.md`
(KULLANICI ONAYLI, şef iletisi 2026-12-08).

## Dosyalar
| dosya | ne |
|---|---|
| `coco_agirlik.py` | `yolov8n.pt` getir + doğrula: sha256 `f59b3d83…c83b36` (6.549.796 bayt) PİNLİ; yerel `agirlik/yolov8n.pt` yoksa GitHub ultralytics/assets (v8.3.0, v8.2.0; ikisi bayt-aynı) indirilir; sha tutmazsa DURUR |
| `egit.py` | `cocotrainer_sinifi`: yalnız `get_model` ezilir. Dual: model ebeveynle aynı RNG durumunda kurulur, SONRA `model.{k}` → `model.{k+2}` (k 0–8) kopyalanır (şekil/eksik → DUR; RNG tüketilmez). Tanı: `model.load` (intersect). Kol D: H01 `mdtrainer_sinifi` taban (İÇE AKTARILIR). `h07_yukleme.json` |
| `birim_test.py` | Kart uygulama notu (1)–(5): katman 2–10 COCO ile bit-eşit (150 tensör, 75 BN istatistiği); diğer 355 tensör ebeveynle bit-eşit; RGB dalı çıktısı = COCO katman 8 (maks fark 0.0), IR kanalı etkilemez, kanal sırası ayırt edici; param 4.362.434; tanı 319/355 (yalnız sınıf dalı cv3 atlanır); duman: Kol N train_batch tabanla bayt-aynı, Kol D md_sayim + train_batch H01 ile bayt-aynı. Sonuç `duman/birim_test_sonuc.json` (GEÇTİ) |
| `on_kapi.py` | Kol D ön-kapısı (stdlib): `d0` manipülasyon kapısı; `d12` + D_s0 patoloji/tavan (a)–(e). Sabitler `kuyruk/k4-h07.beklenti.json` `on_kapi.sabitler` ile birebir |
| `varyant_kos.py` | Kol D satır sarmalayıcısı: ön-kapı → geçerse `scripts/rakip_kos.py` aynen; geçmezse eğitim yok, `ON_KAPI_IHLAL.json`, rc 3 |
| `beklenti_kuru_test.py` | Kapıların kuru testi (geçici kök, sahte koşumlar; 21/21 GEÇTİ) |

`scripts/rakip_kos.py` kolları: `--rakip yolov8_dual_rgbcoco | yolov8_dual_rgbcoco_md [--modalite-dropout 0.30] | yolov8_rgb_coco`.
Değerlendirme `yolov8_dual` / `yolov8_rgb` ile aynı yoldan. metrics.json ekleri: `h07_yuklenen_tensor`, `h07_agirlik_pin_ok`, dual kollarda
`val_baskinlik_D`. Mevcut kollar bayt-aynı (`varyantlar/h06_dilim_kapi/geriye_uyum_testi.py`).

## Kuyruk `kuyruk/k4-h07.jsonl` (12 satır, Colab L4, şef başlatır, `--kademeli`)
a1 duman ×3 → a2 N_s0 (patoloji kapısı, yerleşik) → a3 N_s1, N_s2, tanı s0–s2 → a4 Kol D s0 (`d0`), s1, s2 (`d12`).
**Kayma yoksa Kol D koşmaz:** ΔD_s0 = D(N_s0) − 0.285 ≤ −0.05, ya da n = 3'te ΔD̄ = ort D(N) − 0.319 ≤ −0.10; ikisi de tutmazsa
Kol D satırları eğitimsiz rc 3 döner (0 L4). **Sıra sapması (beyanlı):** kurtarma dalı (n = 3) ve tavan (d) aynı kuyrukta otomatik
çalışsın diye N_s1/N_s2 ve tanı kolu Kol D'den önce; seed, eşik ve bütçe değişmez.
Tahmini L4: duman ≈ 0.15 · N 3 × 0.95 · tanı 3 × 0.64 · Kol D 3 × 0.95 → ≈ 7.8 (tavan 8.5); Kol D atlanırsa ≈ 4.9.

## Yerel duman (GTX 1650, 2 ep, 320, AMP kapalı; `H07_DUMAN_DIR` enstrümanı)
`runs/20261208-125443_yolov8_dual_duman_yerel_s0` (karşılaştırma tabanı), `20261208-125630_yolov8_dual_rgbcoco_duman_yerel_s0`,
`20261208-125747_yolov8_dual_rgbcoco_md_duman_yerel_s0`, `20261208-125927_yolov8_rgb_coco_duman_yerel_s0` (hepsi rc 0).
```
env/.venv/Scripts/python.exe varyantlar/h07_baskinlik_rgbcoco/birim_test.py --duman-n runs/<N> --duman-taban runs/<taban> --duman-d runs/<D> --duman-h01 runs/20261207-065937_yolov8_dual_md_duman_yerel_s0 --duman-tani runs/<tanı>
```
