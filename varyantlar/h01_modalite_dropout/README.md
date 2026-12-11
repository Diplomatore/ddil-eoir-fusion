# H01 — modalite-dropout (`yolov8_dual_md`)

**Ebeveynden farkı (tek cümle):** `yolov8_dual` ile aynı eğitim; tek fark, eğitimde her ön-işlenmiş (mozaik sonrası)
görüntüde bağımsız olarak %15 olasılıkla RGB kanallarının (0:3), %15 olasılıkla IR kanalının (3) sıfırlanması
(p_d = 0.30; iki modalite aynı görüntüde asla birlikte sıfırlanmaz). Kart: `hipotezler/H01.md`.

## Dosyalar
| dosya | ne |
|---|---|
| `egit.py` | `scripts/_egit_rgbt.py`'yi DEĞİŞTİRMEDEN aynı süreçte çağırır; çatalın `Model.train`'ini sarıp `trainer=MDTrainer` verir. `MDTrainer` çatalın `DetectionTrainer`'ından türer, yalnız `preprocess_batch`'i ezer. RNG: batch başına `torch.Generator`, tohum = f(seed, epoch, batch) → global RNG akışı ebeveynle aynı. Eğitim klasörüne `md_sayim.json` (epoch başına sıfırlama sayıları) yazar |
| `birim_test.py` | T1 oran (200.000 sentetik), T2 kanal kimliği (çatalın `_merge_channels` + `Format._format_img`), T3 duman enstrümanı (değişmezler, doğrulayıcıda dropout yok), T4 duman metrics.json |
| `duman/` | yerel duman çıktıları (pakete girmez): `birim_test_sonuc.json`, `birim_sayim.json`, `birim_validator.json`, `ilk_batch.png`, `ir_ornek_batch.png` |

`scripts/rakip_kos.py` kolu: `--rakip yolov8_dual_md [--modalite-dropout 0.30]`. Değerlendirme `rakip_degerlendir.py --rakip yolov8_dual`
ile aynı yoldan. Yalnız bu kolda `metrics.json`'a türetilmiş alanlar eklenir: `val_map50_karartma_ort`, `val_map50_paket_ort`,
`val_map50_gorulmemis_ort` (kart: s0 kapısı ve "eğitimde görülmemiş bozulma ort."). Mevcut kolların komutları, `kosum_ayar.json`'u
ve `metrics.json`'u bayt düzeyinde aynıdır (eski/yeni karşılaştırma testi, 2026-12-07).

## Nasıl koşulur
Kuyruk (Colab L4; şef/kullanıcı başlatır): `colab/k4_h01.ipynb` → `kuyruk/k4-h01.jsonl` (+ `k4-h01.beklenti.json`).
Tek koşum:
```
python scripts/rakip_kos.py --rakip yolov8_dual_md --bolme sahne --seed 0 --epochs 100 --cache False --close-mosaic 0 --modalite-dropout 0.30 --run-dir {RUN_DIR}
```
Yerel duman + birim test (GTX 1650; enstrüman `H01_DUMAN_DIR` ile açılır, eğitim davranışını değiştirmez):
```
H01_DUMAN_DIR=<WS>/varyantlar/h01_modalite_dropout/duman python SK/kosum.py --kok <WS> --varyant yolov8_dual_md_duman_yerel --seed 0 --gpu-zorunlu --asama 1 -- \
  <WS>/env/.venv/Scripts/python.exe scripts/rakip_kos.py --rakip yolov8_dual_md --bolme duman --seed 0 --epochs 2 --imgsz 320 --batch 8 --amp kapali --cache False --close-mosaic 0 --run-dir {RUN_DIR}
python varyantlar/h01_modalite_dropout/birim_test.py --run-dir runs/<duman run>
```

## Beyan edilen küçük fark
Eğitimde sıfırlama letterbox dolgusunu (114) da sıfırlar; değerlendirmedeki karartma letterbox'tan önce uygulandığı için dolgu 114 kalır.
