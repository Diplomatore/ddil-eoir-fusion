# H02 — uzamsal güvenilirlik kapısı (`yolov8_dual_kapi`)

**Ebeveynden farkı (tek cümle):** H01 (`yolov8_dual_md`) ile aynı eğitim (aynı modalite-dropout, aynı maskeler); tek fark,
orta-füzyon modelinin katman 21/22/23'teki `Concat`'lerinin `Concat(w_rgb ⊙ F_rgb, w_ir ⊙ F_ir)` kapısıyla değiştirilmesi,
`[w_rgb, w_ir] = 2·σ(Conv1×1_{16→2}(SiLU(Conv3×3_{2C→16}(Concat(F_rgb, F_ir)))))`, son 1×1 sıfır başlangıçlı (w ≡ 1).
Kart: `hipotezler/H02.md`.

## Dosyalar
| dosya | ne |
|---|---|
| `moduller.py` | `UzamsalKapiConcat` (yalnız torch; ultralytics içe aktarmaz) ve `kapi_tak(model)`: kurulmuş `DetectionModel.model[21..23]`'ü yerinde değiştirir; kanal sayıları kurulmuş modelden okunur (64/128/256); `.f/.i/.type` eski katmandan; yeni katmanların ilk değeri `fork_rng` içinde (global RNG akışı H01 ile aynı); değişim öncesi/sonrası kopyalarda bit-eşitlik denemesi |
| `egit.py` | `KapiTrainer` = H01 `MDTrainer`'ından türer (H01 modülü `varyantlar.h01_modalite_dropout.egit` İÇE AKTARILIR, kopyalanmaz); yalnız `get_model`'i ezer. `_egit_rgbt.py` değişmeden aynı süreçte. Eğitim klasörüne `kapi_ozdeslik.json`; özdeşlik tutmazsa eğitim başlamaz |
| `degerlendir.py` | Ortak değerlendirici sarmalayıcısı: `--ek-modul varyantlar.h02_uzamsal_kapi.moduller` içe aktarılır (best.pt pickle sınıf yolu), sonra `scripts/rakip_degerlendir.py` **değiştirilmeden** aynı süreçte koşar. Kapının `kapi` alt modülüne ileri kanca → `degerlendirme/kapi_ozet.json` (mekanizma metriği: P3, `paket_kaybi_p50`, kayıp/sağlam dilim w oranı; kart eşiği < 0.5; düşen modaliteye göre ayrı) |
| `birim_test.py` | T1 özdeşlik (eval/train çıktısı + gradyanlar bit-eşit), T2 parametre, T3 dropout = H01 (aynı fonksiyon nesnesi + işlevsel), T4 yön (sentetik), T5 kayıp şerit yeniden üretimi, T6/T7 duman |
| `geriye_uyum_testi.py` | `scripts/rakip_kos.py` eski/yeni: mevcut kollarda (cft, yolov8_dual/rgb/ir, yolov8_dual_md) komutlar, `kosum_ayar.json`, `metrics.json` bayt-aynı; yeni kolun komutları |
| `beklenti_kuru_test.py` | `kuyruk/k4-h02.beklenti.json` kuru doğrulaması (sahte koşumlar, geçici kök; gerçek kapı betikleri) |
| `duman/` | yerel duman/test çıktıları (pakete girmez) |

`scripts/rakip_kos.py` kolu: `--rakip yolov8_dual_kapi [--modalite-dropout 0.30]`. metrics.json: H01 türetilmiş alanları +
`kapi_ozdeslik_maks_fark` (0 olmalı) + `val_kapi_orani_p3__paket_kaybi_p50`.

**Neden `rakip_degerlendir.py`'ye bayrak eklenmedi:** kartın uygulama notu `--ek-modul`'ü ortak değerlendiriciye önermişti. Colab'da
CFT kuyruğu (k3-cft-v2) aynı Drive klasöründen koşarken her koşum sonunda bu dosyayı çağırıyor; dosyayı koşum ortasında değiştirmemek
için bayrak sarmalayıcıda. Boru hattı, metrikler ve preds dosyaları aynı (`rakip_degerlendir.main()` aynen koşar).
**Sonraki analizler** (tur_tahlil, GF, kâhin maske ablasyonu) H02 best.pt'sini `degerlendir.py` üzerinden ya da önce
`import varyantlar.h02_uzamsal_kapi.moduller` yaparak yüklemeli.

## Parametre
BN kaynaşık (metrics.json `param_sayisi`): 4.362.434 → **4.491.608** (+129.174, %2.96; P3 18.482 + P4 36.914 + P5 73.778).
Ham (eğitim, BN ayrı): 4.369.890 → 4.499.064.

## Nasıl koşulur
Kuyruk (Colab L4; şef/kullanıcı başlatır): `colab/k4_h02.ipynb` → `kuyruk/k4-h02.jsonl` (+ `k4-h02.beklenti.json`).
Tek koşum:
```
python scripts/rakip_kos.py --rakip yolov8_dual_kapi --bolme sahne --seed 0 --epochs 100 --cache False --close-mosaic 0 --modalite-dropout 0.30 --run-dir {RUN_DIR}
```
Yerel duman + testler (GTX 1650; enstrüman `H02_DUMAN_DIR` ile açılır, eğitim davranışını değiştirmez):
```
H02_DUMAN_DIR=<WS>/varyantlar/h02_uzamsal_kapi/duman env/.venv/Scripts/python.exe SK/kosum.py --kok <WS> --varyant yolov8_dual_kapi_duman_yerel --seed 0 --gpu-zorunlu --asama 1 -- \
  <WS>/env/.venv/Scripts/python.exe scripts/rakip_kos.py --rakip yolov8_dual_kapi --bolme duman --seed 0 --epochs 2 --imgsz 320 --batch 8 --amp kapali --cache False --close-mosaic 0 --run-dir {RUN_DIR}
env/.venv/Scripts/python.exe varyantlar/h02_uzamsal_kapi/birim_test.py --run-dir runs/<duman run>
env/.venv/Scripts/python.exe varyantlar/h02_uzamsal_kapi/geriye_uyum_testi.py --eski <eski rakip_kos.py>
<uv-python> varyantlar/h02_uzamsal_kapi/beklenti_kuru_test.py
```
