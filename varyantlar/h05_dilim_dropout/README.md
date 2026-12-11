# H05 — dilim (blok) modlu modalite-dropout, eşit bütçe (`yolov8_dual_md_dilim`)

**Ebeveynden farkı (tek cümle):** H01 (`yolov8_dual_md`) ile aynı eğitim ve aynı u çekilişi; tek fark, bir modalitesi bozulan
görüntülerin yarısında (RGB 0.075 ≤ u < 0.15, IR 0.225 ≤ u < 0.30) tam sıfırlama yerine o modalitenin rastgele kare-blok ızgarasının
kısmen sıfırlanması (c ∈ {32, 48, 64} px, rastgele faz, hücre başına Bernoulli(q), q ~ U(0.2, 0.6)); toplam bozma 0.30 ve temiz 0.70
değişmez. Kart: `hipotezler/H05.md` (ONCELIK tur 3). Kapı (H02) YOK.

## Dosyalar
| dosya | ne |
|---|---|
| `egit.py` | `DilimTrainer` çatalın `DetectionTrainer`'ından türer (H01 `mdtrainer_sinifi` deseni), yalnız `preprocess_batch`'i ezer: `super().preprocess_batch` → H01 modülünün (`varyantlar.h01_modalite_dropout.egit`, İÇE AKTARILIR) `maskeler(B, seed, epoch, bi, 0.30)` çekilişi → dört bant → blok maskesi ikinci `torch.Generator` (tohum = H01 tohumu + 104729). `scripts/bozulma.py` içe aktarılmaz. `_egit_rgbt.py` değişmeden aynı süreçte. Eğitim klasörüne `md_sayim.json` (epoch başına mod sayımları, blok piksel oranı, tam genişlik bant sayısı) |
| `birim_test.py` | T1 aynı u / eşli küme (H01 s0/s1/s2 md_sayim, 100 ep, birebir), T2 oranlar (400k: dört mod 0.075, temiz 0.70), T3 blok geometrisi (20k maske: c, faz, q, hücre-içi sabitlik, piksel oranı [0.05, 0.75], CPU = CUDA), T4 tam genişlik bant < %1, T5 dokunmama (öteki modalite bayt aynı), T6 geriye uyum (pay = 0 → H01 ile bit-eşit; pay = 0.5 → blok olmayan görüntüler H01 ile bit-eşit), T7 küresel RNG, T8 bozulma içe aktarılmıyor, T9 kanal kimliği, T10/T11 duman |
| `geriye_uyum_testi.py` | `scripts/rakip_kos.py` eski (`duman/yedek/`) / yeni: mevcut kollarda (cft, yolov8_dual/rgb/ir, yolov8_dual_md, yolov8_dual_kapi) komutlar, `kosum_ayar.json`, `metrics.json` bayt-aynı; yeni kolun komutları ve alanları |
| `beklenti_uret.py` | `kuyruk/k4-h05.beklenti.json` ön-kayıt üreticisi (kart eşikleri AYNEN; sayısal sınırlar H01 metrics.json'larından formülle; dosya ya da k4-h05 koşumu varsa DURUR) |
| `beklenti_kuru_test.py` | beklenti dosyasının kuru doğrulaması (sahte koşumlar, geçici kök; gerçek `beklenti_kontrol.py` + `beklenti_ozel.py`) |
| `duman/` | yerel duman/test çıktıları + `yedek/` (değişiklik öncesi `rakip_kos.py`, `beklenti_ozel.py`, `defter_uret.py`, `paket_hazirla.py`, defterler; SHA256.txt). Pakete girmez |

`scripts/rakip_kos.py` kolu: `--rakip yolov8_dual_md_dilim [--modalite-dropout 0.30] [--dilim-pay 0.5]`. Değerlendirme `yolov8_dual`
ile aynı yoldan (`rakip_degerlendir.py` değişmedi; model sınıfı değişmediği için pickle sorunu yok). metrics.json: H01 türetilmiş alanları +
`val_map50_paket_p30_eksi_p50` (tavan (f)) + `md_*` sayaçları (`md_oran_{rgb,ir}_{tam,blok}`, `md_oran_temiz`, `md_ikisi_birden`,
`md_blok_piksel_orani_ort`, `md_tam_genislik_bant_orani`, `md_goruntu_toplam`). `scripts/beklenti_ozel.py`'ye geriye uyumlu yeni kural
türü `esli_fark_fark` (Δ̄(m1) − Δ̄(m2), tavan (f)).

## Nasıl koşulur
Kuyruk (Colab L4; şef/kullanıcı başlatır): `colab/k4_h05.ipynb` → `kuyruk/k4-h05.jsonl` (+ `k4-h05.beklenti.json`).
Tek koşum:
```
python scripts/rakip_kos.py --rakip yolov8_dual_md_dilim --bolme sahne --seed 0 --epochs 100 --cache False --close-mosaic 0 --modalite-dropout 0.30 --dilim-pay 0.5 --run-dir {RUN_DIR}
```
Yerel duman + testler (GTX 1650; enstrüman `H05_DUMAN_DIR` ile açılır, eğitim davranışını değiştirmez):
```
H05_DUMAN_DIR=<WS>/varyantlar/h05_dilim_dropout/duman env/.venv/Scripts/python.exe SK/kosum.py --kok <WS> --varyant yolov8_dual_md_dilim_duman_yerel --seed 0 --gpu-zorunlu --asama 1 -- \
  <WS>/env/.venv/Scripts/python.exe scripts/rakip_kos.py --rakip yolov8_dual_md_dilim --bolme duman --seed 0 --epochs 2 --imgsz 320 --batch 8 --amp kapali --cache False --close-mosaic 0 --modalite-dropout 0.30 --dilim-pay 0.5 --run-dir {RUN_DIR}
env/.venv/Scripts/python.exe varyantlar/h05_dilim_dropout/birim_test.py --run-dir runs/<duman run>
env/.venv/Scripts/python.exe varyantlar/h05_dilim_dropout/geriye_uyum_testi.py
<uv-python> varyantlar/h05_dilim_dropout/beklenti_kuru_test.py
```

## Beyan edilen küçük farklar
- (H01 ile aynı) Eğitimde sıfırlama mozaik/letterbox dolgusunu (114) da etkiler; değerlendirmede bozulma letterbox'tan önce uygulandığı için dolgu 114 kalır.
- Duman çözünürlüğünde (320) bir satırdaki hücre sayısı yarıya indiği için tam genişlik bant oranı daha yüksektir (sentetik %2.8, yerel duman 1/20); kartın < %1 ölçütü 640 içindir (sentetik %0.20) ve aşama 2/3 kapısında uygulanır.
- Duman akışında (n = 128) dört mod oranı kartın ±0.02 bandının biri için dışında (RGB blok 0.102); maskeler deterministik olduğu için Colab dumanı aynı değeri verir. Asıl oran ölçütü sentetik 400k (hepsi 0.075 ± 0.001) ve aşama 2/3 kapısı.

## H05-tamamlama — kuyruk `k4-h05b` (2026-12-09)
**Ebeveynden farkı:** yok (kod aynı); k4-h05'in s1/s2 satırları aynen, H05 kararı (ÖLDÜR (vi), n = 1) değişmez. Tetik: `hipotezler/BUDAMA.md` §2 madde 1.
- Üretici: `beklenti_uret_h05b.py` → `kuyruk/k4-h05b.jsonl` (a1 duman s0 · a2 s1 · a3 s2) + `kuyruk/k4-h05b.beklenti.json`. Değişiklik gerekçesi beklentinin `_degisiklik_gunlugu`'nda:
  tavan (b) UYARI (teşhis tahlil-H11-d1'de kapalı); s1 = patoloji kapısı (NaN, temiz ≥ H01 eşli − 3, epoch ≤ 75 s, param, md sayaçları) → ihlalde s2 başlamaz.
- Colab: `colab/k4_h05b.ipynb` + `colab/k4c-paket.zip` (k4b + yalnız ekleme; `bozulma.py`/`rakip_degerlendir.py` k4b sürümüne pinli).
- Sonra yerel: `varyantlar/h11_dolgu/h05t_hazirla.py` → `kuyruk/k4-h11-h05t.jsonl` (H11 dolgu ek değerlendirmesi, s1/s2).
