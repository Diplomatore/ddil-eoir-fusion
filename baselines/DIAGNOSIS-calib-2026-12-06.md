# TEŞHİS — K3 kalibrasyon replikasyon kapısı KIRMIZI (yolov8_dual_kalib s0)

*rakip-kurucu, teşhis modu · 2026-12-06 · rakip kodu (`baselines/cft/`, `baselines/yolov11rgbt/`) DEĞİŞTİRİLMEDİ · hiçbir uzun koşum başlatılmadı*

## 0. Sonuç kutusu

| | |
|---|---|
| **Kök neden** | **`cache='ram'` + çatal hatası.** YOLOv11-RGBT çatalı (Ultralytics 8.3.75 tabanı) upstream'in **8.3.129 düzeltmesini (PR #20474, "full dataset buffer with `cache="ram"`", 2025-05-08)** içermiyor. Bizim Colab varsayılanımız `cache='ram'` idi (KURULUM P10, "yalnız hız / nötr" diye yanlış sınıflanmıştı). Bu ayarla mozaik eşleri **300 epoch boyunca sabit ~128 görüntülük tampondan** seçildi: her mozaiğin 3/4'ü, 3.360 eğitim görüntüsünün %3,8'inden geldi. Wan vd. 2025, literatürdeki 81.16'yı `cache=False` ile üretmiş. |
| **Güven** | **Yüksek (~%85–90).** Mekanizma kodla ve ampirik sayımla gösterildi. İmzası eğitim/doğrulama kayıplarında birebir görülüyor. Diğer bütün açıklamalar (ön-eğitim, veri/etiket, değerlendirici, bölme, kanal sırası, kod kayması) doğrudan testle dışlandı. Kalan belirsizlik: nedensellik henüz bir A/B koşumuyla kapatılmadı (kuyruk `k3-teshis-v1`, aşama 2). |
| **Önerilen karar** | **Düzelt + tekrar** (SARI'ya geçme yok). Düzeltme ucuz ve kesin: `cache=False` (Wan'ın birebir ayarı). Kalibrasyon v2 geçerse sahne tam koşumları da `cache=False` (ya da aynı anlama gelen `cache='disk'`) ile yeni kuyrukta koşulur. |
| **Maliyet** | `k3-teshis-v1` ≈ **5,0 L4-sa** (4,4–6,2): kurulum 0,4 + duman 0,03 + A/B 2×30 ep ≈ 0,7 + kalibrasyon v2 300 ep ≈ 3,8. Yan etki: `cache=False` ile YOLO epoch'ları ~%25–40 yavaşlar. Sahne aşama 4 tahmini ≈6,3 → ≈8–9,6 L4-sa olur; `cache='disk'` bu farkın çoğunu geri alır (§7). |

## 1. Olgu ve başlangıçta dışlananlar
`runs/20261205-215217_yolov8_dual_kalib_s0` (Colab L4): yolov8n-RGBT-midfusion, lit8020 (3360/840, seed 0), 640, b16, 300 ep, SGD lr0 0.01, pretrained=False,
AMP, `cache=ram`, `close_mosaic=10`. pycocotools 73.85 / 48.24; çatal içi 74.44 / 48.92 (en iyi ep 285). Kabul aralığı [78.1, 82.76].
Şefin dışladıkları (RGB–IR eşleşmesi, etiket görselleri, değerlendirici farkı, yakınsama, kutu sayıları) bu teşhiste ayrıca doğrulandı (§3).

## 2. Ayırt edici kanıtlar (bu teşhiste üretildi)

| # | test | sonuç | ne gösterir |
|---|---|---|---|
| K1 | Wan'ın **yayımlanan** checkpoint'i `M3FD-yolov8n-RGBT-midfusion-e300-16-.pt` (repo README → Google Drive `14T2OaLA…`, id `1d3WKaT8…`; sha256 `ab4165af…`) güvenli (sınıf saplayan) unpickle | `train_metrics` mAP50 **0.81155** / mAP50-95 **0.55324** = Tablo 11'deki 81.16/55.32. `train_args`: model=`yolov8n-RGBT-midfusion.yaml`, `pretrained=True` (bool), epochs 300, batch 16, imgsz 640, SGD, lr0 0.01, seed 0, deterministic, amp, **`cache=False`**, **`close_mosaic=0`**, workers 8, use_simotm RGBT, channels 4, data `M3FD_lanyun.yaml` | Literatür değerini üreten ayarın kendisi. Bizden farkı yalnız **cache**, **close_mosaic** ve bölme listesi |
| K2 | Aynı Drive'daki Wan bölme json'ları (`M3FD_train.json` 3360 / `M3FD_test.json` 840) ↔ lit8020 | Etiketler kutu düzeyinde **34.402/34.408** aynı. Wan testinin RGB pHash≤4 yakın-kopya oranı **%43,1**, lit8020'de **%41,7**. ID±1 komşusu train'de olan: 794/840 ve 804/840 | Bölme ikisinde de rastgele ve sızıntılı; sızıntı düzeyi aynı → açığı bölme açıklamaz |
| K3 | **Wan ağırlığı + bizim veri/etiket/okuma hattı + Wan'ın test bölmesi** (çatal `val`, yerel GTX 1650) | **80.90 / 55.34** (rapor 81.16 / 55.32) | Veri, etiket dönüşümü, RGB/IR okuma ve değerlendirme hattımız literatür sayısını yeniden üretiyor |
| K4 | **İki modelin de eğitiminde olmayan aynı 165 kare** (Wan test ∩ lit8020 test) | Wan dual **82.24**, biz dual **74.22** (Δ = 8.0). Wan **yalnız-RGB** 78.79 | Fark, eğitilen modelin kalitesinde; değerlendirme kümesinde değil. Bizim füzyon modelimiz Wan'ın tek-modalite modelinden bile zayıf |
| K5 | Eğitim eğrisi, epoch epoch (Wan `train_results` ↔ bizim `results.csv`) | Eğitim kaybı (box/cls) bizde **yarı yarıya düşük**: ep200 0.457/0.278 vs 0.886/0.488. Doğrulama kaybı bizde **yüksek**: ep200 1.047/0.538 vs 0.965/0.491. mAP50 açığı ep10'dan itibaren var: 31.1 vs 43.5 (ep10), 55.3 vs 70.3 (ep50), 73.3 vs 80.0 (ep200). **close_mosaic devreye girince (ep291) eğitim kaybımız 0.398 → 0.983'e sıçrıyor**; Wan'ınki aynı noktada 0.80 | Klasik "eğitim kolaylaştı, genelleme bozuldu" imzası. Mozaik eğitim dağılımımız tam veri dağılımından çok daha kolay ve dar → K6 |
| K6 | Mozaik eş-seçim sayımı (çatal kodu değiştirilmeden, sahne train'in %25'i = 737 görüntü, 1500 örnek; `scripts/diagnosis/mozaik_tampon.py`) | `cache='ram'`: tampon 127 görüntü, seçilen **farklı eş = 127**, eşlerin **%100'ü sabit tampondan**. `cache=False`: **623 farklı eş**, tampon dönüyor | Kök neden mekanizması doğrudan gösterildi |

**Mekanizma (kod):** `ultralytics/data/base.py:99`: `max_buffer_length = min(ni, batch*8, 1000)` = 128.
`base.py:283-293`: görüntü yalnız RAM'de yokken yüklenir ve tampona eklenir (`self.buffer.append(i)`, satır 287); `cache != "ram"` ise eski
görüntü bellekten atılır (satır 290). `base.py:295`: RAM önbelleğinde görüntü zaten varsa tampona **dokunmadan** döner. `cache_images()` ön yüklemesi
sonunda tampon son 128 görüntüde **donar**. `augment.py:3128-3131`: `Mosaic.get_indexes(buffer=True)` her zaman
`random.choices(list(self.dataset.buffer), k=3)` çağırır. Upstream bu durumu 8.3.129'da `self.buffer_enabled = self.dataset.cache != "ram"` ile düzeltti
(PR #20474). Çatal 2025-12-15 commit'inde bile bu satırı içermiyor. Upstream 8.3.40'ta (venv'deki pip sürümü) de düzeltme yok, yani hata
8.3.129 öncesi Ultralytics'in tamamında var. Wan `cache=False` kullandığı için hatadan etkilenmemiş.

## 3. Hipotezler

### H-a — Wan 2025 T11 gerçekten ön-eğitimsiz mi? Hiperparametreler neler?
**Kanıt.** Makale arXiv **2506.14696 v2** doğrulandı (repo içinde `baselines/yolov11rgbt/YOLOv11-RGBT-2506.14696_v2.pdf`). §4.3 (PDF s.10): "batch size of 16 …
640×640 … Models in other frameworks were trained for 300 epochs … workers were set to 8". §4.4 (s.11): Tablo 2–5 (FLIR) "trained without pre-trained
weights". Sınırlılıklar (s.24): "this paper only did the pre-training weight (from COCO) transfer training … of YOLOv11 … the other models only provide
the experimental results without pre-training weights". Tablo 11 başlığında ön-eğitim ifadesi yok (s.20). **Kesin kanıt checkpoint'te (K1):**
`train_args.model` bir yaml. `pretrained=True` (bool) yaml'dan kurulan modele ağırlık yüklemez: `engine/model.py:806` `get_model(weights=self.model if self.ckpt else None)`,
`engine/trainer.py:582` yalnız `str/Path` ise yükler. `model.load()` çağrılsaydı `model.py:381` `pretrained` alanına yolu yazardı. Karşılaştırma:
Wan'ın COCO'lu koşumu `M3FD-yolo11n-RGBT-midfussion-e300-16-pretrained-.pt` → `pretrained='yolo11n-RGBT-midfussion.pt'` (metin).

| ayar | Wan T11 checkpoint (`train_args`) | bizim kalib s0 | fark |
|---|---|---|---|
| model | `v8-RGBT/yolov8n-RGBT-midfusion.yaml` (ch 4, scale n) | aynı (4.36 M param, fused) | yok |
| ön-eğitim | yok (yaml, `pretrained=True` bool → etkisiz) | yok (`pretrained=False`) | yok |
| epochs / batch / imgsz | 300 / 16 / 640 | 300 / 16 / 640 | yok |
| optimizer, lr0, lrf, momentum, wd, warmup | SGD, 0.01, 0.01, 0.937, 5e-4, 3.0 | aynı (lr çizelgesi epoch epoch aynı: pg0 0.0701→0.000133) | yok |
| seed / deterministic / AMP | 0 / True / True | 0 / True / True | yok |
| use_simotm / channels / IR okuma | RGBT / 4 / IR `IMREAD_GRAYSCALE` 1 kanal | aynı | yok |
| augmentasyon (mosaic, hsv, translate, scale, fliplr, erasing, brightness) | 1.0, .015/.7/.4, .1, .5, .5, .4, .2 | aynı | yok |
| **close_mosaic** | **0** (örnek betik `train_RGBT.py` 10 diyor) | **10** | VAR (küçük, §H-e2) |
| **cache** | **False** | **ram** | **VAR → kök neden (H-e1)** |
| workers | 8 | 8 | yok |
| veri | `M3FD_lanyun.yaml` = yayımlanan `M3FD_train/test.json` bölmesi | lit8020 (seed 0) | liste farklı, sızıntı ve etiket aynı (K2) |
| süre | 12.833 s / 300 ep = 42,8 s/ep (GPU bilinmiyor) | 32,8 s/ep (L4) | — |
| Ultralytics | 8.3.75 (2025-04-18) | çatal @9cc2e208 (8.3.75, 2025-12-15) | RGBT yolu mantıkça aynı (H-e5) |

**Olasılık / sonuç:** Ön-eğitim farkı **YOK** (dışlandı, güven yüksek). cipa'daki "ön-eğitimsiz" notu doğru. "Transfer" stratejisi (COCO→RGBT, Tablo 12) yalnız YOLOv11'de kullanılmış.

### H-b — Kanal sırası, IR okuma, normalizasyon, augment tutarlılığı; köprünün çatalı çağırışı
**Kanıt.** `base.py:202-209` (RGBT): RGB `imread` BGR, IR `IMREAD_GRAYSCALE` (1 kanal) → `_merge_channels` (b,g,r,ir). `augment.py:3047-3050` `_format_img` 4 kanalda
yalnız ilk 3 kanalı BGR→RGB çevirir, IR 4. kanalda kalır. Model `SilenceChannel [0,3]` RGB dalı, `[3,4]` IR dalı (log: IR dalının ilk Conv'u `[1,16,3,2]`).
Normalizasyon /255, ortalama çıkarma yok. Mozaik, perspektif ve çevirme tüm 4 kanala ortak uygulanıyor. `RandomHSV4C` (`augment.py:3613`) BGR'ye HSV,
IR'ye bağımsız V kazancı uyguluyor. `v8_transforms` `channels==4` → `Albumentations4C` + `RandomHSV4C` (`augment.py:3779-3781`). Köprü (`_egit_rgbt.py`)
çatalı Wan'ın checkpoint'iyle **aynı** argümanlarla çağırıyor (K1 tablosu). Yalnız `cache` ve `close_mosaic` farklı. K3 (Wan ağırlığı bizim hattımızla 80.90)
okuma/kanal hattının doğru olduğunu ampirik olarak da gösteriyor. IR-only kolumuz (`use_simotm=RGB, channels=3`, infrared/) Wan'ın `M3FD_IF` checkpoint'iyle aynı.
**Olasılık / sonuç:** **Dışlandı** (güven yüksek). Yerel batch denetimine gerek kalmadı; K3 daha güçlü bir test.

### H-c — Ning 2025'in 79.7'si karşılaştırılabilir mi?
**Kanıt** (Europe PMC tam metin PMC12157200; Sensors 25(11):3392): Tablo 1: SGD, lr 0.01, 640, **200 epoch**. §5.1: "**a batch of 8** images". **Bölme
belirtilmemiş** (yalnız "4200 pairs"). **Ön-eğitim belirtilmemiş.** Tablo 3: YOLOv8 RGB 80.5, T 77.4, Baseline RGB+T 79.7 (4.4 M param). Özet MFYOLO 83.7, metin 84.2 diyor (iç tutarsızlık).
**Olasılık / sonuç:** **Zayıf çıpa.** Bölme, batch, epoch ve ön-eğitim bilinmiyor. Yalnız bağlam olarak kullanılmalı. Asıl çıpa artık doğrulanmış Wan 81.16 (K1+K3).
Ön-kaydı geriye dönük değiştirmemek için `k3-teshis-v1` aşama 3 aralığı eskisiyle **aynı** tutuldu ([78.1, 82.76]). Raporda 81.16'ya uzaklık ayrıca yazılmalı.

### H-d — Tek seed varyansı
**Kanıt.** M3FD'de YOLOv8n için çok-seed std bildiren kaynak bulunamadı. En yakın kaynak Roboflow100-VL (arXiv 2505.20612): YOLOv8n 10 seed, veri seti başına
yayılım ≈ ±2 mAP (M3FD değil). Kendi ölçümlerimiz: aynı ayarda s0/s1 farkı 0.04 (sahne 20 ep, `20261205-205709` / `-211346`), aynı seed iki gün arası 1.42
(`20261202-204838` / `20261205-205709`, `cache=ram` determinizmsizliği). K4: aynı 165 karede Δ = 8.0.
**Olasılık / sonuç:** **Dışlandı** (7–8 puan, gözlenen gürültünün ≥4 katı). Yine de kalibrasyon v2 için 1 seed yeterli (Wan da seed 0, tek koşum). İsteğe bağlı s1 +3,8 L4-sa.

### H-e — Diğer açıklamalar
- **H-e1 (KÖK NEDEN) `cache='ram'` mozaik tamponu donması.** §2 K5–K6, mekanizma §2. **Olasılık ~%85–90.** Öngörü (sınanabilir): `cache=False`, aynı seed ve
  30 ep A/B'de **≥ +3 mAP50** (beklenti ön-kaydı `queues/k3-teshis-v1.beklenti.json` aşama 2). 300 ep'te kabul aralığına girmesi beklenir.
- **H-e2 close_mosaic 0 vs 10.** Wan'ın gerçek koşumu 0. Bizim eğrimizde close_mosaic etkisi küçük (ep290 74.33 → ep300 74.36; en iyi ep285 kapanıştan önce).
  **Olasılık (açığın ana nedeni olarak) <%5.** Kalibrasyon v2'de 0 kullanılıyor (literatür değerini üreten ayar). Sahne koşumları için karar şefte (§5 P12).
- **H-e3 Wan Tablo 11 iç tutarsızlıkları.** YOLOv8m/l RGB+IR satırları n/s satırlarının kopyası (cipa'da zaten not edilmiş). YOLOv11m IR 85.90/60.13 değeri Tablo 12'deki
  (COCO-ön-eğitimli) değerle aynı. §4.6 metni (s.17) Tablo 12 sayılarını (84.67, 82.78) ve iki tabloda da olmayan "84.1"i aktarıyor. **YOLOv8n satırı bundan etkilenmiyor**:
  checkpoint değeriyle birebir (K1). Diğer satırlar çıpa olarak kullanılmamalı.
- **H-e4 Bölme.** Wan'ın gerçek bölmesi yayımlanmış (K2). Sızıntı düzeyi aynı → **dışlandı**. İsteğe bağlı güçlendirme: satır-düzeyi replikasyon için `wan8020` görünümü
  (`results/diagnosis-calib-2026-12-06/M3FD_*.json`). Gerekmiyor, çünkü K3 aynı işi değerlendirme tarafında zaten yaptı.
- **H-e5 Çatal kod kayması (Wan'ın 2025-04-18 kodu ↔ pin 2025-12-15).** `git diff a3f0d1b HEAD`: tespit/RGBT yolunda davranış farkı yok. Yinelenen `RandomHSV`
  silinmiş (`20f813a`; Python'da sonraki tanım zaten geçerliydi), LetterBox çok-kanallı dolgu dalı eklenmiş, `pairs_rgb_ir` parametresi eklenmiş, TIFF/16-bit dalları eklenmiş.
  RGBT `load_image` mantığı birebir aynı. **Dışlandı.**
- **H-e6 Süreç bulgusu.** KURULUM P10 `cache`'i "yalnız hız / nötr" diye sınıflamıştı. Ultralytics'in kendi uyarısı (log satırı: "cache='ram' may produce non-deterministic
  training results") de gözden kaçmıştı. Ders: önbellek/işçi gibi "hız" ayarları da referans koşumun `train_args`'ıyla eşlenmeli.

## 4. Geçersiz sayılan / etkilenen koşumlar
- `runs/20261205-215217_yolov8_dual_kalib_s0`: **geçersiz baseline** (cache=ram). Replikasyon kapısı yeni varyant adıyla (`yolov8_dual_kalib_v2`) koşulmalı, çünkü
  `replikasyon_kapisi.py` aynı varyant adındaki bütün koşumların ortalamasını alıyor.
- k3-yolo(-v2, -devam1) ön-uçuş koşumları (`20261202-*`, `20261205-20*`/`21*`): hepsi `cache=ram`. Yalnız kod yolu kanıtı olarak geçerli, metrik/epoch süresi referansı olarak değil.
- Sahne aşama 4 hiç koşulmadı → kayıp yok. K4 bu hatayı miras alacaktı. Önlendi.
- **CFT etkilenmiyor:** YOLOv5 mozaiği eşleri tüm indekslerden seçiyor (`baselines/cft/utils/datasets.py:1415,1492` `random.choices(self.indices…)`).
- `runs/20261206-082424_yolov8_dual_teshis_duman_yerel_s0`: araç hatası (göreli yorumlayıcı yolu, damgasız). 7 s sonra `20261206-082436_…` rc=0 (89 s, yerel GTX 1650, yeni bayrak yolu doğrulandı).

## 5. SETUP.md protokol tablosu — önerilen yeni/düzeltilmiş satırlar (şef işler)

| # | konu | literatür / resmî | bizde (öneri) | gerekçe | rakibe etki yönü |
|---|---|---|---|---|---|
| **P10 (DÜZELTME)** | YOLO önbellek | Wan checkpoint `cache=False` | **`cache=False`** (kalibrasyon v2). Sahne/K4: `False` ya da `disk` (aynı tampon anlamı, `base.py:290`); **`ram` YASAK** | Çatal 8.3.75'te `cache=ram` mozaik eş tamponunu donduruyor (upstream düzeltmesi 8.3.129 / PR #20474 çatalda yok). Eski "yalnız hız / nötr" sınıflaması YANLIŞTI | Eski ayar rakibi **~7 mAP50 zayıflatıyordu** (saman adam riski). Düzeltme rakibi güçlendirir |
| **P12** | close_mosaic | `train_RGBT.py` örneği 10. Wan'ın yayımlanan M3FD checkpoint'leri **0** | Kalibrasyon v2: **0** (literatür değerini üreten ayar). Sahne tam koşumları: **şef/kullanıcı kararı** (öneri 0: kalibrasyonla tutarlı, referansla aynı) | Literatür sayısı 0 ile üretilmiş (K1). Bizim eğrimizde close_mosaic etkisi ≈ +0.03 | Küçük, yönü belirsiz |
| **P13** | kalibrasyon bölmesi | Wan bölmesi yayımlanmış (Drive `Dataset/NewVersion/coco_labels/M3FD_{train,test}.json`) | lit8020 korunuyor (ön-kayıt). Wan bölmesi kanıt olarak `results/diagnosis-calib-2026-12-06/` altında | Etiketler 34.402/34.408 aynı, sızıntı %43,1 vs %41,7 → protokol-eşdeğer | Nötr |
| **P14** | ön-eğitim doğrulaması | Wan T11 YOLOv8n: sıfırdan (checkpoint `train_args`, §H-a) | `pretrained=False` | P1–P11'deki "ön-eğitimsiz" varsayımı artık kanıtlı | Nötr |
| **P15** | veri/değerlendirici doğrulaması | Wan 81.16/55.32 | Wan ağırlığı + bizim hat + Wan test = 80.90/55.34 (`results/diagnosis-calib-2026-12-06/catal_val_sonuclari.json`) | Uçtan uca veri hattı doğrulaması (P4'e ek) | Nötr |

## 6. Yapılan değişiklikler (rakip koduna dokunulmadı)
- `scripts/rakip_kos.py`: `--cache` varsayılanı Colab'da `ram` → **`False`**. Yeni `--close-mosaic` bayrağı (varsayılan 10, eski davranış). `kosum_ayar.json`'a `close_mosaic` yazılıyor.
- `scripts/_egit_rgbt.py`: `--close-mosaic` geçişi. `cache=ram` verilirse UYARI satırı (yalnız teşhis A/B kolunda bilerek kullanılır).
- Teşhis betikleri: `scripts/diagnosis/` (`ckpt_incele.py` güvenli checkpoint okuyucu, `bolme_karsilastir.py`, `gorunum_kur.py`, `catal_val.py`, `mozaik_tampon.py`, `egri_karsilastir.py`).
- Kanıt dosyaları: `results/diagnosis-calib-2026-12-06/` (`checkpoint_meta.json`: 5 checkpoint'in `train_args`/`train_metrics`/`train_results`'ı; `catal_val_sonuclari.json`;
  Wan bölme json'ları ve yaml'ları; Drive listesi). Wan ağırlıkları: `baselines/agirliklar/wan_m3fd/` (`SHA256SUMS.txt`; AGPL-3.0, yalnız teşhis).
- Arıza kaydı: `logbook/experiment-log.md` arıza tablosu.
- PATCHES.md: değişiklik yok (yama gerekmiyor; düzeltme bir ayar değişikliği).

## 7. Kuyruk `k3-teshis-v1` (YAZILDI, BAŞLATILMADI) ve maliyet
Ön-kayıt: `queues/k3-teshis-v1.beklenti.json` (koşumdan önce, kaynaklı). Satırlar: `queues/k3-teshis-v1.jsonl`. Tüm satırlar `--gpu-zorunlu --bozulma yok`.

| aşama | varyant | ayar | kapı (ön-kayıt) | L4-sa |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_teshis_duman` s0 | m3fd_duman, 2 ep, 320, b8, cache False, cm 0 | sonlu, [0,100] | 0,03 |
| 2 A/B | `yolov8_dual_teshis_ram` s0 · `yolov8_dual_teshis_nocache` s0 | lit8020, 30 ep tam çizelge, close_mosaic 0, **tek fark cache** | `yon_vs` nocache − ram **≥ +3.0** (kaynak: eğri farkları ep20 10.4 / ep30 17.6, gürültü ≤1.42); aralık [15, 88.53]; epoch_sure ≤75 s; süre oranı ≤2.5 | ≈0,7 |
| 3 kalibrasyon v2 | `yolov8_dual_kalib_v2` s0 | lit8020, 300 ep, cache False, close_mosaic 0 = Wan `train_args` | aralık **[78.1, 82.76]** (eskiyle aynı, gevşetme yok); epoch_sure ≤75 s | ≈3,8 (3,3–5,0) |
| | | | **toplam (kurulum 0,4 dahil)** | **≈5,0 (4,4–6,2)** |

Kademeli çalışma: aşama 2'de `yon_vs` İHLAL olursa (Δ < 3) 300 ep'lik koşum başlamaz. H-e1 tek başına yetmiyor demektir ve teşhis yeniden açılır.

**Şefe başlatma notları:** (1) `colab/defter_uret.py` `YOLO_AD = "k3-yolo-v2"` sabit → `k3-teshis-v1`'e çevrilmeli, `colab/paket_hazirla.py` kuyruk listesine
`k3-teshis-v1` eklenmeli. `scripts/rakip_kos.py` ve `_egit_rgbt.py` değiştiği için **paket yeniden üretilmeli** (Drive'a kopyalama + sha256). (2) Yerel duman
yeni bayrak yolunu doğruladı (`runs/20261206-082436_yolov8_dual_teshis_duman_yerel_s0`, rc=0). (3) Kuyruk bitince replikasyon kapısı:
```
python SK/replikasyon_kapisi.py --kok WS --baseline yolov8_dual_kalib_v2 --metrik val_map50 --lit 79.7 --lit-ust 81.16 --tolerans 1.6 --min-seed 1 \
  --kaynak "Wan vd. 2025 YOLOv11-RGBT (arXiv 2506.14696v2) T11 orta-füzyon YOLOv8n 81.16 — yayımlanan checkpoint train_metrics 0.81155 ile doğrulandı; Ning vd. 2025 Sensors T3/6 79.7 (bölme belirtilmemiş, bağlam); 8:2 3360/840, 640, 300 ep, sıfırdan, cache=False, close_mosaic=0"
```
(İsteğe bağlı, daha sıkı okuma: yalnız Wan `--lit 81.16 --tolerans 1.6` → [79.56, 82.76]. Ön-kayıt bunu gerektirmiyor. Raporda iki okuma da verilebilir.)

**Sonraki adım (v2 YEŞİL olursa):** sahne kuyruğu yeni adla (`k3-yolo-v3`) aynı satırlar + `--cache disk` (ya da `False`) + P12 kararı. `disk` npy
okuması PNG çözmekten hızlı ve tampon anlamı `False` ile aynı (`base.py:290`; upstream `buffer_enabled = cache != "ram"`). İlk önbellekleme ≈10 GB yerel disk.
Bütçe etkisi: aşama 4 ≈6,3 → `False` ile ≈8–9,6, `disk` ile ≈6,5–7,5 L4-sa (tahmin; aşama 2 A/B `epoch_sure_sn` ile kesinleşir). Harcanan Colab koşum süresi
şimdiye dek ≈4,1 sa (damgalardan). K3 toplamı ≈31–35 L4-sa'e çıkabilir, K4+K5'e ≈5–9 kalır. Bu bir **bütçe uyarısı**, karar kullanıcının.
Alternatif (önerilmez, onay ister): `cache=ram` hızını korumak için upstream PR #20474'ü sarmalayıcıda bellek-içi geri taşımak (YAMALAR Y7). Wan'ın
bit-düzeyi ayarından sapar.

**Kabul / ret ölçütü (önceden):** aşama 2 Δ ≥ 3 ve aşama 3 ∈ [78.1, 82.76] → kök neden doğrulanmış, kapı YEŞİL. Aşama 2 geçer ama aşama 3 aralık altında kalırsa
→ ikincil neden aranır (sıradaki adaylar: close_mosaic/seed, sonra `wan8020` satır-düzeyi replikasyon). Aşama 2 geçmezse → H-e1 reddedilir, teşhis yeniden açılır.

## 8. Kaynaklar (erişim 2026-12-06)
- Wan vd. 2025, YOLOv11-RGBT, arXiv 2506.14696 v2 — repo içi PDF `baselines/yolov11rgbt/YOLOv11-RGBT-2506.14696_v2.pdf` (§4.3 s.10, §4.4 s.11, Tablo 11 s.20, §4.6 s.17, sınırlılıklar s.24)
- Wan'ın paylaşılan klasörü (README rozetinden): https://drive.google.com/drive/folders/14T2OaLAiMxlx8WJVyJ2x5DLI8RNI0R8m — `Model weights/M3FD-PT/M3FD-yolov8n-RGBT-midfusion-e300-16-.pt` (id 1d3WKaT8jyB7f4tc5TjJnON5C7b1QEMK1), `M3FD-yolov8n-e300-16-.pt`, `M3FD_IF-yolov8n-e300-16-.pt`, `Dataset/NewVersion/coco_labels/M3FD_{train,test}.json`
- Ultralytics PR #20474 "`ultralytics 8.3.129` full dataset buffer with `cache="ram"`" (birleşme 2025-05-08): https://github.com/ultralytics/ultralytics/pull/20474 · commit https://github.com/ultralytics/ultralytics/commit/ae429d64294086be5e6e3bd156bcc5e1c5079d52
- Güncel upstream `Mosaic.__init__`: https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/data/augment.py (`self.buffer_enabled = self.dataset.cache != "ram"`)
- Ning vd. 2025, Sensors 25(11):3392, doi:10.3390/s25113392 — https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12157200/fullTextXML (Tablo 1, 3, 6; §5.1)
- Roboflow100-VL (YOLOv8n 10 seed yayılımı): https://arxiv.org/pdf/2505.20612
- Çatal kodu @9cc2e208: `ultralytics/data/base.py:99,202-209,283-295`; `ultralytics/data/augment.py:3047-3050,3128-3131,3613,3779-3781`; `ultralytics/engine/model.py:381,806`; `ultralytics/engine/trainer.py:582`; `git log`/`git diff a3f0d1b HEAD`
