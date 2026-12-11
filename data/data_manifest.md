# Veri Manifesti — M3FD (ana) · LLVIP / FLIR-aligned (OOD) (DDIL)

İndirme + dönüştürme komutu (yerel, WS kökünden):
`env/.venv/Scripts/python.exe -I scripts/veri_hazirla.py --adim hepsi`
Colab (aynı bölmeyi okur, yeniden üretmez):
`python -I veri_hazirla.py --kok /content/data --splits <DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/data/splits --zip /content/M3FD_Detection.zip --bagla copy --adim hepsi`
(zip'i önce Drive'dan `/content`'e kopyalayın; `--zip` verilmezse gdown ile `1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI` indirilir.)

OOD (K2 eki): `env/.venv/Scripts/python.exe -I scripts/ood_hazirla.py --adim hepsi` — tarih 2026-12-08, §2–4.

Tarih: 2026-11-23 · Hedef makine: yerel (Windows 11, veri hazırlama; tam koşumlar Colab L4) · Ortam: `env/.venv` (Python 3.11, opencv `cv2.__version__`=5.1.0, pycocotools, gdown 6.5.2) · Betik: `scripts/veri_hazirla.py` (idempotent; ikinci koşum 9 s, hiçbir şeyi yeniden üretmedi, 7 bölme dosyasının sha256'sı değişmedi).
Sayıların kaynağı: `data/data_manifest.json` (betik çıktısı), `data/meta/m3fd_sizinti.json`, `data/meta/m3fd_tarama.json`, `data/meta/veri_hazirla_log.txt`.

---

## 1. M3FD (ana; eğitim/val/test)

### Kaynak ve bütünlük
| alan | değer |
|---|---|
| Kaynak | TarDAL README (github.com/JinyuanLiu-CV/TarDAL, commit `6a9edd7`) → Google Drive klasörü `1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6` → `M3FD_Detection.zip` (id `1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI`); gdown ile programatik (klasör içeriği: `M3FD_Detection.zip`, `M3FD_Fusion.zip`, `roadscene.zip`, `tno.zip`) |
| Zip boyutu | 6.117.900.029 bayt |
| sha256 (ölçülen) | `62780f67569cd35e631aba449a45781e4eff4f3e2a4bb962dd02551f110a3407` |
| md5 (ölçülen) | `f0fc19e5357bdcd0cebbf3ebfc6ed403` |
| Resmî hash | **yayımlanmamış** → ölçülen değer betiğe sabitlendi; Colab'da aynı değer doğrulanır |
| Arşiv içeriği | `Annotation/` 4.200 XML · `Ir/` 4.200 PNG · `Vis/` 4.200 PNG (12.600 dosya, açılmış 7.249.665.218 bayt). **`meta/` yok** (`scenario.json`, `train.txt`, `val.txt` arşivde bulunmuyor) |
| Anotasyon biçimi | **VOC XML** (README "txt (YOLO)" der; arşivde yalnız XML var). `difficult` bayrağı: 0 nesnede 1 |
| PNG tipi | Vis ve IR ikisi de 8-bit RGB (renk tipi 2), 4.200/4.200 |

### RGB–IR eşleşme denetimi
- Vis 4.200 · IR 4.200 · XML 4.200; eşi eksik RGB: **0**, eşi eksik IR: **0**, görüntüsüz XML: **0**, XML'siz görüntü: **0**.
- Vis–IR çözünürlük uyumsuzluğu: **0** çift; XML `size` ↔ PNG boyutu uyumsuz: **0**.
- **Bozuk çift: `01300`.** RGB'si `00536`'nın RGB'siyle, IR'si `00539`'un IR'siyle **bayt düzeyinde aynı** (sha256). XML'i ise (9 nesne) ikisinden de farklı. Yani etiketler görüntüyle eşleşmiyor. Veri içinde başka tekrar eden dosya hash'i yok (RGB 1, IR 1 tekrar, ikisi de 01300).

### Görüntü boyutları (tüm veri)
1024×768: 3.926 · 880×520: 49 · 740×400: 43 · 780×420: 41 · 800×480: 36 · 480×360: 34 · 440×320: 32 · 400×280: 23 · 440×280: 16.

### Sınıflar (sıra = YOLO/COCO id)
`0 People · 1 Car · 2 Bus · 3 Motorcycle · 4 Lamp · 5 Truck` (DAMSDet `label_list.txt` ve EME betiğiyle aynı sıra). **Uyarı:** TarDAL'ın kendi yükleyicisi farklı sıra kullanır (`People, Car, Bus, Lamp, Motorcycle, Truck`). Rakip kurulumunda bu sıra sabitlenmeli.
Tüm veri nesne sayısı: People 11.477 · Car 18.296 · Bus 700 · Motorcycle 521 · Lamp 2.405 · Truck 1.008 = **34.407** (en çok/en az = 35,1).

### Bölmeler
Bölme listeleri `data/splits/` altında sabit dosyalar. Betik onları **okur**, yeniden üretmez (`--yeniden-bol` verilmedikçe). Literatür listeleri sabit commit'ten indirilip `data/splits/source/` altında saklanır.

| şema | rol | bölüm | çift | kaynak | liste sha256 (ilk 12) |
|---|---|---|---|---|---|
| **sahne** | **ANA** (şef kararı) | train | 2.948 | DAMSDet train listesi − val blokları | `ffac2bc3f22b` |
| | | val | 420 | DAMSDet train'den 10 EME video segmenti, seed=0 (aşağıda) | `cc5e01369140` |
| | | test (kilitli) | 831 | DAMSDet `val.txt` (Guo vd. ECCV 2024; gjj45/DAMSDet @ `faeed361`) | `992d6bf44acc` |
| lituyum8020 | yalnız kalibrasyon (tek koşum) | train | 3.360 | `random.Random(0).shuffle(00000…04199)`, ilk %80 | `d796d38640a9` |
| | | test | 840 | kalan %20. Ayrı val yok (literatür geleneği val=test; `data.yaml`'da val→test) | `dc3848ed22d6` |
| zxsplit | YEDEK (yalnız liste, dönüştürülmedi) | train | 2.905 | EME (Zhang vd. 2025) XueZ-phd/Efficient-RGB-T-Early-Fusion-Detection @ `603fb7e` | `fc3cf15d5278` |
| | | test | 1.295 | aynı | `0f1280e53303` |
| duman | yerel GTX 1650 | train / val | 64 / 32 | sahne train/val'den `random.Random(0).sample` | — |

Tam sha256'lar `data_manifest.json → m3fd.bolme_sha256` içinde.

**DAMSDet'te eksik çift:** `train.txt` 3.368 + `val.txt` 831 = 4.199. Eksik ID **`01300`**. Bu kare, EME segmentasyonunda bir test segmentinin son karesi (01295–01300 test, 01301 train). Yukarıda gösterildiği gibi **bozuk bir çift** olduğundan dışlanması yerinde. Sahne şemasında da dışlandı.

**Val ayırma yöntemi (sahne):** TarDAL `meta/scenario.json` arşivde olmadığı için sahne vekili olarak EME zxSplit listesinin örtük video segmentleri kullanıldı. Her segment, ardışık train koşusu ve onu izleyen test koşusundan oluşur; test→train geçişi yeni segment demektir. Bu yeniden yapılandırma tam **73 segment** verdi (EME makalesindeki sayıyla aynı). DAMSDet train havuzu bu segmentlere göre 62 bloğa ayrıldı (blok = bir segmentin havuzdaki **tüm** kareleri; segment train ile val arasında bölünmez). Bloklar `random.Random(0).shuffle` ile karıştırıldı ve hedef 420 çifte (toplamın %10'u) ulaşana dek bütün blok olarak val'e alındı. Hedefi %15'ten fazla aşacak ya da hedefin 1/3'ünden (140) büyük bloklar atlandı. Tavan ilk denemeden sonra eklendi: tavansız ilk sürümde val'in %57'si tek bir 246 karelik segmentti. Bu karar yalnız train havuzuna bakılarak verildi. Seçilen 10 blok (ilk–son, n): 00342–00385 (44), 00537–00642 (106), 00655–00708 (54), 01912–01934 (23), 01935–01975 (41), 02553–02555 (3), 02716–02727 (12), 02970–03048 (79), 03313–03350 (38), 03721–03740 (20).
İlk denenen pHash-eşikli ardışık-kare kesimi bırakıldı. Segment içindeki ardışık kare mesafesi medyan 10, %90'lık değer 24 (hareketli kamera), yani eşik sahne içini parçalayıp train–val sınır sızıntısını artırıyordu.

### Dağılım (nesne sayısı; en çok/en az = dengesizlik)
| şema/bölüm | çift | nesne | People | Car | Bus | Motorcycle | Lamp | Truck | dengesizlik | boyutlar |
|---|---|---|---|---|---|---|---|---|---|---|
| sahne/train | 2.948 | 22.872 | 6.913 | 12.841 | 518 | 377 | 1.569 | 654 | 34,1 | 1024×768: 2.705; 7 diğer boyut: 243 |
| sahne/val | 420 | 4.452 | 2.427 | 1.827 | 38 | 38 | 85 | 37 | 65,6 | 1024×768: 397; 400×280: 23 |
| sahne/test | 831 | 7.074 | 2.133 | 3.623 | 144 | 106 | 751 | 317 | 34,2 | 1024×768: 823; 740×400: 8 |
| lituyum8020/train | 3.360 | 27.528 | 9.034 | 14.692 | 576 | 417 | 2.005 | 804 | 35,2 | 9 boyut |
| lituyum8020/test | 840 | 6.879 | 2.443 | 3.604 | 124 | 104 | 400 | 204 | 34,7 | 9 boyut |
| smoke/train | 64 | 418 | 124 | 237 | 11 | 5 | 29 | 12 | — | — |
| smoke/val | 32 | 366 | 221 | 129 | 0 | 6 | 4 | 6 | — | — |

Etiketsiz görüntü: tüm bölmelerde 0. Görüntüye kırpma sonrası atılan dejenere kutu: 0.

**DAMSDet ile kutu düzeyinde doğrulama:** Bizim `sahne/test/coco.json` ile DAMSDet `m3fd_val_new.json` arasında 7.074/7.074 kutu (dosya, sınıf, bbox) eşleşti, eşleşmeyen yok. `sahne/train+val` ile DAMSDet `m3fd_train_new.json` arasında 27.324/27.324 eşleşti. Bbox kuralı ikisinde de aynı: `[xmin, ymin, xmax−xmin, ymax−ymin]`, piksel, kaydırma yok.

### Çıktı biçimi
`data/m3fd/<şema>/<bölüm>/{images_rgb, images_ir, labels, coco.json, istatistik.json}` + `data/m3fd/<şema>/{classes.txt, data.yaml}`. RGB ve IR aynı dosya adını taşır, tek etiket kullanılır (hizalı). Görüntüler `data/raw/m3fd`'ye **hardlink** (ek disk ≈ 28 MB). **Bu dosyalar yerinde değiştirilmemeli**, çünkü ham veri de değişir: artırma bellekte ya da ayrı dizinde yapılır. COCO json'lar pycocotools ile yüklendi (train 2.948/22.872, val 420/4.452, test 831/7.074). Duman alt kümesi: `data/m3fd_duman/`.

### Sızıntı denetimi (V5)
Ölçüt: her val/test karesi için train'deki **en yakın komşunun 64-bit pHash Hamming mesafesi** (RGB ve IR ayrı; `splits/m3fd_phash.csv`). Referans değerler: ardışık ID çiftlerinde medyan 10 (≤4: %30,1); rastgele çiftlerde medyan 32 (≤4: %0,15). Ek ölçütler: tam dosya kopyası (sha256), ID komşusu (±1) train'de olan kare sayısı, EME video segmentini train ile paylaşan kare sayısı.

| şema · bölüm | n | tam kopya RGB/IR | NN pHash RGB medyan | RGB ≤4 | RGB ≤8 | IR ≤4 | ±1 komşusu train'de | ortak segmentte kare (segment) |
|---|---|---|---|---|---|---|---|---|
| **sahne · test** | 831 | 0 / 0 | 16 | **%3,25** (27) | %4,21 | %1,68 | 34 | 375 (24 segmentin 10'u) |
| **sahne · val** | 420 | 0 / 0 | 16 | **%0** | %0,24 | %0 | 12 | **0** (10 segmentin 0'ı) |
| zxsplit · test | 1.295 | 0 / **1** | 16 | %18,53 | %24,25 | %18,46 | 145 | 1.295 (73/73, tasarım gereği) |
| lituyum8020 · test | 840 | 0 / 0 | **6** | **%41,67** | %62,38 | %49,88 | 804 | 840 (72/72) |
| E2E-MFD rastgele 2940/1260 (yalnız ölçüm) | 1.260 | 0 / 0 | 8 | %39,29 | %58,57 | %44,76 | 1.141 | 1.260 (73/73) |

- train∩test ID çakışması: tüm şemalarda **0**.
- zxsplit'teki tek IR tam kopyası: test'teki `01300` ile train'deki `00539` (yukarıdaki bozuk çift).
- sahne/test'te RGB pHash ≤4 olan 27 karenin 25'i `03965–03989` bloğu; en yakın train komşusu çoğunlukla `03860`. Aynı çiftlerde IR mesafesi 6–16. Bu yüzden tam kopya değil, büyük olasılıkla düşük dokulu, karanlık sahnede pHash'in ayırt edemediği benzer kareler. Test listesi DAMSDet'le aynı tutulduğu için **değiştirilmedi**.
- **Yorum:** Rastgele bölmelerde test karelerinin ~%40'ının train'de neredeyse kopyası var (RGB ≤4). DAMSDet sahne bölmesinde bu oran %3,3, val'de %0. Bu ölçüm literatürdeki "rastgele 8:2 mAP50'yi ~20 puan şişirir" bulgusuyla [zhang_2025_eme, Tablo III] uyumlu. DAMSDet bölmesi EME segmenti düzeyinde tam temiz değil (test karelerinin 375'i train ile segment paylaşıyor), ama aynı segmentin uzak kareleri ve yakın-kopya oranı düşük.

### Lisans ve etik (V6)
- **M3FD: veri seti için açık lisans beyanı yok; README yalnız atıf istiyor** ("If this work has been helpful to you, please feel free to cite our paper!" → Liu vd., CVPR 2022). Kod deposu GPL-3.0'dır, veri için geçerli olduğu yazılmamış. Uygulama kararı: yalnız akademik kullanım, veri yeniden dağıtılmaz (Drive'a yalnız kendi çalışma kopyamız), atıf [liu_2022_tardal]. Ticari kullanım durumu belirsiz (beyan yok).
- DAMSDet bölme listeleri: Apache-2.0 (atıf [guo_2024_damsdet]). EME zxSplit listeleri: depoda lisans beyanı yok (yalnız liste kullanılıyor, atıf [zhang_2025_eme]). E2E-MFD-HOD listesi: yalnız ölçüm referansı.
- Kişisel veri: sahnelerde yayalar var (düşük çözünürlük, yüz tanıma amacı yok). Kimlik tespiti yapılmaz.

---

## 2. LLVIP (yalnız OOD test) — HAZIR (K2 eki, 2026-12-08)

Komut (WS kökünden; idempotent, ikinci koşum hiçbir şeyi yeniden üretmedi, paket sha256'ları değişmedi):
`env/.venv/Scripts/python.exe -I scripts/ood_hazirla.py --adim hepsi` (adımlar: dogrula, ac, tara, donustur, damsdet, bozulma_uyum, paketle).
Biçim denetimi: `env/.venv/Scripts/python.exe -I scripts/diagnosis/ood_bicim_denetimi.py .`
Sayıların kaynağı: `data/meta/ood_llvip_tarama.json`, `ood_damsdet_karsilastirma.json`, `ood_bozulma_uyum.json`, `ood_bicim_denetimi.json`, `ood_paket.json`; `data_manifest.json → ood.llvip`.

### Kaynak ve bütünlük
| alan | değer |
|---|---|
| Kaynak | github.com/bupt-ai-cz/LLVIP `download_dataset.md` → Google Drive id `1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv` |
| Edinme | **Programatik değil.** Yerel gdown Drive kotasına takıldı ("Too many users", R7). Kullanıcı tarayıcıda Drive'da "Kopyasını oluştur" ile aldı, `data/raw/ood/LLVIP.zip` + Drive `data/raw/` altına koydu. Betik yalnız boyut + sha256 doğrular |
| Zip | 4.003.858.172 bayt · 46.473 üye |
| sha256 (ölçülen; resmî hash yok) | `b3b55475c093ac54663c467859eb31a82b840b53a7196ad1887cb547e4518b45` (betiğe sabitlendi) |
| Arşiv | `LLVIP/{visible,infrared}/{train 12.025, test 3.463}` JPG + `Annotations/` 15.488 VOC XML (train+test ortak klasör) + README |
| Açılan | **yalnız test**: 3.463 RGB + 3.463 IR + 3.463 XML + README = 10.390 üye → `data/raw/ood/llvip_test/` (767 MB). Train üyeleri açılmadı |

### Test bölmesi ve eşleşme
- Resmî test = arşivdeki `visible/test` ve `infrared/test` (README: "12025 pairs for train and 3463 for test"). ID 190001–260536. CFT `LLVIP.yaml` (val=test.txt) ve DAMSDet `coco_LLVIP/val.txt` aynı 3.463 kareyi test olarak kullanır.
- Eksik RGB / IR / XML: **0 / 0 / 0**. Çözülemeyen çift: **0**. RGB–IR boyut farkı: **0**. XML `size` ↔ görüntü farkı: **0**. Nesnesiz görüntü: **0**. Görüntü dışına taşan ya da kırpınca dejenere olan kutu: **0**. difficult=1: **0**.
- **Şüpheli çift (1):** `260037` ve `260173` RGB dosyaları **bayt düzeyinde aynı** (zip CRC32+boyut). IR'leri farklı, her birinde 1 person etiketi var ve konumları birbirine yakın (x 617↔625, y 753↔774). Ardışık olmayan iki karede aynı RGB'nin kullanılması bir yayımcı hatasıdır. İki çift de literatürdeki 3.463 içinde olduğundan **dışlanmadı**. Etkisi en fazla 1/3.463.
- zip içi test↔train tam kopya (CRC32+boyut, RGB ve IR): **0**.

### Görüntü biçimi ve hizalama
- Çözünürlük: **RGB ve IR 1280×1024, 3.463/3.463** (XML `depth`=1).
- IR: JPEG, **3 kanal, üç kanal bayt düzeyinde aynı 3.463/3.463** (gri tonlu IR, 3 kanala kopyalanmış). Değerlendirici IR'ı `IMREAD_GRAYSCALE` okuyor ve sonuç 1. kanalla aynı çıkıyor (40/40 örnek). M3FD IR'ı da 3 kanallı 8-bit PNG. Okuma yolu iki veride aynı.
- Ortalama gri parlaklık: RGB medyan 39,1 (p05 14,1) · IR medyan 82,2. Gece/düşük ışık RGB, M3FD'den belirgin bir alan kayması. Not: kutular IR'da çizilip RGB'ye kopyalanmış [jia_2021_llvip]. Bu yüzden RGB'de görünmeyen kişiler de GT'de var.
- Kutu alanı (özgün piksel, COCO kovaları): person küçük (<32²) **0** · orta 423 · büyük 7.879.
- **Hizalama vekili** (RGB/IR gri → 320 px genişlik, Sobel büyüklüğü, Hanning pencereli faz korelasyonu; çapraz-modal kenar uyumu, piksel-doğru kayıt değil): kestirilen kayma medyanı **2,77 px** (genişliğin %0,2'si); kayma ≤ genişliğin %1'i olan çift oranı **%96,1**. Referans M3FD sahne/train (300 çift, Random(0)): medyan 3,56 px, ≤%1 oranı %93,7. Negatif kontrol (karıştırılmış çiftler): ≤%1 oranı %14,7. LLVIP sabit kameralarla çekildiği için aynı kameranın farklı kareleri de hizalı görünüyor, bu yüzden bu veride kontrol zayıf. Hizalama M3FD referansıyla aynı düzeyde. Yeniden hizalama yapılmadı.

### Dönüşüm (`data/ood/llvip/`)
- `test/{images_rgb, images_ir}/<id>.jpg` (ham dosyaya hardlink, yeniden kodlama yok) · `test/labels/<id>.txt` (YOLO, M3FD kimliği) · `test/coco.json` (ANA) · `test/coco_cikar.json` (EK; LLVIP'te ANA ile aynı içerik) · `test/istatistik.json` · `classes.txt` (M3FD 6 sınıf) · `data.yaml` (nc=6, val=test) · `ood_esleme.json` · `README.md`.
- 3.463 çift · **People 8.302** (person→People, id 0) · iscrowd 0. COCO kategorisi yalnız `{0: People}`. image_id = int(LLVIP id).
- Liste: `data/splits/ood_llvip_test.txt` (sha256 `28e3dd663b4e…`; liste imzası `12eb83821d77…` = `test/.tamam`). `coco.json` sha256 `5ee7dfb93251…`.
- **DAMSDet ile kutu düzeyinde doğrulama** (`coco_LLVIP/annotations/val.json`, gjj45/DAMSDet @ `faeed361`): görüntü kümesi aynı (3.463). Kutuların **8.302/8.302**'si eşleşti, fark 0. Bbox kuralı aynı: `[xmin, ymin, xmax−xmin, ymax−ymin]`.

### Sızıntı / bağımsızlık (V5)
- OOD test ↔ M3FD (modellerin gördüğü sahne train+val, 3.368 kare) en yakın 64-bit pHash mesafesi: RGB min **10**, medyan 18 · IR min 12. **≤4 olan: 0**. Tüm 4.200 M3FD karesine karşı da min 10, ≤4: 0. Çapraz-veri kopya yok.
- **Test içi bağımlılık:** RGB'de en yakın komşu pHash medyanı 4. ≤4 oranı **%62,0**, mesafe 0 olan 634 kare var. Test, video dizilerinden alınmış ardışık karelerden oluşuyor (ID öneki grupları: 19 → 827, 20 → 319, 21 → 436, 22 → 381, 23 → 467, 24 → 500, 26 → 533; önekin sahne/dizi anlamı doğrulanmadı). K5'te LLVIP için güven aralığı **kare değil, blok (ör. ID öneki) bootstrap** ile verilmeli.

### Lisans ve etik (V6)
"Term of Use and License.md": ticari olmayan kullanım (akademik araştırma, öğretim, yayın), **atıf zorunlu** [jia_2021_llvip], türev ve ticari kullanım yasak, kişi tanımlama ve mahremiyet ihlali yasak. **Kullanıcı 2026-11-23'te kabul etti** (akademik, yalnız test bölmesi, OOD). YOLO/COCO dönüşümü yalnız iç değerlendirme biçimidir, **yeniden dağıtılmaz**. Drive'daki kopya yalnız kendi çalışma kopyamız. Yayalar düşük ışıkta görüntülenmiş, kimlik tespiti yapılmaz.

## 3. FLIR-aligned (yalnız OOD test) — HAZIR (K2 eki, 2026-12-08)

Komut: §2'deki ile aynı (`scripts/ood_hazirla.py --adim hepsi`). Kaynak dosyalar: `data/meta/ood_flir_tarama.json` ve §2'deki ortak meta dosyaları.

### Kaynak ve bütünlük
| alan | değer |
|---|---|
| Kaynak | Zhang vd. 2020 [zhang_2020_cfr] FLIR-aligned. Özgün Google Drive id `1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y` (CFT README kısa bağlantısı ölü) |
| Edinme | **Programatik değil.** Kullanıcı Drive'da "Kopyasını oluştur" ile aldı (R7). Dosya adı `aligned.zip`, zip içi tarih 2020-01-24 |
| Zip | 1.358.345.083 bayt · 30.858 üye |
| sha256 (ölçülen; resmî hash yok) | `1771794405fcbbb90a7d898845bfe551e3f3f52b5ffae7185a88cb8c356e74ff` (betiğe sabitlendi) |
| Arşiv | `align/JPEGImages/` 5.142 `FLIR_xxxxx_RGB.jpg` + 5.142 `FLIR_xxxxx_PreviewData.jpeg` · `align/Annotations/` 5.142 VOC XML + 5.142 `_mask.jpg` · `align/AnnotatedImages/` (kutular çizilmiş kopyalar: JPEGImages ile CRC eşleşmesi 0/10.284, **kullanılmadı**) · `align_train.txt` 4.129 · `align_validation.txt` 1.013 |
| Açılan | **yalnız test**: 1.013 × (RGB, IR, XML) + 2 liste = 3.041 üye → `data/raw/ood/flir_test/` (196 MB) |

### Test bölmesi: literatürde "test" = `align_validation.txt`
- Arşivde ayrı bir "test" listesi yok, yalnız train (4.129) ve validation (1.013) listesi var. Literatürde test olarak validation listesi kullanılıyor: CFT `data/multispectral/FLIR_aligned.yaml` → `val_rgb/val_ir: …/align_validation.txt` (raporlanan FLIR sayıları bu bölmede). DAMSDet `coco_FLIR_align/val.txt` aynı 1.013 kare. Zhang vd. 2020: "4.129 train / 1.013 test". Validation XML'lerinin hepsinde `<folder>validation</folder>` (FLIR ADAS v1.3 validation klasörü, 1.013/1.013). Train XML'leri `training` (4.129/4.129).
- train∩validation ID: **0**. Test ID aralığı 08864–10227, train 00002–08859. Aralıklar ayrık (FLIR ADAS'ın zaman/dizi sıralı resmî bölmesi).
- Eksik RGB / IR / XML: **0 / 0 / 0**. Çözülemeyen: **0**. Boyut farkı: **0**. XML `size` farkı: **0**. Nesnesiz: **0**. Taşan/dejenere kutu: **0**. difficult: **0**.
- zip içi test↔train tam kopya (CRC32+boyut): **0**. Test içi tekrar eden dosya: **0**.

### Görüntü biçimi ve hizalama
- **RGB 640×512, 3 kanal** (Zhang vd. hizalama için kırpıp yeniden boyutlamış). **IR `PreviewData.jpeg` 640×512, 1 kanal 8-bit**: FLIR'in AGC uygulanmış önizleme görüntüsü, 14-bit radyometrik TIFF değil. M3FD IR'ı ise 3 kanallı 8-bit PNG. Değerlendiricinin `IMREAD_GRAYSCALE` okuması iki biçimde de aynı tek kanalı veriyor (40/40). Rakiplerin girdisinde IR 3 kanala kopyalanıyor (`cv2.merge([ir]*3)`), yani biçim farkı modele ulaşmıyor. **Kalan fark dağılım farkı:** IR ortalama gri medyanı FLIR 133,0, LLVIP 82,2 (AGC farkı).
- Ortalama gri: RGB medyan 179,9 (gündüz ağırlıklı) · IR 133,0.
- Kutu alanı (özgün piksel): person küçük 1.888 / orta 1.950 / büyük 269 · car 1.594 / 1.944 / 586 · bicycle 167 / 176 / 17 · dog 3 / 10 / 0. FLIR'de küçük nesneler belirgin biçimde fazla. M3FD'de model 640'a küçültülmüş 1024×768 kareleri gördü, FLIR'de ise 640×512 kare **yeniden boyutlanmadan** (r=1) giriyor.
- **Hizalama vekili:** kayma medyanı **2,41 px** (%0,4). ≤%1 oranı **%89,4**, ≤%2 oranı %93,8, p95 27,8 px. M3FD referansı: ≤%1 %93,7, ≤%2 %93,7. Karıştırılmış-çift negatif kontrol: ≤%1 %0,3, ≤%2 %3,7. Faz-korelasyon yanıtı karıştırılmış çiftlerin p95'ini (0,078) **%91,9** çiftte aşıyor. Çiftler doğru eşleşmiş. Hizalama M3FD'ye yakın, ancak literatürün bildirdiği artık kayma [zhang_2020_cfr] ile tutarlı biçimde kuyruk daha kalın (p95 27,8 px). Yeniden hizalama yapılmadı.

### Dönüşüm (`data/ood/flir/`)
- Ortak dosya adı `FLIR_xxxxx.jpg`: RGB `_RGB.jpg`'den, IR `_PreviewData.jpeg`'den hardlink (içerik değişmedi, yalnız ad). image_id = int(xxxxx).
- GT, M3FD uzayında: **People 4.107** (person) · **Car 4.124** (car) = 8.231. Ortak olmayan GT: bicycle 360, dog 13.
- `coco.json` (**ANA**): 8.231 normal kutu. Ayrıca 373 bicycle/dog kutusu, her ortak kategori (People, Car) için birer `iscrowd=1` **yok-sayma bölgesi** olarak eklendi (746 kayıt, toplam 8.977). sha256 `723f5cc34d04…`.
- `coco_cikar.json` (**EK**): bicycle/dog tamamen çıkarıldı (8.231). sha256 `720bd0ae2955…`. YOLO `labels/` yalnız People/Car içeriyor (YOLO'da yok-sayma yok).
- Liste `data/splits/ood_flir_test.txt` (sha256 `481d38155508…`; imza `f0e22242ccd3…`).
- **DAMSDet ile kutu düzeyinde doğrulama** (`coco_FLIR_align/annotations/val.json`): görüntü kümesi aynı (1.013). Person+car+bicycle kutularının **8.591/8.591**'i eşleşti. Fark yalnız bizdeki 13 dog kutusu (DAMSDet 3 sınıf tutup dog'u atmış). DAMSDet'te olup bizde olmayan kutu: 0.

### Sızıntı / bağımsızlık (V5)
- OOD test ↔ M3FD (sahne train+val) pHash: RGB min 10, medyan 18 · IR min 8. **≤4: 0**. Çapraz-veri kopya yok.
- Test içi RGB en yakın komşu: medyan 10, ≤4 oranı %24,3, mesafe 0 olan 56 kare. Video kaynaklı bağımlılık LLVIP'ten az, ama yine var.

### Lisans ve etik (V6)
FLIR ADAS v1.3'ün türevi. Erişim FLIR kayıt formu ve koşullarıyla (flir.com/oem/adas/adas-dataset-form/). **Kullanıcı 2026-11-23'te kabul etti** (akademik, yalnız test bölmesi, OOD). Ticari kullanım koşulları formun arkasında, tarafımızca metin olarak doğrulanmadı. Yeniden dağıtım yok. Atıf: FLIR ADAS + [zhang_2020_cfr]. Sokak sahnelerinde yayalar var, kimlik tespiti yapılmaz.

## 4. OOD sınıf eşlemesi ve değerlendirme protokolü (sıfır-atış; K5'te tek sefer)

| M3FD tahmini (id) | LLVIP GT | FLIR-aligned GT |
|---|---|---|
| People (0) | ← person | ← person |
| Car (1) | **puanlanmaz** (LLVIP'te car GT yok) | ← car |
| Bus (2), Truck (5) | puanlanmaz | **ANA:** puanlanmaz · duyarlılık satırı: tahmin Car'a yeniden adlandırılır, GT değişmez |
| Motorcycle (3) | puanlanmaz | puanlanmaz. **bicycle'a EŞLENMEZ** |
| Lamp (4) | puanlanmaz | puanlanmaz |
| GT bicycle / dog | — | **ANA:** yok-sayma bölgesi (`iscrowd=1`) · **EK:** GT'den çıkarılır (`coco_cikar.json`) |

- **Motorcycle↔bicycle eşlenmeme gerekçesi:** M3FD "Motorcycle" motorlu iki tekerli araçtır, FLIR "bicycle" pedallı bisiklettir. Görünüm (boyut, sürücü duruşu) ve termal imza (motor ısısı) farklı. Eşleme, sıfır-atış AP'sini sınıf tanımı farkıyla kirletir ve modelin göremediği bir anlamı ödüllendirir.
- **Yok-sayma (ANA) gerekçesi:** FLIR'de bisikletliler ayrıca `person` olarak etiketli. Bicycle kutularının **250/360**'ı (%69,4) bir person kutusuyla, bisiklet alanının >%20'si kadar örtüşüyor. Bisiklet gövdesine düşen People/Car tahminleri modelin bilemeyeceği bir sınıftan dolayı FP sayılmasın diye bu bölgeler yok sayılır. Dog (13) da aynı kurala tabi.
- **Metrik:** yalnız ortak sınıfların AP'si. LLVIP'te person AP (mAP50 ana, mAP50:95 ikincil). FLIR'de {People, Car} ortalaması, sınıf başına AP de raporlanır. pycocotools `catIds` = GT kategorileri olduğundan diğer sınıf tahminleri **otomatik olarak** dışarıda kalır.
- **Biçim denetimi (model YOK, GT'den sentetik tahmin; `data/meta/ood_bicim_denetimi.json`):** Değerlendiricinin `coco_degerlendir` fonksiyonuyla iki deneme yapıldı. (A) GT kutuları + her görüntüye sahte Lamp tahmini → iki veride, iki json'da **mAP50 = 100**: Lamp tahminleri puanlanmadı. (B) A + yok-sayma bölgelerine yüksek skorlu People tahmini → FLIR `coco.json` **100** (yok-sayma çalışıyor), `coco_cikar.json` **95,85** (People 91,70; aynı tahminler FP sayıldı).
- **Değerlendirici notu (deney-yürütücü, K5 öncesi):** mAP için `rakip_degerlendir.py` değişikliği gerekmiyor (`--bolum-dir data/ood/<ad>/test`). **FPPI/duyarlılık (`fp_say`) ise uyumsuz:** (i) GT dışı sınıf tahminlerini (Lamp, Bus, …) FP sayıyor, (ii) `iscrowd=1` bölgelerini GT olarak sayıyor. OOD FPPI'si için tahminler GT kategorilerine süzülmeli, crowd bölgeleri GT'den çıkarılmalı ve üzerine düşen tahminler yok sayılmalı.
- **Bozulma senaryoları (KULLANICI ONAYI 2026-12-08):** LLVIP ve FLIR testinde M3FD protokolündeki **9 senaryonun tamamı** koşulacak: temiz, rgb_karartma, ir_karartma, paket_kaybi_p30, paket_kaybi_p50, gurultu, bulaniklik, sis, ir_kontrast_kaybi. Bozulmalar **değerlendirme anında** `scripts/bozulma.py` (bozulma-v1, bozulma_seed=0) ile model giriş ölçeğinde uygulanır, **veriye gömülmez** (dönüştürülmüş görüntüler temiz). Her veri setinin README.md'sine yazıldı.
- **bozulma.py uyumu (ölçüldü; `data/meta/ood_bozulma_uyum.json`; 40'ar örnek × 9 senaryo × 2 rakip yeniden boyutlaması):**
  - Biçim/assert hatası: **0** (LLVIP ve FLIR).
  - IR kanal: LLVIP 3 kanallı (kanallar eşit), FLIR 1 kanallı. Değerlendirici iki durumda da `IMREAD_GRAYSCALE` ile HxW uint8 veriyor ve bu 1. kanalla aynı (40/40). `bozulma._gri` yoluna hiç girilmiyor.
  - Model ölçeği (imgsz 640, iki rakipte aynı): M3FD 1024×768 → 640×480 · LLVIP 1280×1024 → **640×512** (×0,5) · FLIR 640×512 → **640×512** (yeniden boyutlama yok).
  - **16 px şerit model ölçeğinde tanımlı:** M3FD'de 30 şerit (özgün ≈25,6 px), LLVIP'te 32 şerit (özgün ≈32 px), FLIR'de 32 şerit (özgün 16 px). Şeridin görüntü yüksekliğine oranı M3FD'de %3,33, OOD'de %3,13, yani model açısından neredeyse aynı. **Etkin kayıp oranı p30: OOD 10/32 = 0,3125, M3FD 9/30 = 0,300** (`round(p·n)` yuvarlaması; +1,25 puan daha şiddetli). p50: ikisinde de 0,500. Rapor ederken not düşülmeli, düzeltme yapılmaz (protokol sabit).
  - Gürültü σ, bulanıklık σ ve sis (mapsize 1024) model ölçeğinde tanımlı olduğu için üç veride aynı anlamı taşıyor. Fark: LLVIP RGB zaten karanlık (medyan parlaklık 39). Bu nedenle `rgb_karartma` ve `sis` LLVIP'te M3FD'ye göre daha az bilgi kaybettirir. Senaryolar arası karşılaştırmada bu taban farkı yazılmalı.
- **Colab paketleri** (`data/ood_paket/`; Drive kopyası `<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/data/ood/`, sha256 Drive'da yeniden ölçüldü ve eşleşti):
  - `ood_llvip_test.zip`: 779.295.189 bayt, 10.397 üye, sha256 `bdc7befbe3468c888b534a06a7a282fe063fbfcae0eb7b523d222eb4592b5623`.
  - `ood_flir_test.zip`: 196.115.560 bayt, 3.047 üye, sha256 `34eb133cc914daa18fde3346a3d18b9708f22acf3d89e9f9ccbc061358e8284c`.
  - Açma: `unzip -q ood_<ad>_test.zip -d /content/data` → `/content/data/ood/<ad>/test` (zip içindeki `data.yaml` `path: /content/data/ood/<ad>`). Doğrulama: `test/.tamam` = liste imzası (`llvip 12eb83821d77…`, `flir f0e22242ccd3…`).
- **Literatürde M3FD→LLVIP/FLIR çapraz değerlendirme:** füzyon dedektörüyle yapılmış bir çalışma **bulunamadı** (2026-12-08'de yeniden arandı). En yakını LYNRED-MDS tanımlayıcısı [arbez_2026_lynredmds; arXiv 2607.01871]: YOLOv8n tek-modalite, yalnız person, 200 epoch, veri setleri arası çapraz tablo (`literatur-cipa.md` §OOD: M3FD→LLVIP IR 0,29 / RGB 0,23; M3FD→FLIR IR 0,67 / RGB 0,42 mAP50). Tablonun yönelimi ve hangi bölmenin test olduğu belirsiz. PDF metni bu oturumda çözülemedi, protokol doğrulanmadı. Bu yüzden bizim için doğrudan kıyas değil, yalnız büyüklük mertebesi.

## 5. Literatürle uyum
| kalem | literatür / topic.md | ölçülen | durum |
|---|---|---|---|
| M3FD çift sayısı | 4.200 (README) | 4.200 | uyumlu |
| Etiket sayısı | 34.407 (README) | 34.407 | uyumlu |
| Çözünürlük | "1024×768 (mostly)" | 3.926/4.200 (%93,5) 1024×768, 8 başka boyut | uyumlu |
| Anotasyon biçimi | README "YOLO txt" | arşivde yalnız VOC XML | **uyumsuz**: README bölme-meta düzenini tarif ediyor, arşiv ham XML içeriyor |
| Resmî bölme | topic.md: "resmî tespit bölmesi yok (literatürde rastgele bölme)" | arşivde `meta/` yok (doğrulandı). Literatürde sahne bölmesi de var (DAMSDet, EME) | topic.md'deki "literatürde rastgele" ifadesi eksik: ANA = DAMSDet sahne bölmesi (şef kararı) |
| DAMSDet bölmesi | 3.368 / 831 | 3.368 / 831 (+01300 dışlanmış = 4.199) | uyumlu. Eksik kare bulundu (bozuk çift) |
| EME zxSplit | 2.905 / 1.295, 73 segment | 2.905 / 1.295, örtük 73 segment | uyumlu |
| Liang 8:2 | 3.360 / 840 (liste yayımlı değil) | lituyum8020 3.360 / 840 (seed=0, **aynı liste değil**) | sayı uyumlu, kareler farklı |
| DAMSDet COCO json | test 831 görüntü / 7.074 kutu | 831 / 7.074, kutu düzeyinde %100 eşleşme | uyumlu |
| LLVIP çift / bölme | 15.488 = 12.025 / 3.463 (README, makale) | arşiv 12.025 / 3.463 | uyumlu |
| LLVIP çözünürlük | `literatur-cipa.md` §OOD: görünür 1920×1080, IR 1280×720 | **RGB ve IR 1280×1024** (3.463/3.463; XML de 1280×1024) | **uyumsuz**: not büyük olasılıkla ham kamera çözünürlüğünü veriyor, yayımlanan veri hizalanmış ve kırpılmış 1280×1024. `literatur-cipa` düzeltilmeli |
| LLVIP test kutu | DAMSDet val.json 8.302 | 8.302, kutu düzeyinde %100 eşleşme | uyumlu |
| FLIR-aligned bölme | 5.142 = 4.129 / 1.013 [zhang_2020_cfr] | 4.129 / 1.013 (train/validation listeleri) | uyumlu. "test" = `align_validation.txt` |
| FLIR-aligned sınıflar | person / car / bicycle (CFT nc=3, DAMSDet 3) | + **dog 13** (test), 95 (train) | küçük uyumsuzluk: XML'de dog var, literatür atıyor. Bizde dog yok-sayma bölgesi |
| FLIR test kutu | DAMSDet val.json 8.591 | 8.591/8.591 eşleşti (+13 dog) | uyumlu |

## 6. Belirsizlikler ve açık kararlar
1. **sahne/val nadir sınıf sayıları küçük:** Bus 38, Motorcycle 38, Truck 37, Lamp 85 nesne. Val People ağırlıklı (2.427), test Car ağırlıklı (3.623). Val mAP50 nadir sınıflarda gürültülü olacak ve val/test dağılımı farklı. Seçenek (şef kararı): (a) olduğu gibi kalır; (b) önceden yazılmış bir ölçütle, yalnız train havuzuna bakarak sınıf-dengeli blok seçimi (ör. val sınıf oranının havuz oranına uzaklığını en aza indiren seed ∈ {0..9}). Test etkilenmez. Şu an (a) uygulanıyor.
2. **DAMSDet sahne bölmesi EME-segment düzeyinde tam temiz değil:** 831 test karesinin 375'i, train ile ortak 10 video segmentinde. Yakın-kopya oranı ise düşük (RGB ≤4: %3,25). Makalede "sahne bölmesi (DAMSDet)" olarak yazılmalı, "segment-ayrık" denmemeli.
3. **lituyum8020'de bozuk çift 01300 train'de** (eşi 00536 ve 00539 de train'de, dolayısıyla test sızıntısı yok). Literatür 8:2'nin tüm 4.200 kareyi kullandığı varsayıldığı için korundu. Kalibrasyon koşumunda etkisi ihmal edilebilir (1/3.360).
4. **Ultralytics yol kuralı:** Stok Ultralytics `/images/` → `/labels/` değişimi yapar. `images_rgb/` dizin adı bu kurala uymadığı için tek-akış stok yükleyici etiketleri bulamaz. Çift-akış yükleyici `images_rgb|images_ir → labels` eşlemesini kendisi yapmalı (rakip-kurucu / deney-yürütücü için not).
5. **OOD (2026-12-08):** (a) LLVIP `260037`/`260173` RGB bayt-aynı → korundu (literatür 3.463). (b) Hizalama yalnız vekil ölçüyle denetlendi; FLIR'de p95 kayma 27,8 px (artık kayma). (c) LLVIP test içi yakın-kopya %62 → K5'te blok bootstrap. (d) `fp_say` OOD için uyarlanmalı (§4). (e) p30 etkin oranı OOD'de 0,3125 (M3FD 0,300). (f) LYNRED-MDS çapraz tablo protokolü doğrulanmadı. (g) Zip'ler programatik indirilmedi (kullanıcı Drive kopyası); hash'ler sabitlendi.
6. M3FD için Colab'da zip'in sha256 doğrulaması 6,1 GB okur. Drive'dan doğrudan değil, `/content`'e kopyaladıktan sonra yapılmalı.
