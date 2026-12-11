# Rakip Kurulumu (K3): CFT + çift-akış YOLOv8n orta-füzyon (+ yalnız-RGB / yalnız-IR)

*rakip-kurucu · ilk kurulum 2026-11-23 · bu dosya 2026-11-26.* Rakip kodu (`baselines/cft/`, `baselines/yolov11rgbt/`)
**değiştirilmedi**. Sürüm uyumu yamaları yalnız bellekte, sarmalayıcılarda yapılıyor; ayrıntılar `baselines/PATCHES.md`'de.
Hesaplama hedefi Colab Pro **NVIDIA L4** (topic.md, K1 kullanıcı kararı). Yerel GTX 1650 yalnız duman testi için.

## 1. Pinler (R1)

| rakip | repo (lisans) | commit | yer |
|---|---|---|---|
| CFT (Fang vd. 2021, arXiv 2111.00273) | github.com/DocF/multispectral-object-detection (AGPL-3.0) | `fb591c9b163177c0e950db08e213e24ddc912d41` (2024-05-19) | `baselines/cft/` |
| çift-akış YOLOv8n orta-füzyon + yalnız-RGB/IR YOLOv8n | github.com/wandahangFY/YOLOv11-RGBT (AGPL-3.0; repo içi Ultralytics çatalı 8.3.75) | `9cc2e208a3d3e8452e15b5ef47e1c536766aa1f7` (2025-12-15) | `baselines/yolov11rgbt/` |
| CFT ön-eğitim ağırlığı | README "yolov5 weights (pre-train)" → `yolov5l.pt`, Google Drive id `12OFGLF73CqTgOCMJAycZ8lB4eW19D0nb` | sha256 `3edc11d910d99b744b01138c2f05c58e81f91d9a307d5ee1409e01ac6857ddbf` (94,6 MB) | `baselines/agirliklar/yolov5l.pt` |

Bütünlük denetimi: `git -C baselines/cft status --porcelain` ve `git -C baselines/yolov11rgbt status --porcelain` boş
olmalı (yalnız `__pycache__/`). 2026-11-26'da denetlendi, ikisi de temiz. Colab'da defter hücre 3, `baselines/`
dosyalarını paket SHA256 listesiyle karşılaştırıyor.

## 2. Kopyala-çalıştır kurulum (yerel, Windows, Git Bash)

```bash
WS="<WS>"
cd "$WS/rakip"
git clone https://github.com/DocF/multispectral-object-detection cft
git -C cft checkout fb591c9b163177c0e950db08e213e24ddc912d41
git clone https://github.com/wandahangFY/YOLOv11-RGBT yolov11rgbt
git -C yolov11rgbt checkout 9cc2e208a3d3e8452e15b5ef47e1c536766aa1f7

# CFT ön-eğitim ağırlığı (README bağlantısı) + sha256
mkdir -p agirliklar
"$WS/env/.venv/Scripts/python.exe" -m gdown 12OFGLF73CqTgOCMJAycZ8lB4eW19D0nb -O agirliklar/yolov5l.pt
sha256sum agirliklar/yolov5l.pt   # 3edc11d910d99b744b01138c2f05c58e81f91d9a307d5ee1409e01ac6857ddbf

# deney venv'i (env/SETUP.md) + rakip ek bağımlılıkları; kilit dosyası
cd "$WS/env"
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv/Scripts/python.exe -r requirements-colab.txt
uv pip freeze --python .venv/Scripts/python.exe > requirements.lock
```

**Sürümler** (`env/requirements.lock`): Python 3.11 · torch 2.5.1+cu121 · torchvision 0.20.1+cu121 · numpy 2.4.6 ·
opencv-python 5.1.0.95 · pycocotools 2.0.11 · timm 1.0.31 · einops 0.8.2 · scipy 1.17.1 · efficientnet-pytorch 0.7.1 ·
tensorboard 2.21.0. Pip `ultralytics` 8.3.40 venv'de kurulu, ama YOLOv8 kolları **repo içi çatalı (8.3.75)** kullanıyor
(`_egit_rgbt.py` çatalı `sys.path[0]`'a koyuyor ve modül yolunu doğruluyor). Colab'da pip `ultralytics` hiç kurulmuyor.
torch 2.5.1'e pinlenme nedeni şu: torch ≥2.6'da `torch.load` varsayılanı `weights_only=True` oldu ve CFT'nin pickle'lı
`yolov5l.pt` dosyasını reddediyor (PATCHES.md).

**Colab (L4):** kurulum defter hücre 3'te yapılıyor. torch/torchvision cu121 dizininden, geri kalanı
`env/requirements-colab.txt` dosyasından aynı pinlerle geliyor. Gerçek ortam `env/ortam-colab-<kuyruk>.json` ve
`env/requirements-colab-<kuyruk>.lock` dosyalarına yazılıyor.

## 3. Koşum komutları

Metrik köprüsü `scripts/rakip_kos.py`. Rakibi kendi eğitim koduyla eğitiyor, sonra ortak pycocotools değerlendiricisiyle
(`scripts/rakip_degerlendir.py`) temiz val ve 8 DDIL/bozulma senaryosunda ölçüyor. Sonuç `{RUN_DIR}/metrics.json`'a
(standart sözlük, mAP'ler yüzde olarak) yazılıyor. Tahminler `{RUN_DIR}/degerlendirme/preds_<senaryo>.json.gz`'de,
canlı ilerleme `progress.json`'da. Test **yazılmıyor**: `--test` ancak `DDIL_TEST_KILIDI=ACIK` ile açılıyor ve
`test_kilitli.json`'a ayrı yazıyor.

```bash
cd "$WS"
SK="<WS>/tools"
VPY="$WS/env/.venv/Scripts/python.exe"
# Yerel duman. kosum.py'yi torch'lu venv ile çalıştır: --gpu-zorunlu torch import ediyor, uv Python'da torch yok.
PYTHONIOENCODING=utf-8 "$VPY" "$SK/kosum.py" --kok . --varyant cft_duman_yerel --seed 0 --asama 1 --gpu-zorunlu \
  -- "$VPY" scripts/rakip_kos.py --rakip cft --bolme duman --seed 0 --epochs 1 --imgsz 320 --batch 2 --amp kapali --run-dir {RUN_DIR}
PYTHONIOENCODING=utf-8 "$VPY" "$SK/kosum.py" --kok . --varyant yolov8_dual_duman_yerel --seed 0 --asama 1 --gpu-zorunlu \
  -- "$VPY" scripts/rakip_kos.py --rakip yolov8_dual --bolme duman --seed 0 --epochs 2 --imgsz 320 --batch 8 --amp kapali --run-dir {RUN_DIR}
# Tam koşumlar YALNIZ kuyruktan (Colab defterleri, kosum-izleme K1): queues/k3-yolo.jsonl, queues/k3-cft.jsonl
python orkestra/kuyruk.py --kok . kos k3-yolo --kademeli --paralel 1    # colab/k3_baseline.ipynb hücre 5
python orkestra/kuyruk.py --kok . kos k3-cft  --kademeli --paralel 1    # colab/k3_cft.ipynb hücre 5
```

**Kuyruklar (ön-kayıtlı, BAŞLATILMADI):**

| kuyruk | aşama | satırlar | ayar |
|---|---|---|---|
| `k3-yolo` | 1 duman | `yolov8_{dual,rgb,ir}_duman` s0 | m3fd_duman, 2 ep, 320, batch 8 |
| | 2 ön-uçuş | `yolov8_dual_onucus` s0,s1 · `yolov8_rgb_onucus` s0 · `yolov8_ir_onucus` s0 | sahne, 640, 20 ep, batch 16 |
| | 3 kalibrasyon | `yolov8_dual_kalib` s0 | lit8020 (3360/840), 640, **300 ep** (literatür protokolü) |
| | 4 tam | `yolov8_{rgb,ir,dual}` s0,1,2 | sahne, 640, **100 ep** (P1, kullanıcı kararı 2026-11-26) |
| `k3-cft` | 1 duman | `cft_duman` s0 | m3fd_duman, 1 ep, 320, batch 4 |
| | 2 ön-uçuş | `cft_onucus` s0,s1 | sahne, 640, 6 ep, batch 16, **bütçe kapısı epoch ≤156 s** |
| | 3 tam | `cft` s0,1,2 | sahne, 640, 100 ep, batch 16 (repo varsayılanı) |

Beklenti ön-kayıtları: `queues/k3-yolo.beklenti.json`, `queues/k3-cft.beklenti.json`. Çapraz-koşum tavanları (§6 kural 1)
`scripts/beklenti_ozel.py` ile uygulanıyor (defter hücre 6).

**Replikasyon kapısı (şef, kuyruklar bittikten sonra):**
```bash
python SK/replikasyon_kapisi.py --kok WS --baseline cft --metrik val_map50 --lit 68.2 --tolerans 2.0 \
  --kaynak "Guo vd. 2024 DAMSDet (ECCV) Tablo 1: CFT M3FD mAP50=68.2, sahne bölmesi 3368/831, 640"
python SK/replikasyon_kapisi.py --kok WS --baseline cft --metrik val_map5095 --lit 42.5 --tolerans 2.5 \
  --kaynak "Guo vd. 2024 DAMSDet Tablo 1: CFT M3FD mAP=42.5"
python SK/replikasyon_kapisi.py --kok WS --baseline yolov8_dual_kalib --metrik val_map50 --lit 79.7 --lit-ust 81.16 \
  --tolerans 1.6 --min-seed 1 --kaynak "Ning vd. 2025 Sensors T3/6 (79.7); Wan vd. 2025 YOLOv11-RGBT T11 (81.16); 8:2 3360/840, 300 ep"
```
Sahne bölmesindeki çift-akış YOLOv8n için literatür değeri yok, bu yüzden ana kapı SARI-gerekçeli (R2(b)).

## 4. Protokol farkları (R3)

Resmî/literatür protokolünden **her** sapma aşağıda. "Etki yönü" sütunu, farkın rakibi güçlendirip güçlendirmediğini
gösteriyor (saman adam denetimi).

| # | konu | literatür / resmî | bizde | gerekçe | rakibe etki yönü |
|---|---|---|---|---|---|
| **P1** | **YOLO sahne tam koşumları (dual/RGB/IR) epoch** | 300 ep (Wan vd. 2025 T11, YOLOv11-RGBT `train_RGBT.py`) | **100 ep** (aşama 4, 9 koşum). Kalibrasyon (lit8020) **300 ep olarak kaldı** | **KULLANICI KARARI 2026-11-26 (bütçe seçeneği a), koşum öncesi.** Literatür protokolüyle K3 ≈32–34 L4-sa tutuyordu, 25 L4-sa toplam bütçeyi tek başına aşıyordu (§6). Kuyruk hiç başlatılmamıştı, bu yüzden ön-kayıt koşumdan önce güncellendi (`k3-yolo.beklenti.json` `_degisiklik_gunlugu`) | **Zayıflatabilir.** Sıfırdan (ön-eğitimsiz) YOLOv8n 100 epoch'ta tam yakınsamayabilir, mutlak mAP 300 ep'e göre düşük çıkabilir. Telafi: (i) uygulama doğruluğu kalibrasyonda 300 ep ile ayrıca sınanıyor; (ii) sahne bölmesindeki bütün YOLO kolları **ve K4 varyantları** aynı 100 ep bütçesiyle eğitiliyor, yani karşılaştırma eşit bütçeli; (iii) lr çizelgesi (lineer, lrf) ve `close_mosaic=10` Ultralytics'te epoch sayısına göre ölçekleniyor, kısaltılmış çizelge kesilmiş değil tam. **Makalede beyan edilecek.** Aşama 4 makullük alt sınırları 5 puan gevşetildi (dual 45 / RGB 40 / IR 35) |
| P2 | eğitim verisi | DAMSDet sahne bölmesi 3.368 train / 831 test (test aynı zamanda val) | 2.948 train + 420 val (train'den ardışık 10 segment, R1/R6). 831 test kilitli | Seçim val'de, test K5'e kadar kilitli (deney sözleşmesi M4) | **Zayıflatabilir** (−%12,5 eğitim verisi). Replikasyon val'de, literatür değeri test'te → dağılım farkı olası (R5: testin 375/831 karesi train segmentleriyle ortak) |
| P3 | CFT epoch | DAMSDet T1'de CFT için 50 ep (DAMSDet'in kendi ayarı; CFT'nin eğitim ayarı yazılmamış) | 100 ep (CFT repo `train.py` varsayılanı) | Resmî kod varsayılanı esas alındı (R3) | Nötr/güçlendirir |
| P4 | değerlendirme | DAMSDet: COCO json + PaddleDetection (pycocotools); repolar kendi `ap_per_class` değerlerini raporluyor | Bütün rakipler **aynı pycocotools** değerlendiricisiyle (`rakip_degerlendir.py`) ölçülüyor. Rakibin kendi değeri `val_map50_ic` olarak ayrıca yazılıyor | Adil karşılaştırma (literatur-cipa §5). Doğrulama: YOLOv8n çatal `val()` 11.69/6.93 ↔ ortak 11.46/6.87; CFT iç 0.0327 ↔ ortak 0.0334 (2026-11-23); CFT duman 2026-11-26 iç 0.063 ↔ ortak 0.066 | Nötr |
| P5 | CFT seed | repo `init_seeds(2+rank)` → her koşumda seed 1 | `--seed` bağlı (Y3, bellekte). cudnn `benchmark=True, deterministic=False` repo dalıyla aynı | 3 seed'in gerçekten farklı olması için (R5) | Nötr |
| P6 | uyumluluk yamaları Y1–Y6 | — | `baselines/PATCHES.md` (np takma adları, torch clamp, check_requirements no-op, np.trapz) | 2021 kodu ↔ güncel kütüphaneler | Nötr (sayısal sonucu değiştirmiyor) |
| P7 | AMP | repo varsayılanı açık | Colab L4: **açık** (repo davranışı). Yerel duman: kapalı (`--amp kapali`, GTX 16xx FP16 riski) | Duman yalnız kod yolunu sınıyor | Nötr (tam koşumlarda repo davranışı) |
| P8 | kalibrasyon bölmesi | Liang 8:2 (3.360/840; liste yayımlanmamış) | kendi rastgele 80/20 listemiz (3.360/840, seed 0, `data/splits/`) | Liste yayımlanmadığı için protokol düzeyinde replikasyon | Nötr. **Kalibrasyon modeli sahne testinde ASLA kullanılmaz** (val yarısı sahne testiyle örtüşüyor) |
| P9 | bozuk çift 01300 | DAMSDet listesinde zaten yok | dışlandı | RGB/IR başka karelerin kopyası (K2) | Nötr |
| P10 | YOLO önbellek/işçi | — | Colab `cache=ram`, `workers=8`. Yerel `cache=False`, `workers=2` | Yalnız hız | Nötr |
| P10-DÜZELTME (2026-12-06) | YOLO önbellek | Wan checkpoint `cache=False` | **`cache=False`** (kalibrasyon v2); sahne/K4: `False` ya da `disk`; **`ram` YASAK** | Çatal (Ultralytics 8.3.75) `cache=ram` ile mozaik eş tamponunu ~128 görüntüde donduruyor (upstream PR #20474 / 8.3.129 düzeltmesi çatalda yok). Eski "yalnız hız / nötr" sınıflaması YANLIŞTI — `baselines/DIAGNOSIS-calib-2026-12-06.md` | Eski ayar rakibi ~7 mAP50 zayıflatıyordu; düzeltme rakibi güçlendirir |
| P12 (2026-12-06) | close_mosaic | Wan checkpoint `close_mosaic=0` | kalibrasyon v2: 0 (literatür ayarı); sahne tam koşumları: **0** (KULLANICI KARARI 2026-12-06; kuyruk k3-yolo-v3) | Literatür değerini üreten ayar | Nötr/güçlendirir |
| P13 (2026-12-07) | sahne val beklentisi | literatür değerleri test kümelerinde (segment-ortak) | val segment-ayrık; val'de mutlak literatür aralığı YOK, mekanik + ölçülmüş-taban kuralları; CFT replikasyonu K5 testinde | Kullanıcı kararı; teşhis results/teshis-sahne-val-2026-12-07.md | Nötr (karşılaştırma testte) |
| P14 (2026-12-07) | taban ön-eğitimi | Wan T11 ön-eğitimsiz; CFT README yolov5l.pt (COCO) | dual/RGB/IR YOLOv8n ön-eğitimsiz; CFT COCO ön-eğitimli | Kullanıcı kararı (bütçe + replike edilen protokol) | Taban zayıf olabilir → göreli kazanç ve güçlü kollar (geç-füzyon, modalite-dropout) ile raporlanır |
| P11 | CFT en iyi ağırlık | repo `fitness` = 0.1·mAP50 + 0.9·mAP75 | aynen korunuyor | Repo davranışı (PATCHES.md "yama olmayan") | Nötr (raporlanan değer best.pt'nin ortak değerlendirmesi) |

Kırmızı çizgi denetimi: augmentation, lr, optimizer, giriş boyutu, ön-eğitim, batch **değiştirilmedi** (YOLO: SGD,
640, batch 16, ön-eğitimsiz, varsayılan hiperparametreler; CFT: `hyp.scratch.yaml`, yolov5l.pt, 640, batch 16).
Epoch farkı (P1) gizlenmiyor, tam koşum diye sunulmuyor: koşum etiketlerinde
"100ep sahne (kullanıcı kararı 2026-11-26, bütçe; lit. 300ep)" yazıyor.

## 5. Yerel duman süreleri (GTX 1650 4 GB, FP32, AMP kapalı)

| run | rc | toplam | eğitim | değerlendirme (9 senaryo) | not |
|---|---|---|---|---|---|
| `runs/20261123-225120_yolov8_dual_duman_yerel_s0` | 0 | 72,7 s | 45,2 s (2 ep, 320, b8) | 16,5 s | 4,36 M param, gecikme 20,6 ms |
| `runs/20261123-225233_yolov8_rgb_duman_yerel_s0` | 0 | 58,7 s | | | |
| `runs/20261123-225332_yolov8_ir_duman_yerel_s0` | 0 | 66,6 s | | | |
| `runs/20261126-143449_cft_duman_yerel_s0` | 0 | **266,3 s** | 202,0 s (1 ep, 320, b2; en çok 4,65 GB ayırdı) | 43,5 s | 206,2 M param, gecikme 88,4 ms/kare; val mAP50 0,066 (iç 0,063; 1 epoch'ta ~0 beklenir); 9 senaryonun hepsi metrics.json'da, `preds_*.json.gz` 9 dosya |
| `runs/20261126-143442_cft_duman_yerel_s0` | 97 | — | — | — | Araç hatası: kosum.py torch'suz uv Python ile `--gpu-zorunlu` çalıştırıldı, GPU denetimi torch import edemedi. Rakiple ilgisi yok; doğru yorumlayıcıyla 7 s sonra yeniden koşuldu (üstteki satır) |

CFT dumanı 2026-11-23'teki damgasız denemede 355 s eğitim sürmüştü. O sırada GPU'da Unity ~2 GB tutuyordu ve bellek
paylaşımlı RAM'e taşıyordu. 2026-11-26'da GPU boştu.

## 6. Süre / bütçe tahmini (L4, P1 sonrası)

Varsayımlar (tahmin; ön-uçuşta `epoch_sure_sn` ile ölçülecek): YOLOv8n dual ≈27 s/epoch, yalnız-RGB/IR ≈20 s/epoch
(2.948 görüntü, batch 16, AMP, RAM önbellek). Kalibrasyon ≈31 s/epoch (3.360 görüntü). CFT ≈110–156 s/epoch
(yolov5l çift-akış + 3 transformer; ölçülmedi, 156 s = bütçe kapısı). Değerlendirme (9 senaryo × 420 görüntü):
YOLO ≈3–5 dk, CFT ≈8 dk.

| kuyruk | kalem | L4-saat |
|---|---|---|
| k3-yolo | kurulum + veri (pip, 6,1 GB kopya, veri_hazirla) | 0,4 |
| | a1 duman (3) | 0,15 |
| | a2 ön-uçuş (4 × 20 ep + değerlendirme) | 0,85 |
| | a3 kalibrasyon (300 ep) | 2,7 |
| | a4 tam (3 dual + 6 tek-modalite × 100 ep + değerlendirme) | 6,3 |
| | **toplam** | **≈ 10,4 (9–12)** |
| k3-cft | kurulum + veri + duman | 0,5 |
| | a2 ön-uçuş (2 × 6 ep) | 0,6 |
| | a3 tam (3 × 100 ep × 110–156 s + değerlendirme) | 9,6–13,4 |
| | **toplam** | **≈ 11–14,5** |
| **K3** | | **≈ 21–26 (merkez ≈ 23)** |

Eski plan (300 ep) K3 ≈32–34 L4-sa idi. Şimdi **25 L4-sa bütçeden K4+K5'e ≈ 0–4 L4-sa (merkez ≈2) kalıyor.**
K4 planı (topic.md: ≤4 tur × ≤3 kart × 1 seed × 50 ep eleme ≈0,5 sa/kart; TUT adayı 3 seed × 100 ep ≈2,5 sa; ilke 4
gereği bozulma artırmalı YOLO rakip kolu 3 seed ≈2,5 sa; K5 test + OOD ≈0,5 sa) en az ≈6–12 L4-sa istiyor.
**Bütçe K3 sonrasında hâlâ yetersiz.** CFT ön-uçuşunda gerçek epoch süresi ölçülünce kesinleşecek; karar
kullanıcının (bütçe artışı ya da K4 kapsamının daraltılması).

Duvar saati: iki defter paralel çalışırsa (Colab Pro 2 oturum) ≈12–14 saat. Her kuyruk tek oturuma (≤24 sa) sığıyor.

## 7. Bilinen riskler

- **CFT L4 bellek:** 206 M param (ağırlık + grad + momentum + EMA ≈3,3 GB statik). 640/batch 16/AMP aktivasyonları
  24 GB'a yaklaşabilir (yerel 320/b2 FP32'de en çok 4,65 GB). OOM olursa ön-uçuş rc≠0 olur ve kuyruk durur → şef.
  Olası çözüm: `--batch 8`. YOLOv5 `nbs=64` gradyan biriktirmesi etkin batch'i 64'te tutuyor, fark yalnız BN
  istatistiğinde kalıyor. Yine de protokol farkı olarak yazılır ve kullanıcıya sorulur.
- CFT `best.pt` repo fitness'ıyla (mAP75 ağırlıklı) seçiliyor (P11).
- Çatalın AMP denetimi `yolo11n.pt` indiriyor. Başarısız olursa AMP kendiliğinden kapanıyor (yalnız hız; log'da görülür).
- İki defter aynı Drive `runs/BILDIRIM.log`'a yazıyor (eşzamanlı ekleme çakışabilir, yalnız log).
- Defter hücre 5b (devam) ve 6 Colab'da hiç sınanmadı (yalnız statik/sözdizimi denetimi).

## 8. K5 dış rakip: DAMSDet (2026-12-08)
Ayrıntı: `baselines/damsdet/SETUP.md` (pin `faeed361`, Apache-2.0, yayımlı m3fd ağırlığı eğitimsiz, Paddle ortamı
`env/.venv-paddle` + `env/requirements-paddle.lock`, köprü `scripts/damsdet_kos.py`, kuyruk `k5-damsdet` YAZILDI/BAŞLATILMADI).
