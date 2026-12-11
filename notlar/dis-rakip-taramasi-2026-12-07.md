# Dış Rakip Taraması — DDIL EO/IR (M3FD, RGB-T füzyon tespiti)

*Hazırlayan: literatur-arastirmacisi · Tarih: 2026-12-07 · Tüm URL'lere erişim: 2026-12-07*
*Dayanak: `notlar/literatur-cipa.md` (2026-11-23). Orada doğrulanan künyeler/bölme bilgileri tekrar araştırılmadı, yalnız güncellendi. Kaynağı gösterilemeyen sayı yazılmadı. "BULUNAMADI" = birincil kaynakta yok / taramada çıkmadı; "tahmin" = benim hesabım (kaynak değil), açıkça işaretli.*

---

## 0. Karar kutusu

| Konu | Sonuç |
|---|---|
| **K5'e eklenecek tek güçlü aday** | **DAMSDet (ECCV 2024), yayımlanmış `m3fd_best_model.pdparams` ağırlığıyla, eğitimsiz.** Taranan adaylar içinde **DAMSDet sahne bölmesinde (3.368/831) eğitildiği kanıtlanabilen tek yayımlı M3FD ağırlığı** budur (config `m3fd_train_new.json` ile eğitir). |
| Adillik notu | Bizim val (420 kare) DAMSDet train'inden ayrıldığı için DAMSDet ağırlığı val'i **görmüştür** → **yalnız TEST (831) üzerinde, K5'te bir kez** değerlendirilebilir. Ayrıca DAMSDet `--eval` ile en iyi checkpoint'i **kendi val'ine = bizim test kümemize** göre seçmiştir → temiz test skoru iyimser yanlıdır (bkz. §2.1). |
| Maliyet | Yalnız çıkarım. Tahmin: 831 çift × koşul sayısı; L4'te ≲0.5 L4-saat ya da yerel GTX 1650'de birkaç saat (bkz. §4). |
| İkinci aday | **Hesaplamalı ikinci rakip önerilmez.** Yerine: aynı 831 test kümesinde DAMSDet/CFT/ICAFusion için **eksik-modalite literatür değerleri** zaten var (Scarf-DETR Tablo 1) → K5 bulgumuz için "kaynak: literatür" çapraz-kontrolü olarak kullanılır, GPU harcanmaz. Bütçe kalırsa tek seçenek Scarf-DETR yeniden eğitimi (yüksek risk). |
| 8:2 rastgele bölmede eğitilmiş yayımlı ağırlıklar | IRDFusion, MS2Fusion, DEYOLO, YOLOv11-RGBT ağırlıkları **bizim test kümemizle kirlenmiştir** (rastgele %80 train, DAMSDet test karelerinin beklenen ~%80'ini içerir — hesap, kaynak değil) → **kullanılmamalı**. |

---

## 1. Ana aday tablosu

Sütun kısaltmaları: **Bölme** = M3FD sonucu hangi bölmede; **Ağırlık** = M3FD için yayımlanmış ağırlık; **Ent.** = bizim hattımıza entegrasyon zorluğu (pycocotools, iki ayrı görüntü, bozulmanın girdi görüntüsüne uygulanması); **Dayanıklılık** = sensör kaybı/bozulma deneyi daha önce raporlanmış mı.

### 1.1 İstenen altı aday

| Aday | Künye / yıl / venue | Resmî kod · lisans · son commit | Çerçeve | M3FD sonucu (bölme → değer) | M3FD ağırlığı (bölme kanıtı) | Eğitim maliyeti | Ent. | Dayanıklılık raporu |
|---|---|---|---|---|---|---|---|---|
| **DAMSDet** [guo_2024_damsdet] | Guo, Gao, Liu, Meng, Gao; ECCV 2024 (LNCS, s. 464–481) | github.com/gjj45/DAMSDet · **Apache-2.0** · `faeed361` (2024-07-23, README) · 13 açık issue | PaddlePaddle 2.5 + paketlenmiş PaddleDetection (`ppdet/`), CUDA 11.7, Py3.8 | **DAMSDet sahne 3.368/831 → 80.2 mAP50 / 56.0 mAP75 / 52.9 mAP** (Tablo 1) | **VAR**: `m3fd_best_model.pdparams`, Drive `1V1ohLT2YeUyX_AcMogO8tnWFiHqMgLvH`. Kanıt: README "M3FD" bağlantısı + `configs/datasets/coco_detection_m3fd.yml` → TrainDataset `m3fd_train_new.json`, EvalDataset `m3fd_val_new.json`; eğitim komutu `--eval` ile `best_model` (val = 831) | R50-vd, COCO ön-eğitim; 50 ep, lr 1e-4, AdamW, bs 4 (reader), 640×640, 1×RTX3090; 0.117 s/kare (makale). Param sayısı makalede **BULUNAMADI** (issue #14 soruyor, yanıt yok) | **Düşük–orta**: iki ayrı klasör (`val_vis_img`, `val_ir_img`) okur → bozulmuş görüntüleri diske yazıp aynı yapı yeterli; çıktı COCO bbox json → pycocotools. Riskler: Paddle kurulumu, dosya adı eşlemesi (00000.png ↔ M3FD adları), `ms_deformable_attn` özel op'u (bkz. §4) | Kendi makalesinde **YOK** (yalnız "aşırı hizasızlıkta zayıf olabilir" sınırlılığı). **Bağımsız: VAR** — aynı 831 testte VIS-only 71.6, IR-only 44.4 mAP50 [yang_2025_scarfdetr] Tablo 1 (bkz. §3) |
| **C2Former** [yuan_2024_c2former] | Yuan, Wei; IEEE TGRS 62, 2024, DOI 10.1109/TGRS.2024.3376819 | github.com/yuanmaoxun/C2Former · **lisans yok** · `64291fb4` (2024-05-09, "init release code") | MMRotate (S2ANet tabanlı; sürüm yazmıyor) — yönelimli (OBB) tespit | Kendi makalesinde **YOK** (DroneVehicle, KAIST). Üçüncü taraf: DLRMamba Tablo III'te 74.2 mAP50, **bölme belirtilmemiş**, yeniden eğitim mi kopya mı belirsiz [zhang_2026_dlrmamba] | **YOK** (README'de ağırlık bağlantısı yok; yalnız KAIST sonuç dosyası) | Param/epoch **BULUNAMADI** (incelenmedi; M3FD yapılandırması yok → sıfırdan uyarlama) | **Yüksek**: OBB/mmrotate → yatay kutuya ve M3FD'ye uyarlama + tam eğitim | **YOK** (M3FD'de) |
| **ICAFusion** [shen_2024_icafusion] | Shen vd.; Pattern Recognition 145:109913, 2024 | github.com/chanchanchan97/ICAFusion · **AGPL-3.0** · `6c06b831` (2026-06-03, "update more dataset results") | YOLOv5 çatalı (CFT ile aynı aile; `detect_twostream.py`) | (a) DAMSDet sahne → **67.8 / 41.9** [guo_2024_damsdet] Tablo 1; (b) README: **88.2 mAP50**, bölme yazmıyor (değer aralığı 8:2'ye işaret eder — çıkarım) | **YOK** (yalnız KAIST ve FLIR-aligned, Baidu) | ~120.2M param; 60 ep, bs 8, 640, 1×RTX3090 (makale) | **Orta**: CFT ile aynı YOLOv5 iki-akış altyapısı → CFT hattı yeniden kullanılır; ama tam eğitim gerekir | Kendi makalesi Tablo 7: KAIST/FLIR'de tek-modalite girdisiyle (FLIR RGB-only −2.4, T-only −0.9 mAP50). **M3FD, aynı 831 test**: VIS-only 48.6, IR-only 39.5 mAP50 [yang_2025_scarfdetr] Tablo 1 |
| **IRDFusion** [shen_2025_irdfusion] | Shen, Zhan vd.; arXiv 2509.09085 (v2), **venue BULUNAMADI** | github.com/61s61min/IRDFusion · **lisans yok** · `657b7d53` (2026-11-21, Baidu bağlantısı) · README: "kodun yalnız bir kısmı; tam kod kabulden sonra" | mmdet / Co-DETR (Co-DINO ViT, `codino_vit_twostream_640_*` config'leri); ikincil YOLOv5 sürümü | **Liang 8:2** (makale: "8:2, [41]'de sağlandığı gibi") → Co-DETR **90.8 / 65.4 / 61.9**; YOLOv5 89.8 / 65.8 / 60.5 (Tablo 3, 7) | **VAR ama kirli**: Drive klasörü `1qbRkwi48xyDfSd-rl5AA1fusx3u9SAwn` → `IRDFusion_M3FD.pth` (2025-01-01). 8:2 rastgele bölmede eğitilmiş → DAMSDet testiyle örtüşür | Co-DETR+IRDFusion **510.5M** param, 1213.5 GFLOPs, 3.1 FPS (3090); YOLOv5+IRDFusion 134.0M; M3FD 36 ep | **Yüksek**: kısmi kod, ViT-L Co-DETR (GTX 1650'de bellek yetmez — tahmin), mmdet özel iki-akış | **YOK** (yalnız tek-dal çıktıları, Tablo 6) |
| **WaveMamba** [zhu_2025_wavemamba] | Zhu, Dong vd.; ICCV 2025, s. 11219–11229 | **Resmî kod BULUNAMADI** (makalede kod bağlantısı yok; GitHub araması 0 sonuç) | (YOLOv8 tabanlı, makaleye göre) | **Liang 8:2** (3.360/840) → YOLOv8 **92.1 / 64.4**; R50 90.9/62.3; YOLOv5 91.5/63.8 | **YOK** | 250 ep, bs 16, 640, 1×A800; M3FD'de 69.1M param (iyileştirilmiş başlık) | **Yüksek / imkânsız** (kod yok) | **YOK** |
| **Fusion-Mamba** [dong_2025_fusionmamba] | Dong vd.; IEEE TMM 27:7392–7406, 2025 | github.com/EhanDong/Fusion-Mamba · **lisans yok** · `2735a278` (2025-10-21) · kod ağacı var (YOLOv5/CFT düzeni, `yolov5l-fusionmamba(-v8).yaml`), README hâlâ "kodu düzenliyoruz" diyor | YOLOv5 tarzı kod + `mamba_ssm` | **Liang 8:2** → YOLOv8 **88.0 / 61.9**; YOLOv5 85.0/57.5 (mAP50/mAP) | **YOK** (issue #3 ağırlık istiyor, yanıt yok; ağaçta .pt yok; M3FD yaml yok) | YOLOv8 sürümü **287.6M**, YOLOv5 244.6M param; 150 ep, bs 4, 1×A800, 78 ms/çift. Issue #4: tek GPU'da **>1 saat/epoch** (kullanıcı bildirimi) | **Yüksek**: `mamba_ssm` derlemesi (Windows'ta pratikte yok → Colab), lisanssız, eğitim 150 ep × >1 sa → bütçe dışı | **YOK** (yalnız nitel görseller) |

### 1.2 Ek adaylar (2025–2026, M3FD sonucu bildiren; en fazla 4)

| Aday | Künye / yıl / venue | Kod · lisans · commit | Çerçeve | M3FD (bölme → değer) | M3FD ağırlığı | Maliyet | Ent. | Dayanıklılık |
|---|---|---|---|---|---|---|---|---|
| **Scarf-DETR / Scarf-Align-DETR** [yang_2025_scarfdetr] | Yang, Xing, Zhang, Niu; arXiv 2511.06406 (2025-11-09). Admoab-DETR kaynakçası bunu "AIBSD Workshop @ AAAI (2026)" olarak verir — **birincil kaynaktan DOĞRULANAMADI** | github.com/YinghuiXing/Scarf-DETR · **lisans yok** · `71d4a6f1` (2026-01-23) | MMDetection 3.3.0 / mmcv 2.1.0 / mmengine 0.10.1; DETR tarzı, Swin-S (IN-1k) | **DAMSDet sahne 3.368/831** (makale açıkça Guo vd.'yi izler; repo `m3fd_random` adının DAMSDet bölmesi olduğunu belirtir). Tam modalite: Scarf-Align-DETR **70.5 / 44.0** (mAP50/mAP, Tablo 3) | **YOK** (README'de ağırlık yok; yalnız veri bağlantısı) | 12 ep, AdamW 1e-4, Swin-S; GPU/param **BULUNAMADI**. L4 süresi tahmini 2–4 L4-saat (tahmin; doğrulanmadı) | **Orta–yüksek**: mmdet 3.x, mutlak yollar elle değiştirilmeli; eğitim şart | **EVET — doğrudan konumuz**: eksik-modalite benchmark'ı (FLIR/M3FD/LLVIP), sözde modalite-dropout (%60). M3FD: VIS-only 77.5, IR-only 65.2 mAP50 (Tablo 1) |
| **Admoab-DETR** [li_2026_admoabdetr] | Li, Jia, Wen, Chen; arXiv 2611.34163 (v1 2026-11-25, v2 2026-11-30) | github.com/liwenchao0615/Admoab-DETR → **404 (yayımlanmamış)**; "kod yayımlanacak" | Belirtilmemiş (RT-DETR ailesi; DEIM/RT-DETR karşılaştırmalı) | **831 test** (train sayısı yazmıyor; CFT/DAMSDet değerleri DAMSDet Tablo 1 ile birebir → aynı bölme olduğu çıkarımı) → ViS+IR **79.92 AP50 / 55.65 mAP**; -X sürümü 85.20 / 59.64 (Tablo 1) | **YOK** | 19.75M param; bs 16, dropout p=0.6; epoch/GPU **BULUNAMADI** | **İmkânsız** (kod yok) | **EVET**: tek ağırlıkla IR-only/VIS-only/çift; M3FD VIS-only 76.21, IR-only 67.26 AP50 |
| **MS2Fusion** [shen_2025_ms2fusion] | Shen, Zhan, Dong, Zuo, Yang, Ling; Information Fusion 127:103895, 2025 | github.com/61s61min/MS2Fusion · **lisans yok** · `1c4225b8` (2026-06-03) · README: "ön kod; düzeltilmiş sürüm yayından sonra" | YOLOv5 ve Co-DETR sürümleri | **8:2** ("[46]'da sağlandığı gibi") → YOLOv5 **89.4 / 59.7**; Co-DETR **91.4 / 65.6** (README) | **VAR ama kirli**: Baidu (kod `qpwq`); 8:2 rastgele bölme | YOLOv5 sürümü 130.3M param (FLIR tablosu), RTX3090, bs 4; ana deney epoch'u **BULUNAMADI** | **Yüksek** (Baidu indirme, lisans yok, kirli ağırlık) | Kısmi: FLIR'de akış kopyalama (T+T) 82.1 vs 83.3 mAP50 (Tablo 14); M3FD'de **YOK** |
| **MDQF** [tian_2026_mdqf] | Tian, Zhou, Yang, Zhu, Zhong, He; arXiv 2601.08458 (2026-01-13) | **Kod BULUNAMADI** (makalede yok) | İki ayrı DINO dedektörü + sorgu füzyonu | **Rastgele 8:2, seed/liste yok** → **90.4 mAP50 / 55.9 mAP** | **YOK** | 96M param; 12+2 ep (M3FD); GPU yok | **İmkânsız** (kod yok) | **EVET**: bir modalitenin kontrastı sıfırlanınca M3FD 90.4 → 84.9 (RGB-only) / 83.4 (TIR-only); DINO-Box 88.4 → 87.4 / 84.3 (Tablo 4) |

### 1.3 Tabloya alınmayan ama elenen/kontrol edilenler (kısa)

| Aday | Neden elendi | Kaynak |
|---|---|---|
| YOLOv11-RGBT yayımlı M3FD ağırlıkları (ör. `M3FD-yolov8n-RGBT-midfusion-e300-16-.pt`, `M3FD-yolo11x-RGBT-midfusion-MCF-...`) | Bizim taban çatalımız (dış rakip değil); rastgele 3.360/840'ta eğitilmiş [wan_2025_yolov11rgbt] → test kirli | Drive klasörü `1fydztpWwRU0ITSSi1T9y652O4w8pQFFA` |
| DEYOLO (ICPR 2024) | 2024; M3FD ağırlığı Baidu (`3016`) ama 3:1:1 rastgele bölme [chen_2024_deyolo] → kirli; Ultralytics v8.1.0 çatalı (AGPL-3.0, son commit `5e9ec2a2` 2025-06-20) | github.com/chips96/DEYOLO |
| CoDAF [liu_2025_codaf] | "Sahneye göre 3.368/831" der, ama CFT'yi **89.8** bildirir (DAMSDet aynı sayılı bölmede 68.2) → aynı liste olmadığı açık; kod bağlantısı yok | arXiv 2506.16737 |
| WD-FQDet [yang_2026_wdfqdet] | 3.368/831 der, ama tablo değerleri (YOLOv5 60.2/36.1, TFDet 64.8) zxSplit'ten (EME/TFDet) kopya → bölme karışık; kod yok | arXiv 2605.13621 |
| E2E-MFD (NeurIPS 2024) | Repo (icey-zhang/E2E-MFD) yalnız DroneVehicle ağırlığı; M3FD ağırlığı/bölme listesi yok | github.com/icey-zhang/E2E-MFD |
| DPDETR (gjj45) | M3FD'de sonuç yok (DroneVehicle, KAIST) | arXiv 2408.06123 |

---

## 2. Aday bazında notlar

### 2.1 DAMSDet — önerilen tek hesaplamalı dış rakip
- **Neden:** (i) Bizim test kümemizle (DAMSDet `val.txt`, 831) **birebir aynı bölmede** eğitilmiş yayımlı ağırlık; (ii) temiz değeri (80.2) CFT'den (68.2) 12 puan yüksek → "güçlü/güncel füzyon dedektörü" rolünü CFT'den çok daha iyi doldurur; (iii) Apache-2.0 (AGPL yükümlülüğü yok); (iv) DETR ailesi → mimari çeşitlilik (CFT ve tabanımız YOLO ailesi).
- **Adillik/sızıntı notları (makalede yazılmalı):**
  1. Ağırlık DAMSDet train'inin tamamında (3.368) eğitildi → bizim 420 karelik val'i görmüştür → **val'de değerlendirme yapılmaz; yalnız K5 test, bir kez.**
  2. README eğitim komutu `--eval` ve değerlendirme `best_model` kullanır; EvalDataset = `m3fd_val_new.json` = **bizim test kümemiz**. Yani yayımlı checkpoint'in seçimi test üzerinde yapılmıştır → temiz test skoru **iyimser yanlı** (bizim modellerimiz val'e göre seçiliyor). Bu yan, DAMSDet lehinedir; dayanıklılık karşılaştırmasında sonucumuzu muhafazakâr yapar ("DAMSDet'e avantaj verdik, yine de kırılgan/değil").
  3. Eğitimde `Multi_RandomDistort` (prob 0.8) fotometrik artırma var; **modalite düşürme/rastgele silme yok** (reader yml). → Fotometrik bozulmada DAMSDet'in bir miktar "eğitimli" olduğu, kanal kararmasında olmadığı not edilmeli.
  4. Ön-işleme: 640×640, `keep_ratio: False`, normalizasyon yok (mean 0, std 1) → bozulmalar orijinal çözünürlükteki görüntü dosyalarına uygulanıp PNG (kayıpsız) yazılmalı; JPEG yazımı ek bozulma katar.
  5. Issue #13: kodun makaledeki ayrı VIS/IR deforme dikkat dallarından farklı olarak iki modaliteyi tek belleğe birleştirdiği iddiası (yanıtsız). Biz yayımlı kodu/ağırlığı olduğu gibi değerlendirdiğimiz için sorun değil; makalede "resmî kod ve ağırlık" diye atıflanmalı.
  6. Issue #7: kullanıcı yeniden eğitimde makale değerine ulaşamadığını bildiriyor (sayı yok) → **yeniden eğitim değil, yayımlı ağırlık** kullanılmalı.
- **Replikasyon kapısı (temiz test, K5):** `--lit 80.2 --tolerans 2.0 --kaynak "Guo vd. 2024 DAMSDet ECCV Tablo 1: M3FD mAP50=80.2; sahne bölmesi 3368/831; 640x640"`; mAP50:95 için `--lit 52.9 --tolerans 2.5`. Tolerans gerekçesi: CFT çıpasıyla aynı türetme (literatur-cipa §3); DAMSDet için seed std'si **BULUNAMADI**. Not: pycocotools ile PaddleDetection'ın COCO değerlendiricisi aynı kütüphaneyi kullandığından (PaddleDetection COCO metriği pycocotools'a dayanır — genel bilgi, bu repoda dosya düzeyinde doğrulanmadı) fark küçük beklenir.

### 2.2 CFT (mevcut) ile ilişki
CFT kalır (zayıf/eski temsilci, YOLOv5); DAMSDet güçlü/güncel temsilci olur. İkisi birlikte "rakip ailesi her iki uçta da kırılgan mı?" sorusunu kapsar. Aynı 831 testte her ikisinin eksik-modalite literatür değeri var (§3) → K5'teki kendi ölçümümüzün dış tutarlılık kontrolü.

### 2.3 Neden ICAFusion / Scarf-DETR ikinci hesaplamalı aday değil
- **ICAFusion:** M3FD ağırlığı yok → tam eğitim (~120M param, YOLOv5; tahmin 2–3 L4-saat, doğrulanmadı). Aynı bölmede temiz değeri CFT ile neredeyse aynı (67.8 vs 68.2) ve aynı YOLOv5 ailesi → yeni bilgi az. Eksik-modalite davranışı zaten literatürde (§3).
- **Scarf-DETR:** Konuya en yakın (modalite-eksik dayanıklı DETR, aynı bölme) — makalede **ilgili çalışma** olarak mutlaka atıflanmalı. Ama ağırlık yok, lisans yok, mmdet 3.x + mutlak yollar; 12 ep Swin-S eğitimi kalan ~8 L4-saatin (K5 dahil) büyük kısmını yiyebilir ve başarısızlık riski yüksek. Ayrıca kendi train'imizde (3.368−420) yeniden eğitmek gerekir ki val kullanılabilsin. **Yalnız bütçe artarsa.**

---

## 3. Aynı 831 test kümesinde eksik-modalite literatür değerleri (çapraz kontrol için)

Kaynak: [yang_2025_scarfdetr] Tablo 1 (mAP / mAP50 / mAP75); tam modalite değerleri Tablo 3 (CFT/ICAFusion/DAMSDet * = COCO ön-eğitimli, DAMSDet Tablo 1 ile aynı). Admoab-DETR Tablo 1 aynı sayıları tekrarlar (bağımsız değil, kopya zinciri).

| Yöntem | Tam (VIS+IR) mAP50 | VIS-only (IR yok) mAP50 | IR-only (RGB yok) mAP50 | Tutma VIS-only / IR-only (hesap) |
|---|---|---|---|---|
| CFT | 68.2 | 59.4 | 23.8 | %87 / %35 |
| ICAFusion | 67.8 | 48.6 | 39.5 | %72 / %58 |
| DAMSDet | 80.2 | 71.6 | 44.4 | %89 / %55 |
| Scarf-Align-DETR (dropout-eğitimli) | 70.5 | 77.5 | 65.2 | — (tek-modalite > tam; farklı ön-eğitim nedeniyle Tablo 1/3 doğrudan karşılaştırılamaz, yazarlar da belirtir) |

Ara oranlar (DAMSDet, mAP50): %30 VIS–%70 IR 53.8; %50–%50 57.4; %70 VIS–%30 IR 64.7.

**Uyarılar:**
- Eksik modalitenin temel modellere **nasıl verildiği (sıfır görüntü / siyah / ortalama) makalede yazmıyor — BULUNAMADI.** Biz kararmayı (ör. sıfır görüntü) açıkça tanımlayacağımız için sayılar birebir beklenmemeli; ancak büyüklük sırası tutarlı olmalı (RGB kaybı ≫ IR kaybı; DAMSDet IR-only ~44).
- Temel modellerin bu makalenin yazarlarınca mı eğitildiği yoksa resmî ağırlıkla mı çalıştırıldığı **BULUNAMADI.**
- K5 hipotez/tavan kuralına öneri: Bizim DAMSDet ölçümümüz (yayımlı ağırlık, RGB tam kararma) mAP50'si 44.4'ten ±10'dan fazla saparsa kararma tanımı ya da eşleme hatası denetlenmeli (eşik benim önerim; literatür std'si yok).
- Bu değerler deftere ancak `kaynak: literatur` etiketiyle girebilir.

---

## 4. K5 için DAMSDet uygulama planı ve maliyet

| Adım | Ayrıntı | Risk |
|---|---|---|
| Kurulum | PaddlePaddle-GPU 2.5 (README: CUDA 11.7, Py3.8) + repo içindeki `ppdet` (`pip install -e .` / `setup.py`). Yerel ortam: uv cpython-3.11 — Paddle 2.5'in 3.11 tekerleği olup olmadığı **doğrulanmadı**; gerekirse ayrı uv ortamı (Py3.8/3.10). | Orta: Windows + GTX 1650'de Paddle GPU tekerleği/CUDA sürüm uyumu doğrulanmadı → yedek: Colab (Linux) |
| Özel op | `ppdet/modeling/transformers/ext_op/ms_deformable_attn_op.cu` var. PaddleDetection'ın DETR ailesinde op derlenemezse saf Python deforme dikkat yoluna düşüldüğü bilinir — **bu kopyada dosya düzeyinde doğrulanmadı**. Saf yol yavaş ama doğru. | Orta |
| Veri | DAMSDet `val.txt` + `m3fd_val_new.json`; görüntüler `val_vis_img/`, `val_ir_img/` (PNG, yeniden adlandırılmış 00xxx.png). Her bozulma koşulu için ayrı klasör çifti üretilir (bizim bozulma kodu, aynı tohumlar). Issue #3: M3FD/VEDAI'de "libpng IDAT" hatası bildirilmiş (kapandı) → PNG'leri yeniden yazarken standart zlib ayarı. | Düşük |
| Çıkarım/skor | `tools/eval.py -c configs/damsdet/damsdet_r50vd_m3fd.yml -o weights=m3fd_best_model` (EvalDataset yolları koşul klasörüne yönlendirilerek) → `bbox.json` → **bizim pycocotools betiğimiz** aynı `m3fd_val_new.json`'a karşı (görüntü id eşlemesi DAMSDet json'undan). Skor eşiği: COCO değerlendirmesi için düşük eşik / tüm tespitler (PaddleDetection varsayılanı). | Düşük–orta (id eşlemesi) |
| Maliyet (tahmin, kaynak değil) | Makale: 0.117 s/kare (RTX3090, uçtan uca). 831 kare × K koşul. K=20 için ≈16.6k kare → L4'te ~0.5–1 saat (≈0.5–1 L4-saat); GTX 1650'de (FP32, 4 GB) muhtemelen 2–4× yavaş → ~2–4 saat yerel, GPU bütçesi sıfır. **Öneri: yerel GTX 1650 önce 50 karelik duman testi; Paddle kurulamazsa Colab L4 (≤1 L4-saat).** | — |

**Temiz test sanity:** yayımlı ağırlık + bizim pycocotools → mAP50 ∈ [78.2, 82.2] beklenir (§2.1 kapısı). Dışarıda kalırsa önce görüntü id/sınıf sırası eşlemesi (DAMSDet `label_list.txt` sırası ↔ bizim sınıf sırası) denetlenir.

---

## 5. Riskler (özet)

1. **Seçim yanlılığı:** DAMSDet checkpoint'i test kümesine göre seçilmiş (§2.1-2) → temiz DAMSDet skoru şişik olabilir; makalede açıkça yazılmalı, dayanıklılık metrikleri (rPC, tutma oranı) temize oranlı verildiği için yan kısmen nötrlenir.
2. **Kurulum riski:** PaddlePaddle Windows/GTX 1650 uyumu doğrulanmadı; yedek Colab.
3. **Hakem itirazı "neden DAMSDet'i yeniden eğitmediniz?":** Yanıt: resmî ağırlık en güçlü/sadık temsil; issue #7 yeniden eğitimin makale değerine ulaşmadığını bildiriyor; bizim val'imizi görmüş olması nedeniyle yalnız testte kullanıldı.
4. **Rakip "bozulma-eğitimli" değil:** DAMSDet ve CFT modalite-dropout'suz → "adil olmayan karşılaştırma" itirazı. Yanıt: soru zaten "yayımlanmış hâliyle kullanılan güçlü füzyon dedektörü kırılgan mı?"; dropout-eğitimli tabanımız iç kontrol olarak var; Scarf-DETR/Admoab-DETR ilgili çalışmada tartışılır (dropout-eğitimli DETR'lerin eksik modalitede tuttuğu literatür değerleriyle).
5. **Yenilik riski (güncelleme):** Scarf-DETR (2025-11) ve Admoab-DETR (2026-11) aynı M3FD 831 testinde **eksik-modalite dayanıklılığını** doğrudan hedefliyor → literatur-cipa §7'deki "boşluk" ifadesi daraltılmalı: eksik modalite (tam düşürme / karışık oran) artık M3FD sahne bölmesinde çalışılmış. Bizim kalan farkımız: paket kaybı (kısmi/blok kayıp), fotometrik bozulma, güvenilirlik-kapılı + onarım, çok seed, OOD sıfır-atış, YOLOv8n ölçeğinde gecikme.

---

## 6. Kaynak listesi (URL — erişim 2026-12-07)

- DAMSDet: README https://raw.githubusercontent.com/gjj45/DAMSDet/master/README.md ; repo API https://api.github.com/repos/gjj45/DAMSDet ; commitler https://api.github.com/repos/gjj45/DAMSDet/commits?per_page=3 ; issue'lar https://api.github.com/repos/gjj45/DAMSDet/issues?state=all&per_page=30 ; ağaç https://api.github.com/repos/gjj45/DAMSDet/git/trees/HEAD?recursive=1 ; config https://raw.githubusercontent.com/gjj45/DAMSDet/master/configs/datasets/coco_detection_m3fd.yml , https://raw.githubusercontent.com/gjj45/DAMSDet/master/configs/damsdet/_base_/optimizer.yml , https://raw.githubusercontent.com/gjj45/DAMSDet/master/configs/damsdet/_base_/damsdet_reader.yml , https://raw.githubusercontent.com/gjj45/DAMSDet/master/configs/runtime_m3fd.yml ; M3FD ağırlığı https://drive.google.com/file/d/1V1ohLT2YeUyX_AcMogO8tnWFiHqMgLvH/view ; makale https://arxiv.org/html/2403.00326v3
- C2Former: https://github.com/yuanmaoxun/C2Former ; https://api.github.com/repos/yuanmaoxun/C2Former ; https://api.github.com/repos/yuanmaoxun/C2Former/commits?per_page=2 ; https://arxiv.org/abs/2306.16175v2 ; https://api.openalex.org/works/doi:10.1109%2FTGRS.2024.3376819 ; https://ieeexplore.ieee.org/abstract/document/10472947
- DLRMamba (C2Former M3FD değeri): https://arxiv.org/abs/2603.06920 ; https://arxiv.org/html/2603.06920
- ICAFusion: https://github.com/chanchanchan97/ICAFusion ; https://raw.githubusercontent.com/chanchanchan97/ICAFusion/main/README.md ; https://api.github.com/repos/chanchanchan97/ICAFusion ; https://api.github.com/repos/chanchanchan97/ICAFusion/commits?per_page=2 ; https://arxiv.org/html/2308.07504
- IRDFusion: https://github.com/61s61min/IRDFusion ; https://api.github.com/repos/61s61min/IRDFusion/commits?per_page=3 ; https://api.github.com/repos/61s61min/IRDFusion/git/trees/HEAD?recursive=1 ; ağırlık klasörü https://drive.google.com/embeddedfolderview?id=1qbRkwi48xyDfSd-rl5AA1fusx3u9SAwn ; https://arxiv.org/html/2509.09085
- WaveMamba: https://arxiv.org/html/2507.18173 ; https://openaccess.thecvf.com/content/ICCV2025/html/Zhu_WaveMamba_Wavelet-Driven_Mamba_Fusion_for_RGB-Infrared_Object_Detection_ICCV_2025_paper.html ; GitHub araması https://api.github.com/search/repositories?q=WaveMamba+RGB+infrared (0 sonuç)
- Fusion-Mamba: https://raw.githubusercontent.com/EhanDong/Fusion-Mamba/main/README.md ; https://api.github.com/repos/EhanDong/Fusion-Mamba/commits?per_page=3 ; https://api.github.com/repos/EhanDong/Fusion-Mamba/issues?state=all&per_page=40 ; https://api.github.com/repos/EhanDong/Fusion-Mamba/git/trees/HEAD?recursive=1 ; https://api.github.com/search/repositories?q=Fusion-Mamba+cross-modality+object+detection ; https://arxiv.org/html/2404.09146v1
- Scarf-DETR: https://arxiv.org/abs/2511.06406 ; https://arxiv.org/html/2511.06406v1 ; https://raw.githubusercontent.com/YinghuiXing/Scarf-DETR/main/README.md ; https://api.github.com/repos/YinghuiXing/Scarf-DETR ; https://api.github.com/repos/YinghuiXing/Scarf-DETR/commits?per_page=3
- Admoab-DETR: https://arxiv.org/abs/2611.34163 ; https://arxiv.org/html/2611.34163v2 ; https://api.github.com/repos/liwenchao0615/Admoab-DETR (404)
- MS2Fusion: https://github.com/61s61min/MS2Fusion ; https://api.github.com/repos/61s61min/MS2Fusion ; https://api.github.com/repos/61s61min/MS2Fusion/commits?per_page=1 ; https://arxiv.org/abs/2507.14643 ; https://arxiv.org/html/2507.14643v2 ; OpenAlex https://api.openalex.org/works?search=Multispectral%20State-Space%20Feature%20Fusion%20Bridging%20Shared%20and%20Cross-Parametric
- MDQF: https://arxiv.org/html/2601.08458v1
- YOLOv11-RGBT ağırlıkları: https://api.github.com/repos/wandahangFY/YOLOv11-RGBT/readme ; https://drive.google.com/embeddedfolderview?id=14T2OaLAiMxlx8WJVyJ2x5DLI8RNI0R8m ; https://drive.google.com/embeddedfolderview?id=1gmGp9k6SKFSDMEIfpBBIbOoXgCvcSpco ; https://drive.google.com/embeddedfolderview?id=1fydztpWwRU0ITSSi1T9y652O4w8pQFFA
- DEYOLO: https://github.com/chips96/DEYOLO ; https://raw.githubusercontent.com/chips96/DEYOLO/main/README.md ; https://api.github.com/repos/chips96/DEYOLO/commits?per_page=1
- CoDAF: https://arxiv.org/html/2506.16737v1
- WD-FQDet: https://arxiv.org/html/2605.13621
- E2E-MFD: https://github.com/icey-zhang/E2E-MFD ; https://proceedings.neurips.cc/paper_files/paper/2024/hash/5ddfb189c022a317ff1c72e6639079de-Abstract.html
- DPDETR: https://arxiv.org/html/2408.06123v1 ; https://api.github.com/repos/gjj45/DPDETR
- Doğrulanamayan: WACV 2025 Jang vd. (M3FD 3.368/831 kullandığı arama özetinde görülüyor) https://openaccess.thecvf.com/content/WACV2025/papers/Jang_Multispectral_Object_Detection_Enhanced_by_Cross-Modal_Information_Complementary_and_Cosine_WACV_2025_paper.pdf (403); GM-DETR M3FD sonucu (yalnız Admoab-DETR tablosunda 71.25 AP50; birincil kaynakta M3FD **BULUNAMADI**)

---

## 7. BibTeX (yeni/güncellenen; mevcut anahtarlar `references-cekirdek.bib`'de: guo_2024_damsdet, guo_2024_damsdetrepo, shen_2024_icafusion, dong_2025_fusionmamba, zhu_2025_wavemamba, shen_2025_irdfusion, chen_2024_deyolo, wan_2025_yolov11rgbt, yang_2026_wdfqdet, fang_2021_cft)

```bibtex
@article{yuan_2024_c2former,
  author  = {Yuan, Maoxun and Wei, Xingxing},
  title   = {{C$^2$Former}: Calibrated and Complementary Transformer for {RGB}-Infrared Object Detection},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  volume  = {62},
  pages   = {1--12},
  year    = {2024},
  doi     = {10.1109/TGRS.2024.3376819},
  eprint        = {2306.16175},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
% Sayfa 1--12 OpenAlex biblio'dan; IEEE makale numarası doğrulanmadı.

@misc{yang_2025_scarfdetr,
  author        = {Yang, Shuo and Xing, Yinghui and Zhang, Shizhou and Niu, Zhilong},
  title         = {On Modality Incomplete Infrared-Visible Object Detection: An Architecture Compatibility Perspective},
  year          = {2025},
  eprint        = {2511.06406},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2511.06406}
}
% DOĞRULANAMADI: AAAI AIBSD Workshop yayını yalnız Admoab-DETR kaynakçasında geçiyor; birincil kaynak yok -> arXiv olarak atıflanır.

@misc{yang_2026_scarfdetrrepo,
  author       = {{YinghuiXing}},
  title        = {{Scarf-DETR} official code},
  howpublished = {\url{https://github.com/YinghuiXing/Scarf-DETR}},
  note         = {Lisans beyanı yok; commit 71d4a6f1a59e47c6774027a813f628b63e189cc2 (2026-01-23)},
  year         = {2026},
  urldate      = {2026-12-07}
}

@misc{li_2026_admoabdetr,
  author        = {Li, Wenchao and Jia, Haoran and Wen, Shuyuan and Chen, Keyan},
  title         = {{Admoab-DETR}: Resolution-Tiered Fusion for Infrared-Visible Object Detection with Missing Modalities},
  year          = {2026},
  eprint        = {2611.34163},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}

@article{shen_2025_ms2fusion,
  author        = {Shen, Jifeng and Zhan, Haibo and Dong, Shaohua and Zuo, Xin and Yang, Wankou and Ling, Haibin},
  title         = {Multispectral State-Space Feature Fusion: Bridging Shared and Cross-Parametric Interactions for Object Detection},
  journal       = {Information Fusion},
  volume        = {127},
  pages         = {103895},
  year          = {2025},
  doi           = {10.1016/j.inffus.2025.103895},
  eprint        = {2507.14643},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}

@misc{tian_2026_mdqf,
  author        = {Tian, Chao and Zhou, Zikun and Yang, Chao and Zhu, Guoqing and Zhong, Fu'an and He, Zhenyu},
  title         = {Modality-Decoupled {RGB}-Thermal Object Detector via Query Fusion},
  year          = {2026},
  eprint        = {2601.08458},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}

@misc{zhang_2026_dlrmamba,
  author        = {Zhang, Qianqian and Tabaro, Leon and Abdelmoniem, Ahmed M. and An, Junshe},
  title         = {{DLRMamba}: Distilling Low-Rank {Mamba} for Edge Multispectral Fusion Object Detection},
  year          = {2026},
  eprint        = {2603.06920},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2603.06920}
}

@misc{liu_2025_codaf,
  author        = {Liu, Zongzhen and Luo, Hui and Wang, Zhixing and Wei, Yuxing and Zuo, Haorui and Zhang, Jianlin},
  title         = {Cross-modal Offset-guided Dynamic Alignment and Fusion for Weakly Aligned {UAV} Object Detection},
  year          = {2025},
  eprint        = {2506.16737},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}

@misc{shen_2024_icafusionrepo,
  author       = {{chanchanchan97}},
  title        = {{ICAFusion} official code},
  howpublished = {\url{https://github.com/chanchanchan97/ICAFusion}},
  note         = {AGPL-3.0; commit 6c06b831c70f484b7a434d51cd71e2a2586d1998 (2026-06-03)},
  year         = {2026},
  urldate      = {2026-12-07}
}

@misc{dong_2025_fusionmambarepo,
  author       = {{EhanDong}},
  title        = {{Fusion-Mamba} official code},
  howpublished = {\url{https://github.com/EhanDong/Fusion-Mamba}},
  note         = {Lisans beyanı yok; commit 2735a278fdc1bf79d7ff6d3f81481221ed3ffc1c (2025-10-21)},
  year         = {2025},
  urldate      = {2026-12-07}
}

@misc{shen_2025_irdfusionrepo,
  author       = {{61s61min}},
  title        = {{IRDFusion} code (partial release) and {M3FD} weights},
  howpublished = {\url{https://github.com/61s61min/IRDFusion}},
  note         = {Lisans beyanı yok; commit 657b7d5317f25d06542a5d84b0f04ffbf5970c89 (2026-11-21)},
  year         = {2026},
  urldate      = {2026-12-07}
}
% Repo kayıtlarında yazar alanı GitHub kullanıcı adıdır (gerçek kişi adı repo sayfasından doğrulanmadı; uydurma ad yazılmadı).
```
