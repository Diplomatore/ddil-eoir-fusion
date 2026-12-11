# Literatür Çıpası — DDIL · EO/IR güvenilirlik kapılı füzyon (K1.5, çıpa modu)

*Hazırlayan: literatur-arastirmacisi (çıpa modu) · Tarih: 2026-11-23 · Tüm URL'lere erişim: 2026-11-23*
*Künyeler: `notes/references-cekirdek.bib` (anahtarlar köşeli parantezde). Sayıların hepsi kaynaktaki tablo numarasıyla verilmiştir; kaynağı olmayan sayı yoktur. "BULUNAMADI" = taramada birincil kaynak bulunamadı; "DOĞRULANAMADI" = kaynak var ama birincil sayfaya erişilemedi (403 vb.).*

---

## 0. Karar kutusu (orkestratöre)

| Konu | Öneri | Dayanak |
|---|---|---|
| M3FD indirme | Google Drive klasörü `1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6`; tespit arşivi `M3FD_Detection.zip` dosya id `1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI` (gdown ile programatik). Ayna: Baidu (şifre `M3FD`). | TarDAL README + Drive klasör listesi |
| Lisans | Veri seti için **açık lisans beyanı YOK** (README yalnız atıf ister); kod deposu GPL-3.0. → Yalnız akademik kullanım, veri yeniden dağıtılmaz, atıf [liu_2022_tardal]. **Kritik karar (lisans) → kullanıcıya bildir.** | TarDAL README |
| Ana bölme | **DAMSDet sahne-bölmesi** (3.368 train / 831 val-test; liste + COCO json yayımlı, Apache-2.0). Model seçimi için val, train içinden sahne-bilinçli ayrılır; DAMSDet "val" kümesi kilitli test olur. | [guo_2024_damsdet] Tablo 1 + repo `dataset/coco_m3fd/` |
| CFT çıpası | mAP50 **68.2** (mAP75 44.6, mAP 42.5), aynı bölmede; tolerans ±2.0 (mAP50), ±2.5 (mAP50:95) | [guo_2024_damsdet] Tablo 1 |
| Dual-stream YOLOv8 çıpası | Sahne-bölmesinde **BULUNAMADI**. Rastgele 8:2 (3.360/840) protokolünde YOLOv8n orta-füzyon 81.16/55.32 [wan_2025_yolov11rgbt] Tablo 11; çift-omurga YOLOv8n 79.7/52.7 [ning_2025_cgf] Tablo 3/6 → isteğe bağlı kalibrasyon koşumu (bkz. §4.4) | — |
| Rastgele 8:2 bölme | **Ana protokol olarak önerilmez** (sızıntı: aynı detektörde +21.7 mAP50 şişme, [zhang_2025_eme] Tablo III) | §2, §8 |

> **Kritik (kullanıcıya sorulacak; protokol kararı):** Sahne-bölmesi seçilirse literatürdeki "yüksek" M3FD sayılarıyla (85–92 mAP50) doğrudan kıyas yapılamaz; makalede bunun gerekçesi (sızıntısız protokol) açıkça yazılmalıdır. Rastgele 8:2 seçilirse sayılar literatürle kıyaslanabilir olur ama sızıntı hakem itirazına açıktır ve 8:2 listesinin kendisi yayımlanmamıştır (BULUNAMADI).

---

## 1. M3FD veri seti

**Orijinal makale:** Liu, Fan, Huang, Wu, Liu, Zhong, Luo, "Target-aware Dual Adversarial Learning and a Multi-scenario Multi-Modality Benchmark to Fuse Infrared and Visible for Object Detection", CVPR 2022, DOI 10.1109/CVPR52688.2022.00571 [liu_2022_tardal]. (Sayfa: IEEE/OpenAlex 5792–5801; README'deki CVF BibTeX 5802–5811 — iki numaralandırma farklı; bib'de IEEE sayfası + DOI kullanıldı.)

| Özellik | Değer | Kaynak |
|---|---|---|
| Çift sayısı | 4.200 hizalı IR–görünür çift (8.400 görüntü) — füzyon+tespit; ayrıca yalnız füzyon için 300 çiftlik bağımsız sahne | TarDAL README |
| Sınıflar (6) | People, Car, Bus, Motorcycle, Lamp, Truck (loader sırası: `['People','Car','Bus','Lamp','Motorcycle','Truck']`) | README; `loader/m3fd.py` |
| Etiket sayısı | 34.407 (README) — EAEF makalesi 33.603 der [liang_2023_eaef] → **tutarsız**, K2 sayımla doğrulamalı | README; [liang_2023_eaef] |
| Çözünürlük | Çoğunlukla 1024×768 | README |
| Görüntü biçimi | IR: 24-bit gri bmp; görünür: 24-bit renkli bmp | README |
| Anotasyon | README: "txt (YOLO biçimi)"; ancak EME bölme betiği (`splitM3FD_zxSceneSplit.py`) **XML (VOC)** okuyup YOLO'ya çeviriyor → arşivde XML de olabilir; K2 arşiv içeriğini doğrulamalı | README; XueZ-phd repo |
| Resmî tespit bölmesi | **Yayımlı resmî liste yok** (birçok makale: "no official split" — [guo_2024_damsdet], [zhang_2025_tfdet], [dong_2025_fusionmamba], [wu_2026_dsaformer]). TarDAL kodu bölmeyi `meta/scenario.json`'daki sahne `mode` alanından deterministik üretir (`tools/scenario_reader.py`; rastgelelik/seed yok); `meta/` repo'da yok → **zip içinde `meta/scenario.json` / `train.txt` / `val.txt` olup olmadığı K2'de kontrol edilmeli (BULUNAMADI)**. Varsa bu "yazarların bölmesi" olarak en güçlü seçenektir. | TarDAL repo (commit `6a9edd744b44fc03344fe8fb0fd930f5df47b00b`, 2023-10-16) |
| Lisans | Veri için beyan YOK; repo GPL-3.0 | README / GitHub |
| Programatik indirme | `gdown 1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI` (M3FD_Detection.zip, 2022-03-27); `M3FD_Fusion.zip` id `1pjdhjVTpOsj2qMBVIRpLOLA7UWIuHt0P`. HF aynası **BULUNAMADI**. YOLOv11-RGBT README dönüştürülmüş M3FD için Baidu bağlantısı verir (resmî değil). | Drive embedded klasör görünümü |

---

## 2. M3FD bölmeleri (literatürde kullanılanlar)

| Ad | Train / Test(val) | Yöntem | Liste yayımlı mı | Kullananlar |
|---|---|---|---|---|
| **DAMSDet sahne-bölmesi** | 3.368 / 831 (toplam 4.199 — 1 çift eksik, K2 kontrol) | Sahneye göre (train/val sahneleri farklı) | **Evet**: `gjj45/DAMSDet` → `dataset/coco_m3fd/train.txt`, `val.txt`, `annotations/m3fd_train_new.json`, `m3fd_val_new.json` (Apache-2.0; commit `faeed361a0ff668550339fcf48a3b4eeeb128eb8`) | [guo_2024_damsdet]; WD-FQDet aynı sayıyı "TFDet'i izleyerek" verir [yang_2026_wdfqdet] (TFDet ise 2.905/1.295 kullanır → atıf karışıklığı) |
| **zxSplit (EME)** | 2.905 / 1.295 | 73 video segmenti, her segmentin ilk %70'i train; seed yok (deterministik) | **Evet**: `XueZ-phd/Efficient-RGB-T-Early-Fusion-Detection` → `dataset/m3fd-zxSplit/train.txt`, `test.txt` (test 1.295 satır doğrulandı; lisans beyanı yok; commit `603fb7ee5b395dc95955f8888f99cf9f3d9442de`) | [zhang_2025_eme], [zhang_2025_tfdet] |
| **Liang 8:2 (rastgele)** | 3.360 / 840 | Rastgele %80/%20 | **Hayır** (EAEFNet reposunda liste görülmedi; BULUNAMADI) | [liang_2023_eaef] kaynaklı; [dong_2025_fusionmamba], [wu_2025_fredft], [wu_2026_dsaformer], [zhu_2025_wavemamba], [shen_2025_irdfusion], [hatami_2026_cfgpnet], [wan_2025_yolov11rgbt] |
| 3:1:1 rastgele | ~2.520/840/840 (oran) | Rastgele | Hayır | [chen_2024_deyolo] |
| 70/15/15 rastgele seed 42 | 2.940/630/630 | Rastgele, çift düzeyinde | Hayır | [khatib_2026_trinetra] (yazarlar komşu karelerin aynı sahneden olduğunu not eder) |

**Sızıntı kanıtı (sayısal):** Aynı YOLOv5 dedektöründe rastgele 8:2 vs zxSplit: RGB 81.9 vs 60.2 mAP50, IR 77.3 vs 57.2 — **~+20 mAP50 şişme** [zhang_2025_eme] Tablo III. Yazarlar rastgele bölmenin "bilgi sızıntısına yol açtığını" açıkça belirtir.

**Öneri:** Ana protokol = DAMSDet sahne-bölmesi (CFT'nin bağımsız değeri bu bölmede var). Val: DAMSDet train listesinden sahne/segment bloğu olarak ~%10 ayrılır (ardışık kare bloğu halinde; rastgele kare değil) — sabit dosya olarak `data/` altında saklanır. Duyarlılık analizi (isteğe bağlı) zxSplit üzerinde.

---

## 3. Rakip 1 — CFT (Cross-Modality Fusion Transformer)

**Künye:** Fang Qingyun, Han Dapeng, Wang Zhaokui, "Cross-Modality Fusion Transformer for Multispectral Object Detection", arXiv:2111.00273 (v4, 2022-10-04; yorum: "submitted to Image and Vision Computing"; dergi künyesi **BULUNAMADI** — arXiv olarak atıflanır) [fang_2021_cft].

**Resmî kod:** https://github.com/DocF/multispectral-object-detection — AGPL-3.0, 483★, son commit `fb591c9b163177c0e950db08e213e24ddc912d41` (2024-05-19, "Update README.md"; kod değişikliği değil). Sabitleme için bu SHA kullanılır.

**Çerçeve:** YOLOv5 çatalı; sürüm README'de yazmıyor. Kod düzeni (`test.py`, `utils/google_utils.py`, `utils/datasets.py`, `hyp.scratch.yaml`) YOLOv5 ≤ v5.0 dönemine işaret eder (çıkarım; v6.0'da `val.py`/`downloads.py`'ye geçildi). Gereksinim: torch ≥ 1.7, pycocotools ≥ 2.0.
**Varsayılan protokol (train.py argparse):** `--weights yolov5l.pt`, `--hyp data/hyp.scratch.yaml`, `--epochs 100`, `--batch-size 16`, `--img-size 640 640`. CFT yapılandırmaları: `models/transformer/yolov5l_fusion_transformerx3_{FLIR_aligned,llvip}.yaml`; iki-akış toplama tabanı: `yolov5l_fusion_add_*.yaml`. **M3FD için yapılandırma yok** → nc=6 ile yeni yaml/data yaml baselines/ dışında yazılmalı (R2).

**CFT'nin kendi sonuçları (README tablosu, M3FD YOK):**

| Veri | Taban (iki-akış, add) mAP50/mAP75/mAP | CFT mAP50/mAP75/mAP |
|---|---|---|
| FLIR-aligned | 73.0 / 32.0 / 37.4 | 78.7 / 35.5 / 40.2 |
| LLVIP | 95.8 / 71.4 / 62.3 | 97.5 / 72.9 / 63.6 |
| VEDAI | 79.7 / 47.7 / 46.8 | 85.3 / 65.9 / 56.0 |

**CFT'nin M3FD değerleri (bağımsız makaleler):**

| Kaynak | Bölme | Giriş / epoch | CFT mAP50 | CFT mAP50:95 | Not |
|---|---|---|---|---|---|
| [guo_2024_damsdet] Tablo 1 (ECCV 2024) | Sahne 3.368/831 | 640×640 / 50 ep (DAMSDet'in kendi ayarı; CFT'ninki yazılmamış) | **68.2** (mAP75 44.6) | **42.5** | Aynı tabloda ICAFusion 67.8/41.9; YOLOv7-RGB 69.0/42.7, YOLOv7-IR 60.5/34.8; DINO-RGB 73.3/46.3, DINO-IR 58.8/35.0; DAMSDet 80.2/52.9 |
| [wu_2025_fredft] Tablo III | Liang 8:2 (3.360/840) | eğitim 200 ep; giriş boyutu açık değil | 88.2 | 59.0 | Yeniden eğitim mi kopya mı belirtilmemiş |
| [wu_2026_dsaformer] Tablo III | Liang 8:2 | train 640, test yeniden boyutlanmaz / 200 ep | 88.2 | 59.0 | FreDFT ile **aynı grup** → bağımsız değil |
| [hatami_2026_cfgpnet] Tablo 5 | 8:2 (3.360/840) | 640 / 600 ep (kendi modeli) | 85.0 | 54.5 | "Sonuçlar ilgili yayınlardan alınmıştır" der; ama CFT'nin kendi makalesinde M3FD yok → köken belirsiz |
| MDPI Sensors 26(20):6490 (FGCFF-Net) | ? | ? | 84.7 | 50.8 | **DOĞRULANAMADI** (403; yalnız arama özeti) |

**Replikasyon kapısı (önerilen; DAMSDet sahne-bölmesi, pycocotools COCO değerlendirmesi):**
```
python SK/replikasyon_kapisi.py --kok WS --metrik mAP50 --yon max \
  --lit 68.2 --tolerans 2.0 \
  --kaynak "Guo vd. 2024, DAMSDet (ECCV 2024) Tablo 1: CFT M3FD mAP50=68.2; sahne-bölmesi 3368/831, 640x640"
python SK/replikasyon_kapisi.py --kok WS --metrik mAP50_95 --yon max \
  --lit 42.5 --tolerans 2.5 \
  --kaynak "Guo vd. 2024, DAMSDet (ECCV 2024) Tablo 1: CFT M3FD mAP=42.5; sahne-bölmesi 3368/831, 640x640"
```
(metrics.json 0–1 ölçeğindeyse: `--lit 0.682 --tolerans 0.020` ve `--lit 0.425 --tolerans 0.025`.) Kabul: mAP50 [66.2, 70.2], SARI bandı [64.2, 72.2].

**Tolerans gerekçesi:** CFT için M3FD'de seed std'si bildiren kaynak **BULUNAMADI**. Bu nedenle tolerans, aynı nominal protokolde (8:2) iki farklı grubun bildirdiği CFT değerleri arasındaki yayılımdan türetildi: mAP50 88.2 [wu_2025_fredft] − 85.0 [hatami_2026_cfgpnet] = 3.2 → yarı-aralık 1.6 → **±2.0**'ye yuvarlandı. mAP50:95: 59.0 − 54.5 = 4.5 → yarı-aralık 2.25 → **±2.5**. Ek tutarlılık: aynı yeniden-üreticide (DAMSDet) CFT ile ICAFusion farkı 0.4 mAP50. DAMSDet'in CFT eğitim epoch'u/ön-eğitimi yazılı değil → R3 sapması olarak `SETUP.md`'ye CFT repo varsayılanı (100 ep, yolov5l.pt, 640) yazılmalı.

**Alternatif (yalnız 8:2 rastgele bölme seçilirse):** `--lit 85.0 --lit-ust 88.2 --tolerans 1.6 --kaynak "Hatami vd. 2026 Tablo 5; Wu vd. 2025 (FreDFT) Tablo III"` — zayıf çıpa: liste yayımlı değil, değerlerin kökeni (yeniden eğitim/kopya) belirsiz.

---

## 4. Rakip 2 — Dual-Stream YOLOv8 orta-füzyon

### 4.1 Uygulama seçenekleri (Ultralytics resmî RGB-T desteği yok)

| Repo | ★ | Lisans | Commit (sabitleme) | Not |
|---|---|---|---|---|
| **wandahangFY/YOLOv11-RGBT** (önerilen) | 742 | AGPL-3.0 | `9cc2e208a3d3e8452e15b5ef47e1c536766aa1f7` (2025-12-15) | YOLOv3–v13 + RT-DETR için RGBT; erken/orta/geç/skor füzyonu, ağırlık paylaşımı; M3FD sonuçları makalede [wan_2025_yolov11rgbt]. Ağırlıklar OneDrive/GDrive/Baidu. **Orta-füzyon YAML'ında operatörün concat mı add mı olduğu BULUNAMADI → K3'te YAML'dan doğrulanmalı** (öneri "kanal birleştirme" diyor). M3FD dataset YAML'ı yok. |
| chips96/DEYOLO | 186 | AGPL-3.0 | (alınmadı) | YOLOv8 çift-akış + DECA/DEPA modülleri → saf concat tabanı değil [chen_2024_deyolo] |
| DocF CFT repo `*_fusion_add_*.yaml` | — | AGPL-3.0 | yukarıda | YOLOv5l iki-akış **toplama** tabanı (YOLOv8 değil); CFT'ye "modül dışı her şey eşit" kontrolü olarak değerli |
| QQ767172261/* (çeşitli YOLOv8 RGBIR) | 0–4 | lisans yok | — | Önerilmez (lisans yok, belgesiz) |

### 4.2 M3FD'de iki-akış / tek-modalite YOLOv8 değerleri

| Kaynak | Bölme | Ayar | RGB-only | IR-only | İki-akış (RGB+IR) |
|---|---|---|---|---|---|
| [wan_2025_yolov11rgbt] Tablo 11 (ön-eğitimsiz) | 3.360/840 | 640, 300 ep, batch 16 | YOLOv8n 77.36/50.88; s 82.02/54.94; m 84.78/57.76; l 85.67/59.33; x 85.20/59.68 | n 73.23/48.26; s 79.99/53.73; m 81.64/55.98; l 83.50/57.10; x 83.68/57.98 | Orta-füzyon: n **81.16/55.32**; s **85.48/59.26**; x **88.23/62.99**; P3-orta: n 81.80/55.38, s 85.81/59.22, m 86.82/61.15, l 86.56/61.67, x 88.53/63.30. (Uyarı: tabloda m/l orta-füzyon satırları n/s ile birebir aynı → olası kopyalama hatası; m/l kullanılmamalı) |
| [ning_2025_cgf] Tablo 3 ve 6 | belirtilmemiş | 640, 200 ep, RTX A6000 | YOLOv8 80.5/52.4 | YOLOv8 77.4/50.8 | Çift-omurga YOLOv8n tabanı **79.7/52.7**; "Baseline_Big" 80.6/53.4 |
| [dong_2025_fusionmamba] Tablo 2 (ve [wu_2025_fredft] Tablo III'te aynen) | Liang 8:2 | 640, 150 ep | YOLOv8l 80.9/52.5 | YOLOv8l 79.5/53.1 | — (Fusion-Mamba-YOLOv8: 88.0/61.9) |
| [chen_2024_deyolo] Tablo 4 | 3:1:1 rastgele | 800 ep | YOLOv8n 80.8/54.3; YOLOv8l 88.3/61.8 | YOLOv8n 78.3/52.3; YOLOv8l 86.5/59.6 | "Cross-modality" YOLOv8n 79.2/52.8 |
| [khatib_2026_trinetra] Tablo IX | 70/15/15 seed 42 | YOLOv8m çift-dal, RGB dalı donuk COCO | — | — | Sabit kapı 69.8/47.8; tam termal 66.7/44.7 (eğitim düzensizlikleri yazarlarca belirtilmiş) |
| DAMSDet sahne-bölmesi | 3.368/831 | — | **BULUNAMADI** (yalnız YOLOv7: 69.0/42.7) | **BULUNAMADI** (YOLOv7: 60.5/34.8) | **BULUNAMADI** |
| zxSplit | 2.905/1.295 | — | YOLOv5 60.2/36.1 | YOLOv5 57.2/34.9 | RetinaNet orta (iki-dal) 53.70/33.50; GFL orta 55.30/34.60 ([zhang_2025_eme] Tablo I) |

**Önemli gözlem (alt sınır):** M3FD'de füzyon kazancı küçüktür ve bazen negatiftir: sahne-bölmesinde CFT (68.2) < YOLOv7-RGB (69.0) [guo_2024_damsdet]; [ning_2025_cgf]'de çift-omurga (79.7) < YOLOv8-RGB (80.5). Rastgele bölmede orta-füzyon kazancı RGB-only'ye göre +3.0 ile +3.8 mAP50 [wan_2025_yolov11rgbt] Tablo 11. → **RGB-only ve IR-only YOLOv8 tabanları her koşumda raporlanmalı**; IR kararması senaryosunun doğal "tavanı" RGB-only'dir.

### 4.3 Replikasyon kapısı (dual-stream YOLOv8)
Sahne-bölmesinde literatür değeri **BULUNAMADI** → literatür kapısı doğrudan kurulamaz. İki seçenek (kritik protokol kararı, kullanıcıya):
- **(a) Kalibrasyon koşumu (önerilen, ucuz):** Rastgele 8:2 (3.360/840; seed ve liste kaydedilir) üzerinde YOLOv8n orta-füzyon, 640, 300 ep, ön-eğitimsiz:
  ```
  --metrik mAP50 --lit 79.7 --lit-ust 81.16 --tolerans 1.6 \
  --kaynak "Ning vd. 2025 Sensors Tablo 3/6 (79.7); Wan vd. 2025 YOLOv11-RGBT Tablo 11 (81.16); 8:2 3360/840"
  ```
  Tolerans gerekçesi: CFT ile aynı türetme (bağımsız gruplar arası yarı-aralık ~1.6); iki kaynak arası fark 1.46 zaten aralığa alındı. Not: liste aynı olmadığından bu "protokol düzeyi" replikasyondur, satır düzeyi değil.
- **(b) Kapıyı SARI ile geç:** Sahne-bölmesinde yalnız iç tutarlılık (RGB-only, IR-only, orta-füzyon üçlüsü; ≥3 seed) raporlanır, literatür kapısı yerine `replikasyon.md`'de "literatür değeri yok" gerekçesi yazılır.

---

## 5. Değerlendirme protokolü

- **Metrik:** COCO mAP@0.5 (ana) ve mAP@0.5:0.95 (10 IoU eşiği, 101-nokta interpolasyon) [lin_2014_coco]. DAMSDet COCO json + PaddleDetection değerlendirmesi kullanır → rakiplerin hepsi **aynı pycocotools değerlendiricisiyle** (DAMSDet json'larına karşı) skorlanmalı; Ultralytics/YOLOv5 iç `ap_per_class` değeri ayrı satır. VOC tarzı (11-nokta, VOC2007) AP [everingham_2010_voc] kullanılmaz. Ultralytics iç mAP ile pycocotools arasındaki farkın büyüklüğü için sayısal kaynak **BULUNAMADI** → ikisi de raporlanır.
- **Giriş boyutu:** 640×640 (DAMSDet, Fusion-Mamba, YOLOv11-RGBT, CFT varsayılanı). En iyi checkpoint val'e göre seçilir (alan-protokolleri §02: best.pt val).
- **FPPI / FP oranı:** M3FD için standart FPPI protokolü **BULUNAMADI**; KAIST tarzı log-average miss rate (MR) [ning_2025_cgf]'de M3FD için raporlanmış (YOLOv8-RGB 28.0, çift-omurga 26.7 MR, Tablo 3) → önerilen ek metrik: sabit güven eşiğinde FPPI + MR⁻².
- **Bozulma-ortalaması:** Michaelis vd. bozulma altında ortalama performans ve göreli performans (temize oran) yaklaşımı [michaelis_2019_robustdet] (özetten doğrulanan: standart dedektörler bozulmada orijinal performansın %30–60'ına düşer); mCE kökeni [hendrycks_2019_imagenetc]. Öneri: mPC = bozulma×şiddet ortalaması mAP50; rPC = mPC / temiz mAP50.
- **OOD sıfır-atış:**
  - **LLVIP** [jia_2021_llvip]: 15.488 çift; makale bölmeyi %77.6 / %22.4 olarak verir (≈12.025/3.463; yaygın sayılar; train id'leri 010001'den, test 190001'den başlar); yalnız yaya; kutular IR'da çizilip görünüre kopyalanmış; görünür 1920×1080, IR 1280×720; lisans: ticari olmayan kullanım ("Term of Use and License.md"). LLVIP Tablo 3: YOLOv5 görünür 0.908/0.527, IR 0.965/0.670 (AP50/AP). Eşleme: M3FD People → person; diğer 5 sınıf tahminleri atılır.
  - **FLIR-aligned** [zhang_2020_cfr]: 4.129 train / 1.013 test, sınıflar bicycle/car/person, hizasız çiftler elle çıkarılmış. Eşleme: People→person, Car→car; **bicycle karşılığı yok** → bicycle GT'leri "ignore" bölgesi yapılmalı ya da değerlendirmeden çıkarılmalı (ikisi de raporlanır); Motorcycle→bicycle eşlemesi **yapılmamalı** (anlamsal fark). Hazır COCO json: DAMSDet repo `dataset/coco_FLIR_align/`, `dataset/coco_LLVIP/`.
- **Çapraz-veri literatürü:**
  - M3FD'de eğitilip LLVIP/FLIR'de sıfır-atış test edilen **füzyon** dedektörü: **BULUNAMADI** (boşluk → katkı fırsatı).
  - Tek-modalite YOLOv8n (COCO ön-eğitimli, 200 ep, yalnız person) [arbez_2026_lynredmds] Tablo III: M3FD→LLVIP IR 0.29, RGB 0.23; M3FD→FLIR IR 0.67, RGB 0.42; M3FD iç-alan IR 0.86, RGB 0.77 (mAP50). Uyarı: tablo başlığı ile yönelim çelişkili, yön belirsiz.
  - FLIR→M3FD sıfır-atış: donuk ICAFusion 31.4, PG-FM 37.0 mAP50 [shi_2026_pgfm] Tablo 4.
  - FLIR→LLVIP: CFT 46.5/23.0, ICAFusion 76.4/33.8 (mAP50/mAP) [wu_2026_dsaformer] Tablo XIII → **CFT'nin alan kaymasında ciddi çöktüğüne dair tek sayısal kanıt.**

---

## 6. Manipülasyonlar için literatür etki büyüklükleri

| Manipülasyon | Literatür bulgusu (sayı, veri, tablo) | Hipotez kartına öneri |
|---|---|---|
| **Kanal kararması / modalite kaybı (rakip davranışı)** | CFT, rastgele tek-modalite düşürme oranı p_d (p_m=0.5): FLIR 78.7 (0) → 67.6 (0.2) → 55.3 (0.5) → 43.0 (0.8) → 35.0 (1.0); LLVIP 97.5 → 86.8 → 75.8 → 59.6 → 51.7 [zhao_2026_flexiblefusion] Tablo III. DAMSDet FLIR 86.6 → 60.6 (p_d=1). | Beklenti: CFT M3FD'de p=0.5'te temiz değerin ~%70'ine iner (FLIR'de 55.3/78.7=%70) |
| **Modalite-dropout eğitimi (V4 adayı)** | FlexibleFusion FLIR 87.0 → 79.9 (0.5) → 76.0 (1.0) (tutma %87); LLVIP 98.4 → 95.6 [zhao_2026_flexiblefusion] Tablo III. Sözde-bozulma eğitimi (p=0.3): FLIR YOLOX-RGBT R+T 75.5 / yalnız-R 40.1 / yalnız-T 43.3 → önerilen 78.8 / 52.5 / 75.2 (+3.3/+12.4/+31.9) [tian_2025_imbalance] Tablo 2 | Beklenen etki: tek-modalite kaybında +10–30 mAP50 (taban dropout'suz ise) |
| **V1 güvenilirlik kapılı füzyon** | M3FD, YOLOv8m çift-dal, termal bozulma (tam şiddet): uyarlamalı kapı 43.6 vs sabit kapı 38.4 (**+5.1**, %95 bootstrap GA [+3.6, +6.5]) vs tam termal 29.2; temizde 70.0 vs 69.8 (fark ~0) [khatib_2026_trinetra] Tablo IX (tek seed). Doygunluk: 36.8 vs 28.1; bulanıklık 49.8 vs 48.3. DroneVehicle, 6 sentetik bozulma: tutma %95.0 (tanımlayıcı-koşullu) vs %92.0 (içerik-temelli MoE) vs %87.9 (concat) [wu_2026_spectralreliability] (özet). FLIR "robust" karışık bozulma: donuk ICAFusion 40.5 → PG-FM 61.3 (+20.8); KAIST 34.7 → 54.6 [shi_2026_pgfm] Tablo 2. Entropi-yönlendirmeli uyarlamalı füzyonun öncülü [bijelic_2020_seeingfog]; kapılı bilgi füzyonu [kim_2019_gif]; aydınlanma-farkında ağırlıklandırma [li_2019_iafrcnn]; belirsizlik-güdümlü [kim_2022_ugcml]. | Beklenen: temizde ±1 mAP50; bozulmada sabit füzyona göre +3…+8 mAP50 |
| **V2 çapraz-modal öznitelik onarımı** | Modalite halüsinasyonu (RGB-D, tespit) [hoffman_2016_hallucination]; IR→RGB halüsinasyonu ile kişi tespiti [medeiros_2024_hallucidet]. **M3FD veya RGB-T orta-füzyonda öznitelik onarımı için sayısal sonuç BULUNAMADI.** Research Square ön-baskısı (FLIR: tam 80.2, rastgele eksik 73.5, IR yok 63.7) **DOĞRULANAMADI**. | Beklenen etki: birincil literatür yok → kart "keşifsel" olarak açılmalı; karşılaştırma tabanı modalite-dropout eğitimi olmalı (onarım ancak dropout'tan iyiyse anlamlı) |
| **Gürültü / bulanıklık / sis (genel)** | Standart dedektörler bozulmada orijinalin %30–60'ına düşer [michaelis_2019_robustdet] (RGB tek-modalite, COCO/Cityscapes). IR'da kontrast bozulması en etkili tür [medeiros_2026_wiseod] (özet; sayı alınmadı). | — |

**`beklenti.json` için tavan kuralları (önerilen):**
1. **Tek-modalite kararmasında tavan:** IR tamamen kararmışken füzyon mAP50 ≤ aynı bölmedeki RGB-only YOLOv8 mAP50 + 2.0; RGB kararmışken ≤ IR-only + 2.0. Gerekçe: tamamlayıcı bilgi yokken füzyonun tek-modaliteyi aşması beklenmez; M3FD'de tam füzyon kazancının kendisi +3…+4 (rastgele bölme, [wan_2025_yolov11rgbt] Tablo 11) ve sahne-bölmesinde ≤0 [guo_2024_damsdet].
2. **Rastgele %50 modalite kaybında tutma oranı:** > %95 (mAP50_bozuk / mAP50_temiz) → "görülmemiş kadar iyi" → sızıntı/hata denetimi. Gerekçe: çok-sınıflı FLIR'de en iyi bildirilen %91.8 (79.9/87.0) [zhao_2026_flexiblefusion]; LLVIP doygun olduğundan (tek sınıf) kıyas dışı.
3. **V1'in sabit füzyona kazancı (bozulma altında):** > +20 mAP50 → şüpheli (PG-FM'in +20.8'i dondurulmuş, hiç bozulma görmemiş tabana karşı; dropout-eğitimli tabana karşı bu büyüklük beklenmez).
4. **Temiz M3FD'de CFT'ye kazanç:** yalnız bir kapı/onarım modülü eklenmişken > +3 mAP50 → şüpheli (TriNetra temiz fark +0.2).
5. **Gecikme:** TriNetra çift-dal YOLOv8m: 139.8 ms/kare (RTX 3060 Laptop, batch 1), CPU ONNX 408.4 ms [khatib_2026_trinetra] → <500 ms hedefi GPU'da rahat; CPU'da sınırda.

---

## 7. Konumlandırma ve yenilik riski

- **En yakın rakip fikir (yüksek risk):** TriNetra [khatib_2026_trinetra] (arXiv, 2026-11-06): M3FD'de çift-dal YOLOv8m, **etiket gerektirmeyen termal güvenilirlik katsayısı** (histogram entropisi, Laplace varyansı, doygunluk, karşılıklı bilgi, hizalama) ile termal öznitelikleri kapılıyor. Önerimizin V1'i (SNR + entropi → α) kavramsal olarak çok yakın. Farklılaşma ekseni: (i) **iki modalite için simetrik** güvenilirlik (TriNetra yalnız termal; RGB düşürme testi yok), (ii) **paket kaybı / kanal kararması (DDIL)** senaryoları (TriNetra yalnız bozulma), (iii) **V2 onarım** ile birleşik hibrit, (iv) **sıfır-atış OOD** (TriNetra'da yok), (v) çok seed + sızıntısız sahne-bölmesi (TriNetra: tek seed, rastgele bölme).
- Diğer yakın çalışmalar: spektral güvenilirlik tanımlayıcısı + uzman yönlendirme [wu_2026_spectralreliability] (DroneVehicle; modalite düşürmede en büyük kazanç); PG-FM [shi_2026_pgfm] (bozulma-farkında hiperbolik istem; M3FD yalnız transfer); FlexibleFusion [zhao_2026_flexiblefusion] (modalite-dropout + uzman işbirliği; M3FD yok); ProbEn [chen_2022_proben] (eksik modaliteye geç-füzyon olasılıksal topluluk); RSDet [zhao_2026_rsdet]; MBNet [zhou_2020_mbnet].
- **Boşluk:** (1) M3FD'de sızıntısız bölmede, (2) iki-yönlü kanal kararması + paket kaybı + gürültü/sis altında, (3) CFT ve iki-akış YOLOv8'e karşı, (4) M3FD→LLVIP/FLIR sıfır-atış genelleme ile birlikte değerlendirilen güvenilirlik-kapılı + onarımlı füzyon **literatürde bulunamadı**.
- Faz 3'te incelenecek (künye doğrulanmadı): "YOLO-Spectra-Net: Reliability-Aware RGB–Infrared Fusion..." (PMC13667755; erişim engeli), "DRNet: Dynamic routing for robust multispectral object detection under modality missing" (Digital Signal Processing, ScienceDirect PII S1051200426005798; 403), Research Square rs-10718006.

---

## 8. Bilinen tuzaklar

1. **Bölme sızıntısı:** M3FD dosyaları ardışık video karelerinden oluşur (EME 73 segment; TriNetra "komşu dosyalar çoğunlukla aynı sahneden"). Rastgele bölme mAP50'yi ~20 puan şişirir [zhang_2025_eme] Tablo III. Rastgele bölmede elde edilen literatür değerleri (85–92) sahne-bölmesi değerleriyle (64–80) **aynı tabloda karıştırılmaktadır** (ör. [zhu_2025_wavemamba] Tablo 1 ve [shen_2025_irdfusion] Tablo 3'te DAMSDet'in sahne-bölmesi değeri 80.2 rastgele-bölme değerlerinin yanında). Makalede bu tür karışık tablo yapılmamalı.
2. **Kopya-zincirleri:** YOLOv8l RGB 80.9/52.5, IR 79.5/53.1 sayıları Fusion-Mamba'dan FreDFT/DSAFormer/WaveMamba'ya aynen taşınmış; CFT 88.2/59.0 aynı grubun iki makalesinde. Bağımsız kaynak sayılırken bu zincirler tek kaynak sayılmalı.
3. **Bölme atıf karışıklığı:** WD-FQDet "TFDet'i izleyerek 3.368/831" der, TFDet ise 2.905/1.295 kullanır [yang_2026_wdfqdet] vs [zhang_2025_tfdet]. Bölme her zaman liste dosyasıyla (hash) tanımlanmalı.
4. **"M3FD 4.2k train + 300 test" hatası:** [arbez_2026_lynredmds] M3FD'yi böyle tanımlar; 300 çift yalnız-füzyon alt kümesidir, tespit testi değildir.
5. **Etiket sayısı tutarsızlığı:** 34.407 (README) vs 33.603 [liang_2023_eaef]; DAMSDet bölmesinde 4.199 çift (1 eksik). K2 sayımı ve eksik çift kimliği.
6. **Anotasyon biçimi:** README YOLO txt der; EME betiği XML okur. YOLO'ya çevirirken sınıf sırası (TarDAL loader: People, Car, Bus, Lamp, Motorcycle, Truck) rakipler arasında sabitlenmeli.
7. **RGB-IR hizalama:** M3FD/LLVIP hizalı yayımlanır; FLIR-aligned elle ayıklanmış ama artık kayma içerir [zhang_2020_cfr]. Sentetik "paket kaybı" ile hizalama bozulması karıştırılmamalı; TriNetra güvenilirlik skorunun hizasızlığı algılamadığını bildirir.
8. **LLVIP/FLIR etiket farkları:** LLVIP kutuları IR'da çizilip görünüre kopyalanmış (gece RGB'de görünmeyen kişiler GT'de var → RGB-ağırlıklı modeller cezalanır); LLVIP yalnız person; FLIR'de bicycle sınıfı M3FD'de yok; FLIR "person" bisikletlileri de kapsayabilir (doğrulanmadı).
9. **COCO vs VOC mAP:** COCO 101-nokta, VOC2007 11-nokta interpolasyon; mAP "@0.5:0.95" ile "mAP" sütunları bazı makalelerde açıkça tanımlanmamış (ör. [yang_2026_wdfqdet]). Her tabloda değerlendirici adı yazılmalı.
10. **CFT'nin eski YOLOv5 tabanı:** torch ≥1.7 dönemi kod; güncel PyTorch'ta `utils/datasets.py` ve AMP API'leri yama gerektirebilir → `baselines/PATCHES.md`.
11. **YOLOv11-RGBT tablo hatası:** Tablo 11'de YOLOv8m/l orta-füzyon satırları n/s satırlarının kopyası → bu iki satır çıpa olarak kullanılmamalı.
12. **Lisans:** CFT, YOLOv11-RGBT, DEYOLO, Ultralytics AGPL-3.0; M3FD lisanssız (yalnız atıf); LLVIP ticari olmayan. Kod yayımlanırsa AGPL yükümlülüğü.

---

## 9. Türkçe terim önerileri

| Türkçe | İngilizce |
|---|---|
| güvenilirlik kapılı füzyon | reliability-gated fusion |
| çapraz-modal öznitelik onarımı | cross-modal feature imputation |
| modalite halüsinasyonu | modality hallucination |
| modalite düşürme eğitimi | modality dropout training |
| eksik modalite | missing modality |
| kanal kararması | channel blackout |
| orta (öznitelik düzeyi) füzyon | mid-level (feature-level) fusion |
| sahne-ayrık bölme | scene-disjoint split |
| sıfır-atış alanlar-arası değerlendirme | zero-shot cross-dataset evaluation |
| bozulma altında ortalama performans / göreli performans | mean performance under corruption (mPC) / relative performance (rPC) |
| kayıp-ortalamalı ıska oranı | log-average miss rate (MR⁻²) |

---

## 10. BULUNAMADI / DOĞRULANAMADI özeti

- M3FD resmî tespit bölmesi listesi (zip içinde `meta/scenario.json` olup olmadığı) — **BULUNAMADI**, K2 arşivi açınca kontrol.
- M3FD veri lisansı — **BULUNAMADI** (beyan yok).
- Liang 8:2 listesi — **BULUNAMADI**.
- CFT'nin M3FD'de seed std'si — **BULUNAMADI**; DAMSDet'in CFT eğitim ayarları — **BULUNAMADI**.
- Sahne-bölmesinde iki-akış YOLOv8 ve tek-modalite YOLOv8 değerleri — **BULUNAMADI**.
- M3FD'de eğitilmiş füzyon dedektörünün LLVIP/FLIR sıfır-atış sonucu — **BULUNAMADI**.
- RGB-T orta-füzyonda öznitelik onarımı için sayısal sonuç — **BULUNAMADI**.
- YOLOv11-RGBT orta-füzyon operatörü (concat/add) — **BULUNAMADI** (YAML'dan doğrulanacak).
- MDPI Sensors 26(20):6490 CFT 84.7/50.8; FQDNet (Remote Sens. 17(6):1095) iki-akış YOLOv8 81.9/55.5; Research Square rs-10718006; DRNet; YOLO-Spectra-Net — **DOĞRULANAMADI** (403 / erişim engeli).

---

## 11. Kaynak listesi (URL — erişim 2026-11-23)

- TarDAL / M3FD repo: https://github.com/JinyuanLiu-CV/TarDAL ; README: https://raw.githubusercontent.com/JinyuanLiu-CV/TarDAL/main/README.md ; loader: https://raw.githubusercontent.com/JinyuanLiu-CV/TarDAL/main/loader/m3fd.py ; bölme üretici: https://raw.githubusercontent.com/JinyuanLiu-CV/TarDAL/main/tools/scenario_reader.py ; commit API: https://api.github.com/repos/JinyuanLiu-CV/TarDAL/commits
- M3FD Drive klasörü: https://drive.google.com/drive/folders/1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6 (listeleme: https://drive.google.com/embeddedfolderview?id=1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6); Baidu: https://pan.baidu.com/s/1GoJrrl_mn2HNQVDSUdPCrw?pwd=M3FD
- TarDAL künyesi (OpenAlex): https://api.openalex.org/works/doi:10.1109/CVPR52688.2022.00571
- CFT: https://arxiv.org/abs/2111.00273 ; repo: https://github.com/DocF/multispectral-object-detection ; API: https://api.github.com/repos/DocF/multispectral-object-detection ; train.py: https://raw.githubusercontent.com/DocF/multispectral-object-detection/main/train.py ; yaml listesi: https://api.github.com/repos/DocF/multispectral-object-detection/contents/models/transformer
- DAMSDet: https://arxiv.org/html/2403.00326v3 ; https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03984.pdf ; repo: https://github.com/gjj45/DAMSDet ; ağaç: https://api.github.com/repos/gjj45/DAMSDet/git/trees/HEAD?recursive=1
- EME (Rethinking Early-Fusion): https://arxiv.org/html/2405.16038v1 ; repo: https://github.com/XueZ-phd/Efficient-RGB-T-Early-Fusion-Detection ; test listesi: https://raw.githubusercontent.com/XueZ-phd/Efficient-RGB-T-Early-Fusion-Detection/main/dataset/m3fd-zxSplit/test.txt
- TFDet: https://arxiv.org/html/2305.16580v4
- EAEF: https://ar5iv.labs.arxiv.org/html/2303.15710 ; https://api.openalex.org/works/doi:10.1109%2FLRA.2023.3272269 ; repo ağacı: https://api.github.com/repos/FreeformRobotics/EAEFNet/git/trees/HEAD?recursive=1
- Fusion-Mamba: https://arxiv.org/html/2404.09146v1
- FreDFT: https://arxiv.org/html/2511.10046v2
- DSAFormer: https://arxiv.org/html/2606.31015
- CFGPNet: https://arxiv.org/html/2608.06205
- WaveMamba: https://arxiv.org/html/2507.18173
- IRDFusion: https://arxiv.org/html/2509.09085
- WD-FQDet: https://arxiv.org/html/2605.13621
- SFEDet: https://arxiv.org/html/2606.30215
- YOLOv11-RGBT: https://arxiv.org/abs/2506.14696 ; https://arxiv.org/html/2506.14696v2 ; repo: https://github.com/wandahangFY/YOLOv11-RGBT ; API: https://api.github.com/repos/wandahangFY/YOLOv11-RGBT/commits
- DEYOLO: https://arxiv.org/html/2412.04931v1 ; https://api.github.com/repos/chips96/DEYOLO
- Ning vd. 2025 (Sensors): https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12157200/fullTextXML ; https://api.openalex.org/works/doi:10.3390/s25113392
- FQDNet künyesi: https://api.openalex.org/works/doi:10.3390/rs17061095
- FD2-Net: https://arxiv.org/html/2412.09258
- TriNetra: https://arxiv.org/abs/2611.09725 ; https://arxiv.org/html/2611.09725
- Spectral reliability descriptors: https://arxiv.org/abs/2606.01173
- PG-FM (Shifting Focus by Reliability): https://arxiv.org/html/2610.41204
- FlexibleFusion (Residual OT Experts): https://arxiv.org/html/2609.03516
- Extreme Modality Imbalance: https://arxiv.org/html/2505.22154
- LYNRED-MDS: https://arxiv.org/html/2607.01871
- WiSE-OD: https://arxiv.org/abs/2507.18925
- LLVIP: https://arxiv.org/abs/2108.10831 ; https://ar5iv.labs.arxiv.org/html/2108.10831 ; https://github.com/bupt-ai-cz/LLVIP
- FLIR-aligned (CFR): https://arxiv.org/abs/2009.12664 ; https://ar5iv.labs.arxiv.org/html/2009.12664
- ICAFusion: https://arxiv.org/abs/2308.07504 ; OpenAlex araması
- ProbEn: https://arxiv.org/abs/2104.02904
- Seeing Through Fog: https://arxiv.org/abs/1902.08913
- Michaelis vd.: https://arxiv.org/abs/1907.07484 ; Hendrycks & Dietterich: https://arxiv.org/abs/1903.12261
- YOLOv8 atıfı: https://docs.ultralytics.com/models/yolov8/ ; YOLOv5 v7.0 Zenodo: https://zenodo.org/records/3908559
- OpenAlex künye doğrulamaları (GIF, IAF R-CNN, UGCML, MBNet, RSDet, HalluciDet, Hoffman, COCO, VOC, DAMSDet, TFDet, EME, Fusion-Mamba, ICAFusion): https://api.openalex.org/works?search=...
- Doğrulanamayanlar: https://www.mdpi.com/1424-8220/26/20/6490 (403); https://www.mdpi.com/2072-4292/17/6/1095 (403); https://www.researchsquare.com/article/rs-10718006/v1 ; https://www.sciencedirect.com/science/article/abs/pii/S1051200426005798 (403); https://pmc.ncbi.nlm.nih.gov/articles/PMC13667755
