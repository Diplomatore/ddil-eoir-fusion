# DAMSDet Kurulumu (K5 dış rakip, eğitimsiz)

*rakip-kurucu · 2026-12-08.* Resmî kod **değiştirilmedi**. Bu dosya pinli ağaca eklenen tek dosya; `.git/info/exclude`
ile dışlandığı için `git -C baselines/damsdet status --porcelain` boş kalır. Köprü ve uyarlayıcı `scripts/` altında.
**Test kümesinde bu görevde hiçbir çıkarım ya da metrik yapılmadı. Val'de mAP hesaplanmadı.**

## 1. Pin ve lisans (R1)

| öğe | değer |
|---|---|
| repo | github.com/gjj45/DAMSDet, **Apache-2.0** (`LICENSE`; AGPL yükümlülüğü yok) |
| commit | `faeed361a0ff668550339fcf48a3b4eeeb128eb8` (2024-07-23, HEAD = son commit) |
| config | `configs/damsdet/damsdet_r50vd_m3fd.yml` (R50-vd ×2 omurga, HybridEncoder, DAMS_DETR_Transformer, DINOHead, 300 sorgu) |
| ağırlık | README "M3FD_pretrain_weights" → Drive `1V1ohLT2YeUyX_AcMogO8tnWFiHqMgLvH` → `baselines/agirliklar/damsdet/m3fd_best_model.pdparams` (316.381.495 bayt, sha256 `e1a37c649d69437d3a35c545db395fdd02e18b94a8e40f0ebc70237b2a7624d3`) |
| param | 79.062.150 (kodla sayıldı; makalede yok, issue #14) |
| ağırlık eşleşmesi | 1191/1191 anahtar ad+şekil eşleşti (katı denetim, `damsdet_degerlendir.py`) |

## 2. Kopyala-çalıştır kurulum (yerel Windows, Git Bash)

```bash
WS="<WS>"
cd "$WS/rakip"
git clone https://github.com/gjj45/DAMSDet damsdet
git -C damsdet checkout faeed361a0ff668550339fcf48a3b4eeeb128eb8
echo "SETUP.md" >> damsdet/.git/info/exclude
mkdir -p agirliklar/damsdet
"$WS/env/.venv/Scripts/python.exe" -m gdown 1V1ohLT2YeUyX_AcMogO8tnWFiHqMgLvH -O agirliklar/damsdet/
sha256sum agirliklar/damsdet/m3fd_best_model.pdparams   # e1a37c64...7624d3

# Paddle ortamı (README: Paddle 2.5 / CUDA 11.7 / Py3.8 Linux → yerelde Windows eşdeğeri: 2.5.2, CUDA 12.0, Py3.11)
cd "$WS/env"
uv venv .venv-paddle --python "<EV>/AppData/Roaming/uv/python/cpython-3.11.16-windows-x86_64-none/python.exe"
curl -L -o paddlepaddle_gpu-2.5.2.post120-cp311-cp311-win_amd64.whl \
  https://paddle-wheel.bj.bcebos.com/2.5.2/windows/windows-gpu-cuda12.0-cudnn8.9.1-mkl-avx-vs2019/paddlepaddle_gpu-2.5.2.post120-cp311-cp311-win_amd64.whl
# sha256 316ed7749f28c331845f5ebfeecd1c52b4accda479ebc5d85871d6829b1fd69f
uv pip install --python .venv-paddle/Scripts/python.exe ./paddlepaddle_gpu-2.5.2.post120-cp311-cp311-win_amd64.whl \
  "numpy==1.23.5" "opencv-python==4.6.0.66" pycocotools tqdm typeguard PyYAML shapely scipy terminaltables Cython \
  requests six "setuptools<70" \
  "nvidia-cudnn-cu12==8.9.7.29" "nvidia-cublas-cu12==12.1.3.1" "nvidia-cuda-runtime-cu12==12.1.105"
uv pip freeze --python .venv-paddle/Scripts/python.exe   # → env/requirements-paddle.lock
```
Sistemde CUDA araç takımı yok. Paddle'ın Windows tekerleği CUDA/cuDNN DLL'lerini paketlemiyor. Bu yüzden
`damsdet_degerlendir.py`, paddle import edilmeden önce venv'deki `nvidia/*/bin` klasörlerini PATH'e ekliyor.
`paddle.utils.run_check()`: "PaddlePaddle works well on 1 GPU" (GTX 1650, CC 7.5, cuDNN 8.9, sürücü 555.97).
`ppdet` kurulmuyor (`pip install -e .` repo'ya egg-info yazar). Uyarlayıcı repo'yu `sys.path`'e koyuyor ve
`sys.dont_write_bytecode` ile `__pycache__` yazmıyor. `ms_deformable_attn` özel op'u derlenmedi. Kod bunu kendisi
`try/except` ile saf Paddle `deformable_attention_core_func` yoluna düşürüyor (resmî davranış, `deformable_transformer.py:68-71`).

## 3. Sınıf eşlemesi

| DAMSDet etiket indeksi (`label_list.txt`, `m3fd_*_new.json` category_id) | ad | bizim K2 `category_id` / `SINIFLAR` |
|---|---|---|
| 0 | People | 0 People |
| 1 | Car | 1 Car |
| 2 | Bus | 2 Bus |
| 3 | Motorcycle | 3 Motorcycle |
| 4 | Lamp | 4 Lamp |
| 5 | Truck | 5 Truck |

ppdet `COCODataSet` `catid2clsid`'i sıralı kategori kimliklerinden kurduğu için eşleme **özdeşlik**. Uyarlayıcı her
çalışmada `label_list.txt` ile `num_classes=6`'yı denetliyor, uyuşmazlıkta duruyor. GT denetimi: bizim
train+val `coco.json` ↔ DAMSDet `m3fd_train_new.json` 3.368/3.368 kare birebir aynı (sınıf, kutu, iscrowd).
K5'te test için aynı denetim (`m3fd_val_new.json`) köprü içinde değerlendirmeden önce koşuyor.

## 4. Boru hattı ve köprü

- `scripts/damsdet_degerlendir.py` (Paddle ortamı): resmî `EvalReader` operatör sınıfları config'ten aynen kuruluyor:
  Multi_Decode (BGR→RGB, IR 3 kanal) → Multi_Resize 640×640 `keep_ratio=False` `interp=2` → **bozulma.boz()** →
  Multi_NormalizeImage (/255) → Multi_Permute → model → DETRPostProcess (top-300, NMS yok). COCO sonucu resmî
  `get_det_res` ile aynı (w=x2−x1, kırpma yok). Çıktı biçimi `rakip_degerlendir.py` ile aynı:
  `preds_<senaryo>.json.gz`, `eval_ozet.json`. mAP için aynı `coco_degerlendir` (pycocotools), FP için aynı `fp_say`.
- `scripts/damsdet_kos.py` (köprü): `--mod duman` val 50 kare, mAP yok, tanı alanları. `--mod test` yalnız
  `DDIL_TEST_KILIDI=ACIK` ve `-test` varyantında çalışıyor; `test_*` anahtarlarını metrics.json ve test_kilitli.json'a yazıyor.
- `scripts/diagnosis/damsdet_esdegerlik.py`: aynı karelerde resmî `TestDataset+TestReader` (multi_infer yolu) ↔ bizim
  uyarlayıcı (temiz) karşılaştırması.

## 5. Protokol farkları (R3)

| # | konu | resmî | bizde | gerekçe | rakibe etki |
|---|---|---|---|---|---|
| D1 | Paddle/CUDA/Python | 2.5 / 11.7 / 3.8 Linux | 2.5.2.post120 / 12.0 (cuDNN 8.9.7) / 3.11 Windows | yerel GPU (L4 bütçesi 0) | Nötr. Resmî okuyucuyla çıktı farkı 0 (50 kare) |
| D2 | ağırlık | `best_model`, DAMSDet val'inde (= **bizim test**) `--eval` ile seçilmiş | aynen, eğitimsiz | resmî ağırlık en sadık temsil; issue #7 yeniden eğitimin makale değerine ulaşmadığını bildiriyor | **İyimser yan (rakip lehine)** → makalede beyan |
| D3 | ağırlığın gördüğü veri | train 3.368 (bizim train+val) | val'de metrik yok; yalnız test | sızıntı | Nötr |
| D4 | değerlendirici | PaddleDetection COCO (pycocotools) | ortak `coco_degerlendir` (pycocotools, maxDets 100), bütün 300 tespit | adil karşılaştırma | Nötr (aynı kütüphane) |
| D5 | eval batch | 4 | 1 | gecikme ölçümü; 640×640 sabit, dolgu yok | Nötr (BN eval) |
| D6 | bozulma ölçeği | — | Multi_Resize sonrası 640×640 (DAMSDet'in model girdisi; CFT/YOLO'da uzun kenar 640 + letterbox) | "model-girdi ölçeğinde" ilkesi (bozulma.py); özgün çözünürlüğe çift yeniden boyutlama temiz skoru düşürürdü | 768→640 dikey ölçekte 16 satırlık şerit özgünde ≈19 satır (YOLO'da ≈26), σ=3 bulanıklık dikeyde özgünde 3.6 px (YOLO'da 4.8). Şerit/bulanıklık DAMSDet için biraz daha **hafif** → rakip lehine. Gürültü/karartma/kontrast aynı |
| D7 | kutu kırpma | yok (get_det_res) | yok | resmî davranış (CFT/YOLO kendi postprocess'leriyle kırpıyor) | Nötr |

**D6 için şef önerisi (2026-12-08) incelendi: "bozulmayı özgün çözünürlükte uygula, sonra 640'a ölçeklensin" UYGULANMADI.**
Gerekçe: önerinin dayandığı öncül yanlış. YOLO/CFT bozulmayı özgün çözünürlükte değil, **kendi model-girdi ölçeklerinde**
uyguluyor (`rakip_degerlendir.py`: önce uzun kenar 640'a yeniden boyutlama, sonra `boz`, sonra letterbox;
`bozulma.py` docstring'i parametreleri "~640 px model girdisine göre" tanımlıyor). DAMSDet uyarlayıcısı aynı ilkeyi
izliyor: `boz` DAMSDet'in model girdisine (Multi_Resize sonrası 640×640) uygulanıyor. Böylece model-girdi uzayında
σ_gürültü=0.18, σ_bulanıklık=3 px, 16 satırlık şerit ve p değerleri üç rakipte **birebir aynı**. Özgün çözünürlükte
(1024×768) uygulamak ise bozulmaları DAMSDet için model girdisinde **hafifletirdi**, yani D6 farkını büyütürdü:
- gürültü σ, 640×640'a kübik küçültmede 0.86 katına iner (ölçüldü: 45.9 → 39.4);
- bulanıklık σ model girdisinde 1.9 px (yatay) / 2.5 px (dikey) olur, YOLO/CFT'de 3 px;
- şerit yüksekliği model girdisinde 13.3 satır olur, YOLO/CFT'de 16.
Kalan fark yalnız DAMSDet'in en-boy oranını korumayan 640×640 germesinden geliyor: özgün piksele geri izdüşümde şerit ve
dikey bulanıklık biraz ince kalıyor. Bu fark, tek ölçekte birebir eşitlenemez. 640×480'e küçültüp bozduktan sonra
640×640'a yeniden ölçeklemek, bozuk senaryolara temizde olmayan çift yeniden örnekleme kaybı ekler (rakip aleyhine
karışıklık). Ayrıca temiz senaryodaki resmî eşdeğerliği de bozar. Karar: mevcut uygulama korunuyor, D6 beyanı kalıyor.
Şef isterse K5'te paket kaybı ve bulanıklık için "YOLO geometrisi" duyarlılık kolu ile çift ölçek temiz kontrolü
eklenebilir (ek ≈10 dk yerel GPU). Bu kol ancak ön-kayıt güncellenerek, test görülmeden eklenir.

Kırmızı çizgi denetimi: giriş boyutu, interpolasyon, normalizasyon, sorgu sayısı ve post-process config'ten aynen.
Augmentation yok (çıkarım).

## 6. Yerel duman (GTX 1650, FP32)

`runs/20261208-113012_damsdet_duman_yerel_s0`: rc=0, 209 s. Val'den 50 eşit aralıklı kare × 9 senaryo, mAP yok.
- Resmî okuyucu eşdeğerliği: **ESDEGER**, en büyük skor farkı 0.0, kutu farkı 0.0 px (50/50 kare).
- Sınıf eşlemesi: GT↔tahmin argmax 6/6 özdeş (People 261/261, Car 195/196, Bus 4, Motorcycle 5, Lamp 8, Truck 5).
- Kanal sırası: güven ≥0.5 ve GT ile eşleşen kutu sayısı, doğru sırada 401, RGB↔IR takasında 239 (502 GT kutudan).
  Asıl kanıt resmî eşdeğerlik.
- Bozulma girdiye ulaşıyor: 8/8 senaryoda güven ≥0.5 tespit sayısı temizden (437) farklı (RGB karartma 225,
  IR karartma 174, p30 399, p50 365, gürültü 210, bulanıklık 221, sis 428, IR kontrast 397).
- 300 tespit/kare. Güven ≥0.5 kutuların hepsi görüntü içinde. 9/9 `preds_*.json.gz` `hata_kirilim.preds_oku` ile okunuyor.
- Gecikme (batch 1, ileri + post-process): 209 ms. Uçtan uca (ön-işleme + bozulma dahil) 280 ms.
- `runs/20261208-112937_damsdet_duman_yerel_s0` rc=96: araç hatası. kosum.py, Windows'ta göreli yorumlayıcı yolunu
  bulamadı, komut hiç başlamadı. Elle damgalandı. **Ders: kuyruk satırında mutlak yorumlayıcı yolu kullan.**

## 7. Süre tahmini (K5 test, 831 × 9 = 7.479 kare)

| hedef | ölçüm | tahmin |
|---|---|---|
| yerel GTX 1650 | ≈0.30 s/kare (duman, senaryo başına 14–20 s / 50 kare) | **≈40 dk** (+1 dk kurulum + 3 dk duman aşaması). L4 bütçesi 0 |
| yerel CPU | 7.3 s/kare (14 kare ölçüldü) | ≈15 sa → kullanılmaz |
| Colab L4 | ölçülmedi | gerekmedi; defter yazılmadı |

## 8. K5'te koşulacak (şef; kuyruk YAZILDI, BAŞLATILMADI)

`queues/k5-damsdet.jsonl`: 2 satır, ön-kayıt `queues/k5-damsdet.beklenti.json`.
- a1 `damsdet_duman` s0: val 50 kare boru hattı kapısı.
- a3 `damsdet-test` s0: test 831 × 9 senaryo, bir kez.

```bash
cd "$WS"; SK="<WS>/tools"
# kosum.py --gpu-zorunlu torch istiyor → kuyruğu torch'lu env/.venv Python'uyla koş; GPU'da başka iş olmamalı
DDIL_TEST_KILIDI=ACIK PYTHONIOENCODING=utf-8 env/.venv/Scripts/python.exe "$SK/kuyruk.py" --kok . kos k5-damsdet --kademeli
env/.venv/Scripts/python.exe "$SK/beklenti_kontrol.py" --kok . --kuyruk k5-damsdet --asama 3
python SK/replikasyon_kapisi.py --kok WS --baseline damsdet-test --metrik test_map50 --lit 80.2 --tolerans 2.0 --min-seed 1 \
  --kaynak "Guo vd. 2024 DAMSDet ECCV Tablo 1: M3FD mAP50=80.2; sahne bölmesi 3368/831; 640x640; resmî ağırlık"
python SK/replikasyon_kapisi.py --kok WS --baseline damsdet-test --metrik test_map5095 --lit 52.9 --tolerans 2.5 --min-seed 1 \
  --kaynak "Guo vd. 2024 Tablo 1: M3FD mAP=52.9"
```
Segment-ayrık alt küme (R5, 456 kare) K5 analizinde `preds_*.json.gz`'den sonradan hesaplanır, CFT/YOLO ile aynı yoldan.

## 9. Makalede beyan edilecekler

1. DAMSDet **resmî kodu ve yayımlı M3FD ağırlığıyla, yeniden eğitilmeden** değerlendirildi (commit, sha256).
2. Ağırlık DAMSDet train'inin tamamında eğitildi, yani bizim val'imizi gördü. Bu yüzden yalnız kilitli testte bir kez ölçüldü.
3. Yayımlı checkpoint DAMSDet'in val'ine göre seçildi; bu val bizim test kümemiz. Temiz test skoru **iyimser yanlı**
   (rakip lehine). Dayanıklılık oranları (tutma, rPC) temize oranlandığı için yan kısmen nötrleşir.
4. Eğitimde fotometrik artırma var (`Multi_RandomDistort`), modalite düşürme yok.
5. Bozulma, DAMSDet'in kendi model-girdi ölçeğinde (640×640) uygulandı. Şerit ve bulanıklık özgün piksel ölçeğinde
   YOLO/CFT'ye göre biraz hafif (D6, rakip lehine).
