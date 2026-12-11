# H09 — çıkarım-zamanı kapı müdahalesi (yerel, 0 L4)

**Ebeveynden farkı (tek cümle):** H02 s0 best.pt yeniden eğitilmeden, değerlendirmede `UzamsalKapiConcat` örneklerinin
`forward`'u sarılır ve kapı ağırlığı w koşula göre değiştirilir (C0 öğrenilmiş · C1 w̄_temiz · C2 1 · C3 kâhin w̄_kar · C4 kâhin 0).
Kart: `hypotheses/H09.md`. Kod: `scripts/analysis/h09_gate_intervention.py` (kartın uygulama notundaki yer; bu klasör yalnız README).

## Koşumlar (s0)
| adım | koşum | durum |
|---|---|---|
| w̄ (eğitim 300 görüntü, seed 0; val/test kesişimi 0) | `runs/20261208-113212_h09_wbar_s0` → `results/analysis/h09_wbar.json` | BİTTİ rc=0 |
| kanca birim testi (C0 bit-eşit GPU+CPU, C2 tam 1.0, C1 sabit, C3/C4 maske hizası) | `runs/20261208-113329_h09_birim_s0` | BİTTİ rc=0, geçti |
| yerel duman (m3fd_duman/val, C0 ve C3) | `runs/20261208-113400_h09_duman_yerel_C0_s0`, `…113425_h09_duman_yerel_C3_s0` | BİTTİ rc=0 |
| C0 → (tavan (a) kapısı) → C1, C2, C3, C4, H01 ref | kuyruk `queues/k4-h09.jsonl` (+ `.beklenti.json`), YEREL GTX 1650 | şef başlatır |

Ağırlıklar Drive'dan (`<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/runs/<id>/egitim/weights/best.pt`) aynı göreli yola
kopyalandı, sha256 eşleşti (H02 s0 `dec2b20c…`, H01 s0 `0da73c93…`).

## Nasıl koşulur
```
# kuyruk (şef): yerel, GPU, sıralı
<uv-python> SK/kuyruk.py --kok WS kos k4-h09 --kademeli --paralel 1
# özet + kart etiketleri (tahlil girdisi; kuyruk bittikten sonra)
env/.venv/Scripts/python.exe scripts/analysis/h09_gate_intervention.py ozet --seedler 0      # H02-tamamlama sonrası: --seedler 0,1,2
```
s1/s2 (H02-tamamlama bitince): aynı `wbar --anahtar <run_id>` → `birim` → `degerlendir` satırları, ağırlık `runs/<H02 s1/s2>/…/best.pt`,
H01 ref `runs/20261207-054530/064208_yolov8_dual_md_s{1,2}`. H06 ablasyonu (1)–(2): aynı betik, `--agirlik` H06 best.pt.

## Uygulama ayrıntıları (kartın bıraktığı boşluklar)
- w̄ ve C1 sabitleri letterbox dolgusu dışındaki hücrelerin ortalaması (H02 `KapiOlcer` ile aynı hücre tanımı). C1'de sabit, dolgu dahil bütün hücrelere yazılır.
- C3/C4 maskesi model girdisi (letterbox'lı) koordinatında; `avg_pool2d(stride)` oranı ≥ 0.5 olan hücre "kayıp". P5'te (adım 32) bir hücre iki şerit kapsadığından
  tek şeritli hücreler de (oran tam 0.5) maskelenir → P5'te maskeli hücre oranı satır kayıp oranından büyük (duman p30: P5 0.45, P3/P4 0.27).
- Düşen modaliteye göre p50 kırılımı (`val_map50__paket_kaybi_p50__{rgb,ir}_dustu`) aynı preds üzerinde pycocotools alt kümesiyle.
- R_p50 n = 3'te iki biçimde raporlanır (ortalamaların oranı = etikette kullanılan; oranların ortalaması).
