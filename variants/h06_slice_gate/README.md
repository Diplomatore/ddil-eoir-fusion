# H06 — dilim dropout + uzamsal kapı (`yolov8_dual_md_dilim_kapi`)

**Ebeveynden farkı (tek cümle):** H05 (`yolov8_dual_md_dilim`, dilim modlu modalite-dropout, pay 0.5) ile birebir aynı eğitim; tek ek,
H02'nin uzamsal güvenilirlik kapısı (katman 21–23 Concat → `UzamsalKapiConcat`, son 1×1 sıfır → w ≡ 1 başlangıç). Kart: `hypotheses/H06.md`.

## Dosyalar
| dosya | ne |
|---|---|
| `egit.py` | `dilimkapitrainer_sinifi = h02.kapitrainer_sinifi(h05.dilimtrainer_sinifi(DetectionTrainer))` — iki modül İÇE AKTARILIR; yalnız `get_model` (H02) ve `preprocess_batch` (H05) ezildiği assert edilir |
| `birim_test.py` | H05 yerel dumanı (`runs/20261208-110921_…`) ile: md_sayim ve train_batch* bayt-aynı (aynı dropout/blok çekilişi), kapı özdeşlik 0.0, kapı EMA'da eğitilmiş, param 4.491.608. Sonuç `smoke/birim_test_sonuc.json` (GEÇTİ) |
| `geriye_uyum_testi.py` | `scripts/rakip_kos.py` eski (`smoke/backup/`) / yeni: 9 mevcut kolda komut, `kosum_ayar.json`, `metrics.json` bayt-aynı; H06 ve H07 kolları GEÇTİ (`smoke/geriye_uyum_sonuc.txt`) |
| `smoke/backup/` | değişiklik öncesi `rakip_kos.py`, `beklenti_ozel.py`, `defter_uret.py`, `paket_hazirla.py`, `k4_h05.ipynb` + SHA256.txt (pakete girmez) |

## Nasıl koşulur
Kuyruk `queues/k4-h06.jsonl` (4 satır: a1 duman, a2 s0, a3 s1, s2; Colab L4, şef başlatır). Beklenti H05 sonucu formülle girdiği için
ÖNCEDEN yazılamaz: H05 kuyruğu (3 seed) bitince `python queues/uret_k4_h06_beklenti.py --kok .` (defter `k4_h06.ipynb` bunu kendisi koşar;
ön koşul tutmazsa DURUR). Tek koşum:
```
python scripts/rakip_kos.py --rakip yolov8_dual_md_dilim_kapi --bolme sahne --seed 0 --epochs 100 --cache False --close-mosaic 0 --modalite-dropout 0.30 --dilim-pay 0.5 --run-dir {RUN_DIR}
```
Yerel duman: `runs/20261208-124747_yolov8_dual_md_dilim_kapi_duman_yerel_s0` (rc 0; özdeşlik 0.0; epoch 28.5 s).
