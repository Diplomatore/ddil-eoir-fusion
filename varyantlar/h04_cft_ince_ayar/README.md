# H04 — CFT'ye modalite-dropout ince ayarı (`cft_ft20_md` Kol A / `cft_ft20` Kol B)

**Ebeveynden farkı (tek cümle):** Kol A, Kol B (karar ebeveyni: CFT taban best.pt'sinden 20 epoch ince ayar, dropout yok) ile aynı
betik ve aynı batch dizisiyle eğitilir; tek fark, eğitim yükleyicisinden çıkan her (mozaik sonrası) görüntüde bağımsız olarak %15
olasılıkla RGB kanallarının (0:3), %15 olasılıkla IR kanallarının (3:6) sıfırlanmasıdır (p_d = 0.30; ikisi birden asla).
Kart: `hipotezler/H04.md`. Varyant adları kartın üst tablosuyla aynı (`cft_ft20_md`, `cft_ft20`).

## Dosyalar
| dosya | ne |
|---|---|
| `egit.py` | `scripts/_egit_cft.py`'yi DEĞİŞTİRMEDEN içe aktarır (Y1–Y5 aynen), sonra bellekte: **E1** `utils.datasets.create_dataloader_rgb_ir` sarılır, yalnız `augment=True` yükleyicisi `MDYukleyici` (uint8 B×6×H×W, H01'in AYNI `maskeler` RNG'si: batch başına ayrı `torch.Generator`, tohum f(seed, epoch, batch) → küresel RNG'ye dokunmaz); **E2** `intersect_dicts` exclude'u yok sayar (anchor/anchor_grid best.pt'den; tam aktarım değilse DUR); **E3** `ComputeLoss.__init__` kancası eğitim başındaki anchor'ları best.pt ile karşılaştırır (`egitim/yukleme_denetim.json`, farklıysa DUR). Ön denetim: başlangıç checkpoint'i soyulmuş (optimizer None, epoch −1; Tuzak 1) ve `--cfg` yaml'ı = checkpoint yaml'ı. Sayımlar `egitim/md_sayim.json` |
| `varyant_kos.py` | Köprü (kuyruk satırı bunu çağırır): taban best.pt'yi bulur (`--baslangic auto`: `runs/*/config.json` kuyruk `k3-cft-v2[-devamN]`, varyant `cft`, seed = s, `.done` rc 0 → `egitim/weights/best.pt`; yoksa/belirsizse rc 2), Colab'da yerel SSD'ye bayt doğrulamalı kopyalar, cfg'yi `rakip_kos.py` ile aynı üretir, `egit.py` ile 20 ep eğitir (`--noautoanchor`, hyp.scratch, batch 16, 640, AMP L4'te açık), **son epoch `last.pt`'yi** `rakip_kos.py --rakip cft --sadece-degerlendir` ile değerlendirir (CFT kolunun aynı boru hattı, 9 senaryo), repo-fitness `best.pt`'yi ikincil olarak kopyalar, metrics.json'a H04 alanlarını ekler. `--on-kapi` (aşama 3): eğitimden önce s0 eşli kapısı |
| `on_kapi.py` | s0 kapısının eşli kısmı (A_s0 − B_s0, geçerlilik, tavanlar) → `scripts/beklenti_ozel.py --asama 2`; İHLAL/eksik → rc 3, eğitim yok (`ON_KAPI_IHLAL.json`). Neden: `kuyruk.py` aşamalar arasında yalnız `beklenti_kontrol.py`'yi çağırır, o da kurala özgü metrikle eşli fark hesaplayamaz |
| `birim_test.py` | Ta oran/kanal, Tb eşli batch (A = B bayt-aynı, maske hariç), Tc anchor (duman + CPU mekanizma, negatif kontrol), Td soyulmuş/soyulmamış (egit.py soyulmamışta DURUR), Te doğrulayıcıda dropout yok, Tf eğitim başı model = taban değerlendirmesi, Tg duman metrics/kosum_ayar |
| `beklenti_kuru_test.py` | `kuyruk/uret_k4_h04_beklenti.py` + gerçek kapı betikleriyle 14 senaryo (sahte koşum, geçici kök) + `beklenti_ozel.py` eski/yeni geriye uyum |
| `duman/` | yerel duman/test çıktıları (pakete girmez) |

`scripts/rakip_kos.py` ve `scripts/rakip_degerlendir.py` **değişmedi** (kartın uygulama notu yeni kol öneriyordu; Colab'da k3-cft-v2 bu
dosyalarla koşarken dokunmamak için sarmalayıcı seçildi, aynı boru hattı). `scripts/beklenti_ozel.py`'ye geriye uyumlu üç kural türü
eklendi: `esli_fark`, `esli_oran`, `seed_aralik` (mevcut beklenti dosyalarında eski/yeni rapor bayt-aynı, `beklenti_kuru_test.py`).

## metrics.json (CFT şeması + H04)
`val_map50_karartma_ort`, `val_map50_paket_ort`, `val_map50_gorulmemis_ort`, `val_tutma_karartma_ort` (tavan a), `egitim_sure_sn`,
`epoch_sure_sn` (rakip_kos ile aynı formül), `son_epoch`, `val_map50_ic_son`/`val_map5095_ic_son` (son epoch iç doğrulayıcı), `en_iyi_epoch`
/ `val_map50_ic` (repo fitness, yalnız tanı), `p_d`, `md_oran_rgb/ir/ikisi/toplam`, `baslangic_agirlik_sha256`, `baslangic_run_id`.

## Nasıl koşulur
Kuyruk (Colab L4; şef/kullanıcı başlatır): `colab/k4_h04.ipynb` → `kuyruk/k4-h04.jsonl` (8 satır). **Önce** k3-cft-v2 bitmeli ve şef
`kuyruk/k4-h04.beklenti.json`'u üretmeli:
```
PYTHONIOENCODING=utf-8 <python> kuyruk/uret_k4_h04_beklenti.py      # k3-cft-v2 3 seed rc=0 değilse DURUR
```
Tek koşum:
```
python varyantlar/h04_cft_ince_ayar/varyant_kos.py --kol A --bolme sahne --seed 0 --epochs 20 --run-dir {RUN_DIR}
```
Yerel duman + testler (GTX 1650, AMP kapalı; enstrüman `H04_DUMAN_DIR`, eğitim tensörlerini değiştirmez):
```
H04_DUMAN_DIR=<WS>/varyantlar/h04_cft_ince_ayar/duman env/.venv/Scripts/python.exe SK/kosum.py --kok <WS> --varyant cft_ft20_md_duman_yerel --seed 0 --gpu-zorunlu --asama 1 -- \
  env/.venv/Scripts/python.exe varyantlar/h04_cft_ince_ayar/varyant_kos.py --kol A --bolme duman --seed 0 --epochs 2 --imgsz 320 --batch 2 --amp kapali \
  --baslangic runs/20261126-143449_cft_duman_yerel_s0/egitim/weights/best.pt --run-dir {RUN_DIR}
(aynısı --kol B, --varyant cft_ft20_duman_yerel)
env/.venv/Scripts/python.exe varyantlar/h04_cft_ince_ayar/birim_test.py --run-a runs/<A> --run-b runs/<B> --taban runs/20261126-143449_cft_duman_yerel_s0/egitim/weights/best.pt
<python> varyantlar/h04_cft_ince_ayar/beklenti_kuru_test.py --eski <eski beklenti_ozel.py>
```
İkincil (repo-fitness `best.pt`) değerlendirmesi yerelde, kuyruk dışında:
`rakip_kos.py --rakip cft --bolme sahne --seed s --sadece-degerlendir runs/<koşum>/egitim/weights/best.pt --run-dir <ayrı klasör>`.

## Beyan edilen küçük farklar
- Eğitimde sıfırlama letterbox/mozaik dolgusunu (114) da sıfırlar; değerlendirmede karartma letterbox'tan önce uygulandığı için dolgu 114 kalır (H01 ile aynı).
- Kartın uygulama notundaki klasör adı `h04_cft_ince_ayar_md/` yerine `h04_cft_ince_ayar/` (iki kol aynı klasörde; orkestratör talimatı).
