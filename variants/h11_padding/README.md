# H11 — paket kaybında dolgu duyarlılığı (yerel, 0 L4)

**Ebeveynden farkı (tek cümle):** Yeniden eğitim yok. Sabit ağırlıklar, val'de `paket_kaybi_p30/p50`'nin kayıp şeritleri sıfır yerine
**gri 128** ya da **önceki sağlam satırın kopyası** ile doldurularak yeniden değerlendirilir. Düşen modalite, şerit kümesi ve şerit dışı
pikseller sıfır-dolgulu ana senaryoyla bayt-aynıdır. Kart: `hypotheses/H11.md` (protokol eki kullanıcı onaylı, 2026-12-08).

## Kod değişiklikleri (bizim kodumuz; rakip koduna dokunulmadı)
| dosya | değişiklik |
|---|---|
| `scripts/bozulma.py` | `EK_SURUM`, `EK_SENARYOLAR` (4 ad), `GRI_DOLGU = 128`, `_serit_kaybi(..., dolgu="sifir")` (varsayılan yol aynı), `_serit_dolgu`, `_boz_ek` (ana senaryonun `_rng`'si, aynı çekiliş sırası), `boz()` ek adları kabul eder, `ek_esleme_denetle` (tavan (c)), `--oztest` genişledi (ana testler aynen), `--ornek --ek`. `SENARYOLAR/BOZULMALAR/SENARYO_KODU/DDIL_ALT/FOTO_ALT/PARAM/SURUM/ozet_metrikleri` DEĞİŞMEDİ |
| `scripts/rakip_degerlendir.py` | seçmeli `--ek-senaryolar hepsi\|liste` (sona eklenir). `--senaryolar` ek adları da kabul eder. `hepsi` = 9 ana senaryo (değişmedi). Ek senaryo koşunca `eval_ozet.json` → `bozulma_ek_surum`. Bayraksız çıktı bayt-aynı (birim T4) |
| `backup/` | yamadan önceki `bozulma_onceki.py` (sha256 `1ea6258a…`, Colab paketlerindeki sürüm) ve `rakip_degerlendir_onceki.py` (`33bdee3f…`). `SHA256.txt` |

## Dosyalar
| dosya | ne |
|---|---|
| `scripts/analysis/h11_bayt_ayni.py` | tavan (b)+(c): eski↔yeni `bozulma.py`, 420 val × YOLO/CFT girdi ölçeği × 9 ana senaryo bayt-aynı (senaryo başına toplu sha256), sabitler, öz-test, 4 ek senaryo eşleme, kural-tanınabilirlik sayımı |
| `scripts/analysis/h11_padding.py` | `degerlendir --model <anahtar> --kume sifir\|ek` (H09 deseni: ortak değerlendirici aynı süreçte, yalnız gözlem yamaları; düşen-modalite kırılımı, kayıp/sağlam şerit nesne duyarlılığı, kayıp şeritte FP, eşleme denetimi) · `ozet --dalga N` → `results/analysis/h11_padding.json` (D_f, Δ_f, R_f, etiketler, tavan (a)–(f), GF ∪+NMS/WBF, karar dışı blok-bootstrap) |
| `modeller.py` | model kaydı (kart 'Ebeveyn' satırı). Dalga 3 (H05 s1/s2, H02 s1/s2, H06) koşumları gelince buraya eklenir |
| `agirlik_kopyala.py` | Drive → `runs/<id>/egitim/weights/<eval_ozet'teki ad>`, üzerine yazmaz, sha256 → `agirliklar.json`. Dalga 1–2 kopyalandı (13 YOLO). Dalga 4 (9 CFT, 3.7 GB) kuyruğun 1. aşaması |
| `birim_test.py` | T1–T6 (öz-test, eşleme/bayt denetiminin bozuk sürümleri yakalaması, değerlendirici geriye uyum: sahte uyarlayıcıyla eski↔yeni eval_ozet + 9 preds bayt-aynı, yardımcılar, model kaydı) |
| `beklenti_uret.py` | `queues/k4-h11-d{1,2,4}.beklenti.json` ön-kayıt üreticisi (dosya ya da koşum varsa DURUR) |
| `beklenti_kuru_test.py` | 12 sahte senaryo, geçici kök (gerçek `runs/`, `results/`'a yazmaz): ARA/KORUNDU/ÇÖKTÜ/DÜZLÜK + tavan (a)–(e) + plasebo + eksik denetim |

## Koşumlar
| adım | koşum | durum |
|---|---|---|
| birim testi T1–T6 | `runs/20261208-143751_h11_birim_s0`, son hâl `runs/20261208-144731_h11_birim_s0` (bozulma.py satır sonu yedekteki gibi LF'ye döndürüldü; sha256 `5866d01f…`) | BİTTİ rc=0, 6/6 (ikisi de) |
| duman (m3fd_duman/**train**, val'e bakılmaz): H01 ek, H02 sıfır (ek modül yolu), CFT (yerel duman ağırlığı) | `runs/20261208-144136_h11_duman_yerel_ek_s0`, `…144226_h11_duman_yerel_h02_sifir_s0`, `…144340_h11_duman_yerel_cft_s0` | BİTTİ rc=0 (eşleme ihlali 0, tp tutarsız 0). Başarısız damgalar: `…144126_…_ek_s0` rc=97 (kosum uv-Python'la başlatıldı, torch yok), `…144244_…_cft_s0` rc=1 (göreli `--agirlik` yolu hatası, düzeltildi) |
| beklenti kuru testi | `beklenti_kuru_test.py` | 12/12 beklendiği gibi |
| **Dalga 1** | `queues/k4-h11-d1.jsonl` (5 satır: a1 `h11_bayt` CPU · a2 `h11_h05_ref`, `h11_h01_ref` · a3 `h11_h05`, `h11_h01`) | şef başlatır, ≈ 12–15 dk |
| Dalga 2 | `queues/k4-h11-d2.jsonl` (24 satır: a2 12 sıfır referansı · a3 12 ek). ÖNKOŞUL: d1 a1 geçti | şef başlatır, ≈ 40–45 dk |
| Dalga 4 | `queues/k4-h11-d4.jsonl` (19 satır: a1 ağırlık kopyası · a2 9 CFT sıfır · a3 9 CFT ek) | isteğe bağlı, ≈ 2–2.5 sa + Drive indirme |
| Dalga 3 (H05 s1/s2) | `queues/k4-h11-h05t.jsonl` (5 satır: a1 `h11_agirlik_h05t` ağırlık kopyası `--dalga 3` · a2 `h11_h05_ref` s1, s2 · a3 `h11_h05` s1, s2). ÖNKOŞUL: Colab `k4-h05b` sonuç zip'i açılmış → `h05t_hazirla.py` (modeller.py dalga 3 + `k4-h11-h05t.beklenti.json` ön-kaydı; kuru test `--kuru <kök>`). H01 s1/s2 eşleri d2-v3'te. Özet `ozet --dalga 3` | şef başlatır, ≈ 15–20 dk |

Kuyruk adları şef isteğiyle `k4-h11-d<N>` (kart uygulama notundaki tek `k4-h11` yerine dalga başına).

## Nasıl koşulur
```
# kuyruk (şef): kosum.py torch'u GPU denetimi için içe aktarır → kuyruk.py'yi env/.venv Python'uyla başlatın (uv Python'da torch yok → rc 97)
env/.venv/Scripts/python.exe SK/kuyruk.py --kok WS kos k4-h11-d1 --kademeli --paralel 1
# son aşama bilgi kuralları (kuyruk son aşamadan sonra kapı koşmaz)
env/.venv/Scripts/python.exe SK/beklenti_kontrol.py --kok WS --kuyruk k4-h11-d1 --asama 3
env/.venv/Scripts/python.exe scripts/beklenti_ozel.py --kok WS --beklenti queues/k4-h11-d1.beklenti.json --kuyruklar k4-h11-d1 --asama 3
# etiketler + tavanlar (tahlil girdisi) → results/analysis/h11_padding.json   (dalga kümülatif: --dalga 2 → d1+d2)
env/.venv/Scripts/python.exe scripts/analysis/h11_padding.py ozet --dalga 1
# testler
env/.venv/Scripts/python.exe variants/h11_padding/birim_test.py
env/.venv/Scripts/python.exe variants/h11_padding/beklenti_kuru_test.py
```

## Uygulama ayrıntıları (kartın bıraktığı boşluklar)
- Tavan (a) referansı modelin kendi Colab `metrics.json`'ı. Sıfır ve ek senaryolar ayrı koşumlar (`h11_<model>_ref` → kapı (a) → `h11_<model>`). Ek koşum, aynı cihazdaki sıfır koşumunu bulup `h11_D__{gri,satir}` yazar.
- Ağırlık = koşumun `eval_ozet.json` `agirlik` dosyası. H04 kolları **last.pt** (kendi metrics.json'larını üreten dosya, H04 README), CFT taban ve YOLO'lar best.pt.
- Mekanizma metriği: GT kutu merkezinin model-girdi ölçeğindeki y'si düşen modalitenin kayıp 16-satır şeridindeyse "kayıp", değilse "sağlam". Eşleme `fp_say` ile aynı (güven ≥ 0.25, IoU ≥ 0.5). Sayaç `fp_say` ile karede karede denetlenir (`h11_tp_tutarsiz`).
- Kural-tanınabilirlik sayımı YOLO girdi ölçeğinde (ek senaryolar o ölçekte uygulanır). 20 karelik dumanda temiz val'de sabit/özdeş-satırlı şerit 0/600 (RGB ve IR). G şeritlerinin hepsi sabit, S şeritlerinin hepsi 16 satırı özdeş. Yani iki gerçekçi dolgu da ilke olarak kuralla tanınabilir (kart 'Yan etkiler': sınırlılıkta tek cümle). Tam sayım d1 a1'de.
- GF: `gec_fuzyon.gf_nms` / `gf_wbf` parametreleri değişmeden, `h11_rgb*` / `h11_ir*` koşumlarının preds'lerinden (özet aşamasında, CPU).
