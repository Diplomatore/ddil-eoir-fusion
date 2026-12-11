# H15 — gerçek kodek (H.264 dilim kaybı + FFmpeg hata gizlemesi)

**Ebeveynden farkı (tek cümle):** sabit ağırlıklı ebeveyn modellerde (yeniden eğitim yok) paket kaybı görüntüsü sıfır yazılarak değil, aynı kayıp dilim kümesi (bozulma.py RNG'si) ile libx264 tüm-intra kodlama → dilim NAL'lerinin silinmesi → FFmpeg'in kendi gizlemesiyle çözülerek üretilir.

Kart: `hypotheses/H15.md` · kod: `scripts/analysis/h15_codec.py` · araç kaydı: `env/ffmpeg.md`, `env/ffmpeg.json` · kuyruk: `queues/k4-h15.jsonl` + `queues/k4-h15.beklenti.json` (`kuyruk_uret.py` üretir; üzerine yazmaz).

## Koşturma (Python = `env/.venv/Scripts/python.exe`, `PYTHONUTF8=1`)
| Adım | Komut |
|---|---|
| Araç kaydı (aşama 0) | `h15_codec.py arac` |
| Önbellek (aşama 1, CPU) | `h15_codec.py hazirla --boru yolo\|cft [--z-secim Z-a] [--run-dir]` → `data/kodek_onbellek/<boru>/` |
| Öz-test (aşama 1, CPU) | `h15_codec.py oztest --boru yolo\|cft [--n-gorsel 6] [--run-dir]` → `results/analysis/h15_goruntu_<boru>.json` |
| Aşama 1 kapısı | `h15_codec.py dogrula --boru yolo --run-dir {RUN_DIR}` |
| Model (GPU) | `h15_codec.py degerlendir --model <h11 anahtarı, ör. h01_s0> --senaryolar kodek_temiz,kodek_p30_U,… --run-dir {RUN_DIR}` |
| Kâhin (GPU) | `h15_codec.py kahin --seed <s> --kol K0\|Kp --run-dir {RUN_DIR}` |
| Özet (CPU) | `h15_codec.py ozet [--bootstrap 2000 --rng 0]` → `results/analysis/h15_codec.json` |
| Testler | `variants/h15_codec/birim_test.py` (41 denetim), `ozet_kuru_test.py` (14) |
| Kuyruk | şef: `SK/kuyruk.py --kok WS kos k4-h15-v2 --kademeli` (aşama 1 → 2 → 3) |

Val dışı duman (kod yolu, val'e bakmadan): `hazirla --boru yolo --bolum-dir variants/h13_oracle_mask/duman_h16 --n 12 --cikti <tmp>` ve `degerlendir/kahin --onbellek <tmp> --bolum-dir <alt küme> --cihaz cpu`.

## Uygulama notları / karttan sapmalar (kayıt)
- **Ortak betik değişmedi.** Kart `rakip_degerlendir.py`'ye `--kodek-onbellek` eklenmesini söylüyordu; bunun yerine H11/H13 deseniyle süreç-içi sarmalama (`kodek_kur`: `bozulma.EK_SENARYOLAR`'a yalnız bellekte ad ekleme, `RD.boz` ve `BZ.ek_esleme_denetle` sarmalama) kullanıldı. `bozulma.py`, `rakip_degerlendir.py`, `h11_padding.py`, `h13_kahin_dolgu.py` bayt-aynı (birim testi 8/8b/8c; `h14_asama0.py bayt` 60 karede ana 9 + H11 4 ek senaryo bayt-aynı).
- Kart `scripts/kodek.py` adını öneriyordu; kod `scripts/analysis/h15_codec.py` içinde (görev tanımı).
- Önbellekte yalnız düşen modalitenin kayıplı PNG'si tutulur; düşmeyen modalite = kodek-temiz, kS = kodek-temiz + kayıp şeritlere 0 (anında, RNG'den).
- Kâhin: H13'ün (c) maske-hash ve (d) denetimleri `H13.DOLGU_SEN` / `DOLGULAR` üzerinden döner; kodek dolguları bu sözlüklere yalnız süreç belleğinde eklenir (dosya değişmez). Böylece maske hash'i U/Z/kS arasında karşılaştırılır.
- Değerlendirme anı eşleme denetimi: kartın (c) ± 4 ölçüsü aşama 1 görüntü kapısında AYNEN uygulanır (`h15_bayrak_c`). Model koşumunda yapısal denetim ± 16 satır (bir MB satırı, deblok kaskadının üst sınırı) dışını sınar; ± 4 sonucu bilgi sayacı (`h15_c_dis4_bilgi`).
- Kol Z: val 420'de karar ağacı **Z-a** (FFmpeg varsayılanı zamansal pay 0.573 ≥ 0.5). CFT önbelleği aynı seçimle (`--z-secim Z-a`) üretilir, kendi ağacı kayda geçer.
- Etkin I-kare QP ≈ 20 (x264 CQP ip_ratio 1.40; kart komutu AYNEN). Lisans GPL-3.0+ (yapı `--enable-version3`).

## (c)/(e) İNCELE — KAPANDI (şef kararı 2026-12-09, model değerlendirmesi görülmeden) → kuyruk `k4-h15-v2`
v2 ölçütü: (c) deblok KAPALI çözümde kayıp satırlar dışı bit-eşit + deblok AÇIK ana çözümde ± 16 dışı bit-eşit; (e) pay_f ≤ pay_S + 0.15 VE dokulu pay ≤ 0.30 (f ∈ U, Z). Kapı: `h15_ana` (v2), `h15_bayrak_c_dis16`, `h15_bayrak_e_v2`; kart-AYNEN `h15_bayrak_c` / `h15_bayrak_e` bilgi. v2 dosyaları `kuyruk_uret_v2.py` ile (k4-h15.jsonl'in bayt kopyası + v2 beklentisi). `k4-h15` (v1) koşulmaz.

Teşhis kaydı (aşama 1, YOLO):
- **(c) ± 4 (kart AYNEN):** 840 kayıplı karenin 684'ünde kayıp satırların ± 4 dışı kodek-temizle bit-eşit değil; fark ≤ 3 gri düzey, kayıp satırdan −3/+7 satır. `-skip_loop_filter all` ile 0 ihlal → H.264 döngü-içi deblok kaskadı (kayıp MB'nin altındaki sağlam MB'nin kenar filtresi değişir), sızıntı ya da eşleme hatası değil. Yapısal (c) denetimleri 0.
- **(e) sızıntı (kart AYNEN, eşik 0.30):** U p30 0.312 (p50 0.271), Z p30/p50 0.389/0.363. Sızıntı yapamayan dolgularda aynı ölçü: S 0.281/0.241, G 0.016; dokulu bölgede U 0.186/0.160 → düz bölge etkisi. Bit akışında kayıp dilimler yok (alınan haritadan türetilir; gizleme sayısı = kayıp MB sayısı).
