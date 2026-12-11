# Kesintili Haberleşmede (DDIL) RGB–Termal Nesne Tespiti: Modalite Bırakma ve Sıfır Dolgu Tuzağı

[English](README.md) | **Türkçe**

Bu depo, aşağıdaki çalışmanın kodunu, ön-kayıtlı hipotez kartlarını, koşum kuyruklarını, koşum meta
verilerini ve dondurulmuş sonuç dosyalarını içerir. Veri, model ağırlıkları ve rakiplerin kodu depoda **yoktur**.

> `<MAKALE_KÜNYESİ — yazarlar, başlık, dergi, yıl, DOI (kabul sonrası doldurulacak)>`

## Özet
RGB ve termal (IR) kamerayı birleştiren füzyon dedektörleri genellikle eksiksiz kare çiftleriyle eğitilip
ölçülür. DDIL (engellenmiş, bozulmuş, kesintili, sınırlı) bağlantılarda ise bir akış tamamen kaybolabilir ya
da eksik dilimlerle gelebilir. Bu çalışma iki soruyu sorar: füzyon dedektörü böyle bağlantılar için nasıl
eğitilmeli ve ölçülürken kayıp nasıl canlandırılmalı?

- **Bulgu 1: modalite bırakma işe yarıyor.** Eğitimde bir kamerayı rastgele kapatmak (ModDrop), iki mimaride
  (çift akış YOLOv8n orta füzyon ve CFT) DDIL kayıp ortalamasını tabana göre artırır: segment-ayrık M3FD test
  alt kümesinde **+9,0 / +8,3 mAP50** (tam test +13,3 / +11,4; Holm düzeltmeli p = ,0009 / ,0024). Kazanç iki
  veri-dışı kümede (LLVIP, FLIR) 4/4 karşılaştırmada korunur, gerçek H.264 dilim kaybında yaklaşık %58'i kalır.
  Parametre ve gecikme değişmez.
- **Bulgu 2: sıfır dolgu yanıltıyor.** Kaybolan bölgeler siyah (sıfır) piksellerle doldurulduğunda eğitimsiz
  geç füzyon önde, blok bırakma artırımı ise en iyi görünür. Gerçekçi gizlemede (zamansal kopya, gerçek kod
  çözücü) sıralama tersine döner: ModDrop geç füzyonu geçer ya da eşitler. Sıralama hatası val ve testte ayrı
  ayrı tekrarlandı.

Kapsam: katkı yeni bir mimari değil; doğrulanmış bir eğitim reçetesi ve bir değerlendirme protokolüdür.
Sınırlılıklar: tek kodek ayarı (QP 23, FFmpeg gizleme), n = 3 seed, sentetik paket kaybı, M3FD segment
örtüşmesi ve CFT replikasyon açığı (bkz. `sonuclar/karar.md`).

## Deney protokolü
- **Önce tekrarla, sonra geç.** Tabanlar, varyantlardan önce literatür değerlerine karşı tekrarlandı
  (`sonuclar/replikasyon.md`, `rakip/TESHIS-kalib-2026-12-06.md`).
- **Ön-kayıt.** Her müdahale koşumdan önce hipotez kartı olarak yazıldı (`hipotezler/H*.md`): değişen tek
  etken, mekanizma, beklenen yön ve büyüklük, öldürme kuralı. Reddedilen hipotezler de saklanır.
- **Kilitli test.** Tüm seçim yalnız val üzerinde yapıldı. Test kümesi K5'te açık bir kilitle bir kez açıldı
  (`DDIL_TEST_KILIDI=ACIK`; sonuçlar `runs_meta/**/test_kilitli.json`).
- **Seed ve istatistik.** ≥3 seed, seed-eşli karşılaştırma, blok-bootstrap güven aralıkları, ön-kayıtlı aile
  için Holm düzeltmesi (`sonuclar/tahlil-K5.md`, `sonuclar/analiz/k5_tahlil.json`).
- **Kademeli koşum.** Her kuyruk duman → ön-uçuş → tam sırasıyla koştu; koşumdan önce yazılan beklenti dosyası
  her aşamadan sonra otomatik denetlendi (`kuyruk/*.beklenti.json`, `tools/beklenti_kontrol.py`).

## Depo yapısı
| Yol | İçerik |
|---|---|
| `scripts/` | veri hazırlama, DDIL/bozulma üreteci (`bozulma.py`, `BOZULMA.md`), rakip köprüleri, değerlendirici, K5 analizi |
| `varyantlar/` | varyantlar (her hipoteze bir klasör); rakip kodu hiç düzenlenmez |
| `hipotezler/` | ön-kayıtlı hipotez kartları H01–H16, budama ve öncelik notları |
| `kuyruk/` | koşum kuyrukları (`*.jsonl`) ve beklenti dosyaları (`*.beklenti.json`) |
| `runs_meta/` | koşum başına meta veri (metrics.json, damgalar, ayarlar); tahminler ve ağırlıklar hariç |
| `sonuclar/` | sıralama tabloları, tur tahlilleri, K5 kararı (`karar.md`), figürlerin kaynak verisi |
| `colab/` | NVIDIA L4 üzerinde kullanılan Colab defterleri ve paket hazırlayıcı |
| `rakip/` | rakip kurulum notları, uyumluluk yamaları (`YAMALAR.md`), indirme betiği (`getir.sh`) |
| `data/` | veri manifesti, bölmeler, bütünlük/sızıntı raporları (görüntü yok) |
| `env/` | sürümü sabitlenmiş ortamlar (`requirements*.lock`, ölçülen donanım) |
| `tools/` | kalp atışlı koşum sarmalayıcı, kuyruk çalıştırıcı, beklenti denetleyici, sıralama tablosu, replikasyon kapısı |
| `gunluk/`, `notlar/`, `orkestrasyon_durumu.md` | deney günlüğü, literatür çıpası, kronolojik çalışma günlüğü |

## Yeniden üretim
1. Ortam: `env/KURULUM.md` (Python 3.11, torch 2.5.1+cu121; Colab L4 kilit dosyaları `env/` altında).
2. Rakipler: `bash rakip/getir.sh`, ardından ağırlıklar `rakip/KURULUM.md`'deki gibi.
3. Veri: M3FD, LLVIP ve FLIR-aligned resmî kaynaklarından indirilip `scripts/veri_hazirla.py` ve
   `scripts/ood_hazirla.py` ile hazırlanır; `data/data_manifest.md` ile karşılaştırılır.
4. Koşumlar: `kuyruk/` altındaki kuyruklar `python tools/kuyruk.py kos <kuyruk> --kademeli` ile çalıştırılır.

## Veri ve lisanslar
Veri setleri yeniden dağıtılmaz. M3FD: açık veri lisansı beyanı yok (atıf: Liu vd., CVPR 2022). LLVIP: ticari
olmayan akademik kullanım, atıf zorunlu. FLIR-aligned: kendi koşulları geçerli. DAMSDet bölme listeleri:
Apache-2.0. Rakip kodu: CFT ve YOLOv11-RGBT (AGPL-3.0), DAMSDet (Apache-2.0); sabit commit'lerde indirilir.

Kişisel mutlak yollar `<WS>` (depo kökü) ve `<DRIVE_KOK>` gibi yer tutucularla değiştirildi; değişen dosyalar
ve önceki/sonraki SHA-256 değerleri `HIJYEN_DEGISIKLIKLERI.json`'da listelidir. Hiçbir sayı değiştirilmedi.

## İletişim
Kürşat Küçükay (sorumlu yazar), OSTİM Teknik Üniversitesi.
