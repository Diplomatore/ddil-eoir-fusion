# Kesintili Haberleşmede (DDIL) RGB–Termal Nesne Tespiti: Modalite Bırakma ve Sıfır Dolgu Tuzağı

[English](README.md) | **Türkçe**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_dark.svg">
  <img alt="Sol: ModDrop, YOLOv8n ve CFT'de dört test kümesinde DDIL kayıp ortalamasını tabana göre artırıyor (segment-ayrık +9,0/+8,3, tam test +13,3/+11,4, LLVIP +10,0/+28,4, FLIR +12,5/+13,8 mAP50). Sağ: sıfır dolguda ModDrop geç füzyonun (−3,5) ve BlockDrop'un (−11,5) gerisinde; gerçekçi gizlemede geç füzyonu geçiyor (+4,7), BlockDrop'la eşit." src="assets/hero_light.svg">
</picture>

## Temel bulgular
1. **Eğitimde kameralardan birini rastgele kapatmak, dedektörü bağlantı kopmalarına karşı belirgin biçimde
   dayanıklı kılıyor.** Bu yönteme ModDrop deniyor: eğitim sırasında iki kameradan biri ara ara karartılır, ağ da
   bir kamera gerçekten gittiğinde işini sürdürmeyi öğrenir. Denediğimiz iki dedektörde de (küçük YOLOv8n ve daha
   büyük CFT) işe yaradı; hem ayrılmış M3FD test kümesinde hem de modellerin hiç görmediği iki veri setinde (LLVIP,
   FLIR). Model büyümüyor, yavaşlamıyor.
2. **Kaybı nasıl canlandırdığınız, hangi yöntemin iyi görüneceğini belirliyor.** Dayanıklılık testlerinin çoğu
   görüntünün kaybolan kısımlarını siyahla doldurur. Bu durumda basit bir geç füzyon ve blokları maskeleyen bir
   artırım (BlockDrop) ModDrop'u geçiyor gibi görünür. Aynı boşluklar gerçek bir alıcının yapacağı gibi, komşu
   kareden kopyalanarak ya da gerçek bir H.264 akışı çözülerek doldurulduğunda tablo tersine döner: ModDrop önde ya da
   başa baş. Bunu önce doğrulama kümesinde, sonra test kümesinde ayrı ayrı gördük.
3. **Kazanç gerçek bir kod çözücüden de sağ çıkıyor.** Kısmi kayıpta ModDrop'un üstünlüğünün yaklaşık %58'i, kareler
   gerçek bir H.264 kod çözücüden geçtiğinde de korunuyor. Çıkarımımız şu: bağlantı kaybına dayanıklılığı siyah
   şeritlerle değil, gerçekçi gizlemeyle sınayın.

> `<MAKALE_KÜNYESİ — yazarlar, başlık, dergi, yıl, DOI (kabul sonrası doldurulacak)>`

## Sonuçlar

**ModDrop − taban, DDIL kayıp ortalaması (Δ mAP50, 3 seed ortalaması, 3/3 seed pozitif)**

| Mimari | M3FD test, segment-ayrık (456 kare) | M3FD test, tam (831) | LLVIP | FLIR |
|---|---|---|---|---|
| YOLOv8n orta füzyon | **+9,01** (p ,0012) | +13,34 (Holm p ,0009) | +9,96 (Holm p ,027) | +12,49 (Holm p ,001) |
| CFT | **+8,34** (p ,0043) | +11,38 (Holm p ,0024) | +28,35 (Holm p ,001) | +13,84 (Holm p ,0008) |

Segment-ayrık = eğitimle kayıt segmenti paylaşmayan test kareleri (ön-kayıtlı birincil alt küme; seed-eşli t testi).
Holm p: ön-kayıtlı T1 (M3FD) ve T2 (LLVIP/FLIR) aileleri.

**Paket kaybı: dolgu her karşılaştırmayı nasıl değiştiriyor (M3FD tam test, Δ mAP50)**

| Dolgu | ModDrop − taban | ModDrop − geç füzyon | BlockDrop − ModDrop |
|---|---|---|---|
| sıfır (siyah) | +7,94 | −3,47 | **+11,53** |
| gri | +6,44 | −1,06 | −0,15 |
| önceki satır | +4,09 | +0,28 | −0,03 |
| zamansal kopya | +3,13 | **+4,71** | — |
| gerçek H.264 kodek | +4,63 | — | −1,39 (1 seed) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ladder_dark.svg">
  <img alt="Dolguya göre paket kaybı mAP50: ModDrop sıfır dolguda 4 model içinde 3., önceki satır ve zamansal kopyada 1.; gerçek H.264 kodekte ModDrop 42,2, BlockDrop 40,6 (1 seed), taban 37,6." src="assets/ladder_light.svg">
</picture>

Geç füzyon sütunu ortak tahmin hattından (blok-bootstrap), kodek satırı ayrı bir koşumdan gelir (H.264 QP 23, FFmpeg
gizleme). Tam tablolar: `results/tahlil-K5.md`; çizilen her sayı ve JSON anahtarı: `assets/data/figure_values.csv`.

## Hat

```mermaid
flowchart LR
  A["RGB + termal<br/>kare çifti"] --> B{"DDIL kaybı"}
  B -->|"tam kamera"| C["karartma<br/>(RGB ya da IR)"]
  B -->|"paket / dilim"| D["kayıp dilimler<br/>%30 · %50"]
  D --> E["dolgu<br/>sıfır · gri · önceki satır ·<br/>zamansal kopya · gerçek H.264"]
  C --> F["füzyon dedektörü<br/>YOLOv8n / CFT<br/>± ModDrop"]
  E --> F
  F --> G["mAP50"]
```

## Protokol
- **Önce tekrarla.** Tabanlar, varyantlardan önce literatür değerlerine karşı tekrarlandı (`results/replikasyon.md`).
- **Ön-kayıt.** Her müdahale, koşumdan önce tek değişen etkeni, beklenen etkisi ve öldürme kuralıyla kart olarak yazıldı
  (`hypotheses/H*.md`); reddedilen kartlar saklanır.
- **Kilitli test.** Seçim yalnız val'de; test kümesi K5'te bir kez açıldı (`runs_meta/**/test_kilitli.json`).
- **İstatistik.** 3 seed, seed-eşli testler, blok-bootstrap güven aralıkları, Holm düzeltmesi (`results/analysis/k5_tahlil.json`).
- **Kademeli koşum.** duman → ön-uçuş → tam; her aşama beklenti dosyasına karşı denetlendi (`queues/*.beklenti.json`).

Sınırlılıklar: tek kodek ayarı, n = 3 seed, sentetik paket kaybı, M3FD segment örtüşmesi, CFT replikasyon açığı
(`results/karar.md`).

## Depo yapısı
| Yol | İçerik |
|---|---|
| `scripts/` | veri hazırlama, DDIL/bozulma üreteci (`bozulma.py`), rakip köprüleri, değerlendirici, K5 analizi |
| `variants/` | her hipoteze bir klasör; rakip kodu hiç düzenlenmez |
| `hypotheses/` | ön-kayıtlı hipotez kartları H01–H16 |
| `queues/` | koşum kuyrukları (`*.jsonl`) ve beklenti dosyaları |
| `runs_meta/` | koşum başına meta veri (metrikler, damgalar, ayarlar); tahmin ve ağırlık yok |
| `results/` | sıralama tabloları, tahliller, K5 kararı (`karar.md`) |
| `assets/` | README figürleri ve üreticisi (`assets/scripts/make_figures.py`) |
| `colab/`, `env/`, `tools/` | L4 defterleri, sabitlenmiş ortamlar, koşum sarmalayıcı / kuyruk / denetleyiciler |
| `baselines/`, `data/` | rakip kurulumu ve yamalar; veri manifesti, bölmeler, sızıntı raporları (görüntü yok) |
| `logbook/`, `notes/` | deney günlüğü ve notlar |

Klasör ve belge adları İngilizcedir. Çalışma belgelerinin çoğu ve Python dosya adları Türkçedir. Kayıt dosyaları (koşum damgaları, kuyruklar, sonuç JSON) özgün Türkçe yolları korur; `PATH_MAP.json` bunları güncel adlarla eşler. `PROVENANCE.json` her dosyanın deney çalışma alanındaki özgün SHA-256 değerini ve buradaki değerini listeler; koşum kayıtları bayt bayt aynıdır ya da yalnız yol yer tutucularıyla ayrışır. Denetim: `python tools/verify_provenance.py`.

## Yeniden üretim
1. Ortam: `env/SETUP.md` (Python 3.11, torch 2.5.1+cu121).
2. Rakipler: `bash baselines/fetch.sh`, ağırlıklar `baselines/SETUP.md`'deki gibi.
3. Veri: M3FD, LLVIP, FLIR-aligned resmî kaynaklarından indirilir; `scripts/veri_hazirla.py`, `scripts/ood_hazirla.py`
   ile hazırlanır; `data/data_manifest.md` ile karşılaştırılır.
4. Koşumlar: `python tools/kuyruk.py kos <kuyruk> --kademeli`.
5. Figürler: `python assets/scripts/make_figures.py` (matplotlib; yalnız `results/analysis/k5_tahlil.json` okunur).

## Veri ve lisanslar
Veri setleri yeniden dağıtılmaz ve burada veri seti görüntüsü gösterilmez. M3FD: açık veri lisansı beyanı yok (atıf: Liu
vd., CVPR 2022). LLVIP: ticari olmayan akademik kullanım, atıf zorunlu. FLIR-aligned: kendi koşulları. DAMSDet bölme
listeleri: Apache-2.0. Rakip kodu: CFT ve YOLOv11-RGBT (AGPL-3.0), DAMSDet (Apache-2.0); sabit commit'lerde indirilir.
Kişisel yollar yer tutucularla değiştirildi (`<WS>`, `<DRIVE_KOK>`); bkz. `SANITIZATION_CHANGES.json`. Hiçbir sayı değiştirilmedi.

## İletişim
Kürşat Küçükay (sorumlu yazar), OSTİM Teknik Üniversitesi.
