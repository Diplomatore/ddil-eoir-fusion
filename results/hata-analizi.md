# K3.5 Hata Analizi — rakip YOLOv8n (dual orta-füzyon / RGB-only / IR-only), sahne/val

*deney-tahlilci, Mod 1 · 2026-12-07 · 9 koşum (k3-yolo-v3, 3 kol × seed {0,1,2}, 100 ep, cache=False, close_mosaic=0) · val = 420 kare / 10 segment / 4.452 nesne.
**Test kümesine dokunulmadı.** Kırılım betiği `scripts/analysis/hata_kirilim.py`. K5'te kazanan için `--kosum-deseni` ile aynı betik koşar ("önce/sonra").
Ham çıktılar `results/hata-kirilim.csv` (2.045 satır, uzun biçim) ve `results/analysis/kirilim_ozet.json`.
İHLAL teşhisi ayrı belgede: `results/teshis-sahne-val-2026-12-07.md`.*

**Sayı kaynağı kuralı:** başlık sayıları `metrics.json`'dan alındı (pycocotools, tam tespit listesi). Alt küme kırılımları `preds_*.json.gz`'den yeniden hesaplandı.
Bu dosyalarda güven ≥ 0.01 kesimi var, bu yüzden temizde 0.3–0.5, karartmada en çok 1.5 puan düşük çıkıyor. Kesim bütün kollarda aynı olduğu için kollar arası karşılaştırma geçerli.
"±" her yerde 3 seed'in std'si (ddof=1).

## 0. Özet kutusu

| | |
|---|---|
| Temiz | dual **32.67 ± 0.52** · IR **31.83 ± 0.89** · RGB **25.88 ± 1.75**. Dual − IR = +0.84 (eşli p = 0.40), dual − RGB = +6.79 (eşli p = 0.035) |
| En büyük hata boşluğu | **Tek modalite kaybolunca dual model, ayakta kalan modalitenin kendi tek-modalite modelinden çok daha kötü.** IR karartma: dual 9.11 vs RGB-only 25.88 (**−16.8**). RGB karartma: dual 19.53 vs IR-only 31.83 (**−12.3**). Paket kaybı p50'de dual 13.39, IR-only'nin 18.11'inin **altında** |
| DDIL'e en özgü boşluk | **Kısmi (dilim) kayıp.** Aynı karelerde: IR'si %50 dilim kaybetmiş karelerde dual 13.9, RGB-only 30.2. RGB'si kayıplı karelerde dual 13.5, IR-only 29.2. Fark **≈16 puan** |
| Ucuz güçlü rakip uyarısı | Eğitimsiz **geç-füzyon** (RGB-only ∪ IR-only + NMS) temizde dual'e eşit (32.2 vs 32.3), karartmada çok üstün (IR karartma 25.4 vs 7.6; RGB karartma 31.4 vs 18.8) → K4'te zorunlu rakip kolu |
| Temiz füzyon tavanı | Görüntü başına modalite-seçim kâhini (GT kullanan üst sınır) 32.4. Temizde güvenilirlik ağırlıklandırmasının **kazanç payı yok** (TriNetra temiz +0.2 ile tutarlı, cipa §6) |
| Füzyona özgü olmayan zayıflıklar | Çift-modalite gürültü/bulanıklıkta çöküş (dual 2.52 / 8.14). Nadir sınıf ve küçük nesne (Lamp 1.66, val'de kör). Sahne genellemesi (train420 77.9 vs val 32.7) |
| Kalibrasyon / maliyet | D-ECE ≈ 0.06 (sorun yok). Dual 4.36 M parametre, 11.9 ms; tek-modalite 3.01 M, 8.9 ms (L4, batch 1). Dual eğitim 1,49× yavaş (30.7 vs 20.8 s/epoch), tepe bellek 4.40 GB |

## 1. Sınıf kırılımı (temiz, metrics.json)

| sınıf | val nesne | RGB | IR | dual | dual − en iyi tek |
|---|---|---|---|---|---|
| People | 2.427 | 35.53 ± 2.54 | 56.39 ± 7.71 | **63.41 ± 0.92** | +7.0 (IR) |
| Car | 1.827 | 69.41 ± 0.83 | 73.03 ± 1.04 | **76.88 ± 0.67** | +3.9 (IR) |
| Bus | 38 | 18.35 ± 2.14 | **23.78 ± 2.82** | 19.73 ± 1.11 | **−4.1** |
| Motorcycle | 38 | 8.31 ± 4.32 | 13.12 ± 0.72 | **15.99 ± 1.19** | +2.9 |
| Lamp | 85 | **3.29 ± 1.05** | 0.82 ± 1.28 | 1.66 ± 1.05 | −1.6 (gürültü tabanı) |
| Truck | 37 | 20.40 ± 5.38 | **23.87 ± 0.78** | 18.33 ± 4.58 | **−5.5** |

- Füzyon kazancı **yaygın sınıflarda pozitif** (People +7.0, Car +3.9), **nadir büyük-araç sınıflarında negatif** (Bus −4.1, Truck −5.5).
  6 sınıfın ortalaması bu iki etkinin toplamı olarak +0.8 çıkıyor. "Füzyon kazancı yok" demek **yanlış okuma olur**. Doğru okuma: kazanç yaygın sınıflarda var, nadir sınıflarda bedel var.
  Nadir sınıf bedeli için hipotez (kanıtlanmadı): dual'in daha geniş omurgası (4.36 M) az örnekle daha kötü genelliyor. Bus/Truck AP'leri n = 37–38 nesneyle ölçülüyor.
- **Hata ayrışımı (TIDE benzeri, güven ≥ 0.25, IoU ≥ 0.5; dual 3 seed ortalaması):**

| sınıf | TP | sınıf karışıklığı | konum (IoU 0.1–0.5) | kaçırma | FP: çift / yanlış sınıf / konum / arka plan |
|---|---|---|---|---|---|
| People | %63,1 | %0,1 | **%24,5** | %12,3 | 190 / 6 / 447 / 108 |
| Car | %74,1 | %0,2 | %11,0 | %14,7 | 50 / 37 / 209 / 225 |
| Bus | %19,3 | %21,1 (→ Car) | %0 | %59,6 | 2 / 2 / 0 / 7 |
| Motorcycle | %13,2 | %12,3 | %0 | **%74,6** | 0 / 1 / 0 / 3 |
| Lamp | %1,2 | %0 | %0,8 | **%98,0** | 0 / 0 / 0 / 36 |
| Truck | %15,3 | **%52,3 (→ Car)** | %1,8 | %30,6 | 1 / 3 / 2 / 2 |

  RGB-only People'ın **%58,8'ini kaçırıyor** (IR %24,4, dual %12,3). People'daki ana kazanç IR'den geliyor.
- **IoU duyarlılığı** (`results/analysis/iou_duyarlilik.json`): dual People AP@0.3 ≈ 78.7, @0.5 ≈ 62.9, @0.7 ≈ 33.3.
  People'da ~16 puan konum/etiket-kuralı payı var. Kaynakları: B05 kalabalığı (1.618 kişi / 41 kare), sürücülerin yalnız gövde-üstü kutularla etiketlenmesi (B10), gevşek GT kutuları.
  Bu pay füzyona özgü değil.

## 2. Nesne boyutu (COCO alanı, özgün piksel; preds düzeyi)

| kol | küçük (<32²) | orta | büyük (>96²) |
|---|---|---|---|
| RGB | 10.7 ± 0.9 | 35.3 ± 6.4 | 60.4 ± 6.2 |
| IR | 13.8 ± 2.3 | 46.9 ± 0.6 | 64.9 ± 2.9 |
| dual | **16.9 ± 1.5** | 46.8 ± 2.6 | 63.6 ± 8.4 |

Küçük nesnede dual iki tek modaliteyi de geçiyor (Car küçük 49.7 vs 41.6/40.1; People küçük 46.5 vs 19.0/36.4).
Val ile train arasında **boyut kayması** var (teşhis §3.2). Lamp val'de 2,4× küçük. Motorcycle val'de %66 büyük, train'de %4,5. Bus val'de %11 büyük, train'de %56.

## 3. Segment (blok), gündüz/gece, çözünürlük
- Blok tablosu teşhis §3.1'de. Dual'in blok-AP aralığı 0.8 (B10) ile 100 (B01) arasında. Kolay bloklar (B01, B02) ve zor bloklar (B07 19.1, B10 0.8) mAP'i belirliyor.
- Gündüz/gece (RGB gri ortalama < 50 = gece; val'de 44 kare, hepsi B02): gece dual 79.8 / IR 76.1 / RGB 48.5, gündüz 29.5 / 28.8 / 24.5.
  IR'nin üstünlüğü gündüzde de sürüyor (People gündüz: IR 53.9, RGB 34.5).
- 400×280 kareler (B04, 23 kare, yalnız People): RGB 69.3 > dual 55.4 > IR 51.1. Düşük çözünürlüklü IR'de dual RGB'yi tam kullanamıyor (n küçük, dual std 6.2).

## 4. Bozulma kırılımı (metrics.json, 3 seed)

| senaryo | RGB-only | IR-only | dual | dual tutma | dual − ayakta kalanın tek modeli / en iyi tek |
|---|---|---|---|---|---|
| temiz | 25.88 ± 1.75 | 31.83 ± 0.89 | 32.67 ± 0.52 | 1.00 | +0.8 |
| RGB karartma | 0 | 31.83 | 19.53 ± 1.20 | 0.60 | **−12.3** (IR-only) |
| IR karartma | 25.88 | 0 | **9.11 ± 0.33** | **0.28** | **−16.8** (RGB-only) |
| paket kaybı p30 | 13.41 ± 1.87 | 19.51 ± 0.79 | 18.59 ± 1.42 | 0.57 | −0.9 (IR-only) |
| paket kaybı p50 | 12.53 ± 1.73 | 18.11 ± 0.29 | 13.39 ± 1.21 | 0.41 | **−4.7** (IR-only) |
| gürültü σ=0.18 (iki modalite) | 4.73 ± 1.26 | 0.13 ± 0.11 | 2.52 ± 0.19 | **0.08** | −2.2 (RGB) |
| bulanıklık σ=3 (iki modalite) | 4.51 ± 0.68 | 8.52 ± 2.24 | 8.14 ± 0.92 | 0.25 | −0.4 |
| sis (yalnız RGB) | 16.89 ± 2.61 | 31.83 | 29.02 ± 1.15 | 0.89 | **−2.8** (IR-only) |
| IR kontrast kaybı (yalnız IR) | 25.88 | 13.30 ± 2.24 | 21.98 ± 1.27 | 0.67 | **−3.9** (RGB-only) |
| **mPC (8 bozulma ort.)** | 12.98 ± 0.99 | **15.40 ± 0.87** | 15.28 ± 0.39 | rPC 0.47 | −0.1 |

- **Dual'in bozulma ortalaması IR-only'den iyi değil** (15.28 vs 15.40). Füzyon, tasarım amacı olan dayanıklılığı sağlamıyor.
- **Asimetri:** dual IR'ye çok daha bağımlı. IR kaybında tutma 0.28, RGB kaybında 0.60. IR karartmada People 2.5'e çöküyor (RGB-only 34.5), Car 35.5'e (RGB-only 69.0) (preds düzeyi).
- **Paket kaybında düşen modaliteye göre** (`bozulma.py` RNG'si birebir yeniden üretildi; preds düzeyi; parantezde aynı karelerin temiz değeri):

| senaryo · düşen | kare | RGB-only | IR-only | dual |
|---|---|---|---|---|
| p30 · RGB dilimleri | ~%50 | 3.9 (28.5) | 33.6 (33.6) | 21.5 ± 1.8 (33.2) |
| p30 · IR dilimleri | ~%50 | 23.5 (23.5) | 8.1 (31.3) | 15.5 ± 0.6 (32.2) |
| p50 · RGB dilimleri | ~%50 | 1.0 (22.3) | 29.2 (29.2) | **13.5 ± 1.7** (29.1) |
| p50 · IR dilimleri | ~%50 | 30.2 (30.2) | 3.7 (35.6) | **13.9 ± 1.1** (37.1) |

  Dilim kaybı tek-modalite modelini de çökertiyor (bir modalitenin %50 dilim kaybı ≈ karartma). Dual ise "sağlam modaliteye yaslanma" davranışı göstermiyor:
  p50'de iki yönde de ≈14'te kalıyor. Aynı karelerde ayakta kalan modalitenin tek modeli 29–30 alıyor.
- **Geç-füzyon ve kâhin** (eğitimsiz, mevcut preds'ten; seed eşli RGB s_i + IR s_i; sınıf başına NMS IoU 0.7):

| | temiz | IR karartma | RGB karartma |
|---|---|---|---|
| dual (preds düzeyi) | 32.3 | 7.6 | 18.8 |
| geç-füzyon ∪+NMS | 32.2 (30.4 / 32.6 / 33.5) | **25.4** | **31.4** |
| modalite-seçim kâhini (GT'li üst sınır) | 32.4 | — | — |

  Bedeli: iki ağ 6.01 M parametre (dual 4.36 M), yaklaşık iki ileri geçiş. Bu kol K4'te **mutlaka** raporlanmalı. Aksi hâlde güvenilirlik-ağırlıklı füzyonun kazancı
  "dual ne kadar kırılgan" sorusunu ölçer, "füzyon tasarımı ne kadar iyi" sorusunu değil.

## 5. Kalibrasyon (D-ECE, güven ≥ 0.05, IoU ≥ 0.5)
RGB 0.059 · IR 0.053 · dual 0.062 (3 seed ortalaması). Dual s0 histogramında orta-yüksek güvende **az güven** var (güven 0.48 → isabet 0.58; 0.86 → 0.985).
Aşırı güven yok. Bu bir manipülasyon hedefi değil. Güvenilirlik kapısı model güvenini kullanacaksa, kalibrasyonun bozulmadığı ikincil metrik olarak izlenmeli (M7).

## 6. Seed varyansı, örnekleme gürültüsü, eğri
- Seed std: dual 0.52, IR 0.89, RGB 1.75. RGB en kararsız kol, IR People'da 7.7 (s0 46 vs s1/s2 ≈60). Truck dual 4.58.
- %80 güçle saptanabilir en küçük etki (n=3'e 3): dual temiz 1.6, mPC 1.2, IR karartma 1.0, RGB karartma 3.6, p50 3.7 (teşhis §5.1).
- 1.000 bootstrap, dual − IR eşli fark: görüntü düzeyi SD ≈ 1.1, blok (sahne) düzeyi SD ≈ 2.6. Val'deki küçük farkların sahnelere genellenmesi zayıf. ≳5 puanlık etkiler güvenilir.
- Eğri: val kaybı ep20 → 100 monoton yavaş düşüş. mAP ep50'den sonra yatay. En iyi epoch 50–100 aralığında dağınık (son 10 epoch mAP std ~1). best.pt seçimi val gürültüsüne duyarlı. Bu K4'te de aynı.

## 7. Zayıflıklar → hedefleyen manipülasyon aileleri (`manipulasyon-kutuphanesi.md`)

| # | zayıflık (ölçülen sayı) | hedefleyen aile | DDIL tezine uygunluk | makale değeri |
|---|---|---|---|---|
| **Z1** | **Tek-modalite kaybında zarif bozulmama:** IR karartma 9.11 vs RGB-only 25.88 (−16.8); RGB karartma 19.53 vs IR-only 31.83 (−12.3). Geç-füzyon 25.4 / 31.4 | **A3** (modalite-dropout artırması), **A13** (güvenilirlik yönlendirici / kapı), A8 (geç-füzyon, WBF) | Doğrudan | Yüksek, ama modalite-dropout literatürde yerleşik (FlexibleFusion tutma %87, cipa §6). Bu yüzden Z1 tek başına **güçlü taban**dır, katkı değildir |
| **Z2** | **Kısmi (dilim) kayıp:** p50 dual 13.39 < IR-only 18.11. Düşen modaliteye göre ≈14 vs ayakta kalanın tek modeli 29–30 (**≈16 puan boşluk**) | **A6** (mimari ek: uzamsal/dilim düzeyinde güvenilirlik kapısı), A3 (dilim-kaybı artırması), A13 | **En özgü.** R4 katkı ekseni ("paket kaybı"), TriNetra'da yok | **En yüksek.** Küresel modalite ağırlığı dilim kaybını çözmez (kayıp uzamsal olarak yerel), uzamsal güvenilirlik gerektirir. Ölçülebilir hedef: ≥ ayakta kalanın tek modeli |
| **Z3** | **Asimetrik fotometrik bozulma:** sis dual 29.02 vs IR-only 31.83 (−2.8); IR kontrast 21.98 vs RGB-only 25.88 (−3.9) | A13 / A6 (küresel güvenilirlik ağırlığı: entropi/SNR, V1) | Doğrudan | Orta. Literatür V1 +3…+8 bekliyor. TriNetra yakın (termal tek yönlü). Simetrik iki-yönlü kapı farklılaştırır (R4) |
| Z4 | Çift-modalite fotometrik çöküş: gürültü dual 2.52 (tutma 0.08), bulanıklık 8.14 | A14 / A3 (bozulma artırması) | Dolaylı (füzyona özgü değil) | Düşük. Adil karşılaştırma kolu olarak gerekli (orkestrasyon ilke 4: "aynı bozulma artırmasıyla eğitilmiş rakip") |
| Z5 | Nadir sınıf / küçük nesne / sahne genellemesi: Lamp 1.66, Truck → Car %52, train420 77.9 vs val 32.7 | A4 (ön-eğitim), A5 (sınıf-dengeli kayıp), P2 kafası | Kapsam dışı | Düşük (DDIL tezi değil). A12 (protokol bulgusu) adayı: segment-ayrık val ile segment-paylaşımlı değerlendirme farkı ~45 puan. Val Lamp'ı göremez |

### 7.1 En büyük ve en makaleye değer boşluk
**Z2 + Z1 birlikte:** "Orta-füzyon dedektörü, bir modalite kısmen ya da tamamen kaybolduğunda ayakta kalan modalitenin kendi tek-modalite performansının
12–17 puan altına düşüyor. Eğitimsiz bir geç-füzyon bile bu kaybı önlüyor."
Makaleye değer hedef: **"ayakta kalan modalitenin tek-modalite performansını garanti eden (≥), temizde dual'den kötü olmayan (±1)" uzamsal güvenilirlik-ağırlıklı füzyon.**
Karşılaştırma şu güçlü kollara karşı yapılmalı: (i) modalite-dropout eğitimli dual, (ii) geç-füzyon ∪+NMS (ve WBF), (iii) aynı bozulma artırmasıyla eğitilmiş dual.

### 7.2 K4 hipotez kartı hammaddesi (öneri; kart yazımı hipotez-üreticide)
| kart taslağı | ebeveyn | beklenti (ölçülmüş tabana göre) | "görülmemiş kadar iyi" (cipa §6 tavan) | öldürme |
|---|---|---|---|---|
| H-α modalite-dropout eğitimi (p_d 0.3–0.5) | dual | IR karartma 9.1 → ≥ 18. RGB karartma 19.5 → ≥ 27. Temiz ±1.6 | IR karartma > 27.9 (RGB-only + 2); RGB karartma > 33.8 (IR-only + 2) | Karartma ortalamasında < +5 |
| H-β dilim-kaybı artırması + uzamsal güvenilirlik kapısı | H-α | p50 13.4 → ≥ 18.1 (IR-only düzeyi; aynı karelerde tavan 29–30). p30 ≥ 19.5. Temiz ±1.6 | p50 tutma > 0.95 | H-α'ya göre p50'de < +3.7 (MDE) ya da geç-füzyonun altında |
| H-γ simetrik küresel güvenilirlik ağırlığı (entropi/SNR) | H-α | sis 29.0 → ≥ 31.8. IR kontrast 22.0 → ≥ 25.9. Temiz ±1 | V1'in sabit füzyona kazancı > +20 | İki senaryoda da < MDE (3.5 / 3.9) |

Bütçe: kart başına dual × 3 seed ≈ 2,8 L4-sa (eğitim 0,87 + değerlendirme 0,07 sa / koşum). CFT sonrası kalan ≈ 9–12,7 sa ile **3–4 kart** sığar.
Geç-füzyon kolu eğitimsiz (yerel, ≈0 L4).

## 8. Bütçe ve sonraki adım görüşü
- Hata kütlesi DDIL senaryolarında. Temizde güvenilirlik ağırlıklandırmasının kazanç payı yok (kâhin 32.4 ≈ dual 32.3). K4'ün birincil metriği R6'daki bozulma ortalaması
  (ya da DDIL alt ortalaması) olmalı, temiz mAP ikincil ve "bedel yok" denetimi.
- Val bu metrikler için yeterli (teşhis §5). Nadir sınıflarda kör. Lamp ve Truck değişimleri kararlarda kullanılmamalı.
- **Önce:** k3-cft beklenti dosyası (aşama 3 val aralığı) başlatmadan önce düzeltilmeli (teşhis §0, §5.3).

## 9. Tekrar üretim
`scripts/analysis/` altında: `alt_kume_kur.py` (train420), `kos_ezber.sh` (yerel değerlendirmeler), `hata_kirilim.py` (bu belgenin bütün tabloları),
`blok_kalib_ve_gorsel.py` (blok × kalib v2, görseller), `iou_duyarlilik.py`. Komutlar teşhis belgesi §8'de.
K5 "önce/sonra" için: `hata_kirilim.py --kosum-deseni '<kazanan regex>' --kuyruk <kuyruk> --cikti results/k5`.
