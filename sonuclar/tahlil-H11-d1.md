# Tahlil — H11 dalga 1 (dolgu duyarlılığı, H05 s0 ↔ H01 s0) ve H05 kararının kapanışı

*deney-tahlilci · 2026-12-08 · Mod 2 (tur tahlili, analiz kartı) · n = 1 (s0), **tanısal***

**Girdiler:** `hipotezler/H11.md` (ön-kayıt kopyası `sonuclar/analiz/H11.onkayit-kopya.md`, mtime 14:21:15 korundu, sha256 `6e6ceb3f…`),
`hipotezler/H05.md` (kopya `sonuclar/analiz/H05.onkayit-kopya.md`, mtime 10:56:00, sha256 `099d260d…`), `hipotezler/ONCELIK.md` (EK H11, K.5, K.6),
`hipotezler/H06.md`, `hipotezler/H08.md`, `kuyruk/k4-h11-d1(.beklenti).json` (14:41, ilk değerlendirmeden önce), `kuyruk/k4-h11-d1-v2(.beklenti).json` (14:57:03),
`sonuclar/beklenti-k4-h11-d1-asama{1,2}.md`, `orkestrasyon_durumu.md` (arıza satırı ~15:00), `sonuclar/analiz/h11_dolgu.json` (bu tahlilde yeniden üretildi, sha256 `e015b9fa…`).

**Koşumlar (hepsi yerel GTX 1650, rc 0):** bayt/eşleme `20261208-144902_h11_bayt_s0` · sıfır referansları `20261208-145331_h11_h05_ref_s0`, `20261208-145450_h11_h01_ref_s0` (k4-h11-d1, aşama 2'de durdu) ·
ek dolgular `20261208-145706_h11_h05_s0`, `20261208-145928_h11_h01_s0` (k4-h11-d1-v2, 2/2). Ağırlıklar: H05 s0 best.pt sha256 `0c2246f4…` (Colab `20261208-100019`), H01 s0 `0da73c93…` (ref ve ek koşumda aynı dosya).

**Ön-kayıt zaman denetimi:** H11.md 14:21:15 < ilk H11 koşumu (birim 14:37:51) ✓ · k4-h11-d1 beklentisi 14:41:05 < ilk değerlendirme ✓ · H05.md 10:56:00 < H05 s0 eğitimi (koşum kimliği `10:00:19` Colab UTC = 13:00 TR; kullanıcı ~12:57'de başlattı) ✓ ·
şefin tavan (a) sapma kararı ve v2 kuyruğu 14:57:03, ilk ek-dolgu koşumu 14:57:06'da başladı. **Sapma, hiçbir gri/önceki-satır sonucu varken verilmedi** ✓.

---

## 1. Ölçüm okuması (val 420, `bozulma_seed` 0, aynı cihaz; mAP50)

| model | dolgu | p30 | p50 | paket_f | D_f (− sıfır) |
|---|---|---|---|---|---|
| H05 s0 | sıfır (yerel ref) | 31.10 | 29.81 | **30.46** | — |
| H05 s0 | gri (128) | 25.22 | 21.39 | **23.30** | **−7.15** |
| H05 s0 | önceki satır | 28.90 | 24.54 | **26.72** | **−3.74** |
| H01 s0 | sıfır (yerel ref) | 23.28 | 21.32 | **22.30** | — |
| H01 s0 | gri (128) | 25.67 | 23.38 | **24.53** | **+2.23** |
| H01 s0 | önceki satır | 28.88 | 25.71 | **27.29** | **+4.99** |

**Birincil çift H05 | H01 (eşli, aynı cihaz):**

| dolgu | Δ p30 | Δ p50 | Δ_f (paket) | R_f = Δ_f / Δ_0 |
|---|---|---|---|---|
| sıfır | +7.82 | +8.49 | **+8.16** | — |
| gri | −0.45 | −1.99 | **−1.22** | **−0.150** |
| önceki satır | +0.02 | −1.17 | **−0.57** | **−0.070** |

Şefin ön okuması (p30 −0.45/+0.02, p50 −1.99/−1.17, sıfırda +7.82/+8.49; H01 p50 21.3 → 23.4/25.7) **sayı sayı doğrulandı**.
D_f(H05) − D_f(H01): gri −9.38, satır −8.73.

**Karar dışı blok-bootstrap** (10 sahne bloğu, 2.000, rng 0; preds düzeyi AP, nokta değerleri COCO'dan biraz farklı: Δ_0 8.40): Δ_0 GA95 [+4.40, +14.31] ·
Δ_G [−3.33, +1.00] · Δ_S [−3.95, +2.35] · R_G [−0.47, +0.13] · R_S [−0.47, +0.27] · P(R_G < 0.3) = 0.998, P(R_S < 0.3) = 0.980, P(R_G ≥ 0.6) = 0, P(R_S ≥ 0.6) = 0.003.
Sahne bloklarının yeniden örneklenmesi etiketi değiştirmiyor. Seed gürültüsünü ölçmez.

## 2. Kırmızı bayrak taraması

| tavan | bulgu | durum |
|---|---|---|
| (a) sıfır ref ↔ kendi metrics.json ≤ 0.01 | H05 p30 0.0012, **p50 0.0184**; H01 0.0011 / 0.0051 | **Tetiklendi → İNCELE kapandı** (aşağıda) |
| (b) bayt-aynılık, `--oztest`, sabitler | 9 ana senaryo × 420 × 2 ölçek: hash farkı 0, bayt farkı 0, sabit değişimi 0, oztest geçti | temiz |
| (c) eşleme | 1.680 ek-senaryo karesi denetlendi (her model), ihlal 0; G pikselleri 128, S kaynak satırı eşit; `tp_tutarsiz` 0 | temiz |
| (d) tutma > 0.95 ya da p50 > temiz + 1 | en yüksek tutma H05 sıfır p50 0.87 | temiz |
| (e) D_f(H05) − D_f(H01) > +2 | −9.38 / −8.73 | temiz |
| (f) D_f(dual) > +5 | dual dalga 2'de | (dalga 1'de yok) |

**Tavan (a) teşhisi.** Kartın kuralı "tavan tutmazsa DUR, İNCELE" uygulandı (k4-h11-d1 aşama 2'de durdu). Şefin teşhisini preds dosyalarından bağımsız olarak tekrarladım
(Colab `sonuclar/_gelen/k4-h05/.../preds_*.json.gz` ↔ yerel ref):

| senaryo | kutu > 0.1 | kutu > 0.25 | > 0.25 kutuların birebir (yuvarlanmış px) ortak oranı | ortak kutularda maks. skor farkı |
|---|---|---|---|---|
| p30 | 5382 / 5382 | 3552 / 3552 | %97.4 | 0.0015 |
| p50 | 5180 / 5180 | 3334 / 3334 | %96.9 | 0.0013 |

Ağırlıklar ve bozulma bayt-aynı, sayımlar birebir. Fark, eşik ≈ 0.01 civarındaki birkaç kutu ile alt-piksel yuvarlamadan geliyor: L4 ↔ GTX 1650 sayısal farkı, **arıza değil**.
Etiketin hesabı zaten yerel, aynı cihazdaki sıfır referansına göre yapılıyor (şef sapma kararı, sonuçlardan önce). 0.018'lik bir fark R'yi < 0.001 oynatır, eşiğe uzaklık ise 0.45.
**Sapma beyanı:** kartın (a) eşiği (0.01, gerekçe "H09'da ≤ 0.0062") bu modelde aşıldı. Eşik gevşetilmedi. Bayrak teşhisle kapandı.
`h11_dolgu.json`'daki `etiket` alanı betik gereği "KIRMIZI BAYRAK — tavan a" yazıyor. Kart etiketi `etiket_kart` alanında.

## 3. H11 etiketi (kart "Karar kuralı", eşikler aynen)

- KORUNDU: R_f ≥ 0.6 ve Δ_f ≥ 2.15 iki dolguda → **hayır** (R −0.15 / −0.07, Δ −1.22 / −0.57).
- ÇÖKTÜ: iki dolguda R_f < 0.3 → **evet** (eşiğe uzaklık 0.45 ve 0.37; "eşiğe < 0.05" notu yok).
- Alt not: DÜZLÜK deseni yok (R_G < 0.6). Beklenmeyen desen yok.

### **H05 | H01: ÇÖKTÜ — n = 1, tanısal**

**Ön-kayıtlı bantlarla karşılaştırma (bantlar kural değil):**

| büyüklük | bant (merkez) | ölçülen | |
|---|---|---|---|
| D_G(H05) | −8 … −1 (−4) | −7.15 | içinde (alt uçta) |
| D_S(H05) | −9 … −2 (−5) | −3.74 | içinde |
| D_G(H01) | −3 … +2 (−0.5) | **+2.23** | **üstünde** |
| D_S(H01) | −4 … +2 (−1) | **+4.99** | **üstünde (+3.0)** |
| R_G | 0.0 … 0.9 (0.45) | **−0.15** | **altında** |
| R_S | −0.1 … 0.8 (0.35) | −0.07 | içinde |
| önsel | P(ÇÖKTÜ) ≈ 0.35 | ÇÖKTÜ | |

Bant dışı kalan iki değer aynı yönü gösteriyor: **H01 gerçekçi dolgularda sıfır dolgudakinden daha iyi.** Bu bir arıza alarmı mı? Bunu §4b'de ölçümle tarttım.

## 4. Tanı metrikleri (p50 odaklı; güven ≥ 0.25, IoU ≥ 0.5, kutu merkezi şerit konumu)

### 4a. Kayıp-şerit / sağlam-şerit nesne duyarlılığı (H05 kartının mekanizma metriği)

| dolgu | H05 kayıp | H01 kayıp | **Δ kayıp** | H05 sağlam | H01 sağlam | **Δ sağlam** | Δkayıp / Δsağlam |
|---|---|---|---|---|---|---|---|
| sıfır p50 | 0.469 | 0.304 | **+0.165** | 0.591 | 0.382 | **+0.209** | **0.79** |
| gri p50 | 0.269 | 0.294 | −0.025 | 0.442 | 0.409 | +0.033 | — |
| satır p50 | 0.319 | 0.345 | −0.026 | 0.523 | 0.537 | −0.014 | — |
| sıfır p30 (ikincil) | 0.551 | 0.284 | +0.267 | 0.567 | 0.439 | +0.127 | 2.1 |

- **Sıfır dolguda bile H05'in mekanizma beklentisi tutmuyor.** Kartın ön-kayıtlı ölçütü p50'de "kayıp-şerit kazancı ≥ 2 × sağlam-şerit kazancı". Ölçülen oran 0.79.
  İki alt kümede kazanç > 0 (RGB-düştü kayıp +0.12 / sağlam +0.15; IR-düştü +0.22 / +0.29). Ama kazancın büyüğü **sağlam** şeritlerde.
  Kartın kuralına göre paket kazancı "yerel geri çekilme" mekanizmasına atfedilmez: **mekanizma doğrulanmadı (n = 1)**.
- Gerçekçi dolgularda H05 − H01 duyarlılık farkı iki şerit türünde de ≈ 0 (|Δ| ≤ 0.033).

### 4b. H01'in "sıfır en sert" deseni: arıza mı, mekanizma mı?

H01'in kendi dolgu tepkisi (p50, düşen modalitenin şeritleri):

| H01 p50 | sıfır | gri | satır |
|---|---|---|---|
| IR-düştü, **sağlam** şerit duyarlılığı | **0.290** | 0.349 | **0.477** |
| IR-düştü, kayıp şerit | 0.187 | 0.201 | 0.286 |
| RGB-düştü, sağlam | 0.446 | 0.451 | 0.578 |
| mAP IR-düştü / RGB-düştü | 22.08 / 21.92 | 25.22 / 22.21 | 29.11 / 23.94 |

- H01'in sıfır dolgudaki kaybının önemli bir kısmı **kayıp şeritlerde değil, düşen modalitenin sağlam şeritlerinde.** IR'nin %50'si sıfırken, IR'si sağlam olan bölgelerdeki
  nesneleri de kaçırıyor (0.29). Gri dolguda 0.35, önceki satırda 0.48. Bu, H05 kartının mekanizma satırındaki öngörüyle tutarlı: H01 tam-kare sıfırdan **küresel** bir
  "modalite öldü" kuralı öğrendi. Kısmi sıfır şeritleri bu kuralı yarı tetikliyor ve modalitenin sağlam kısmı da bastırılıyor. Gri ve önceki satır kuralı tetiklemiyor.
- **H05'in sıfır-dolgu kazancı tam bu boşluğu dolduruyor:** IR-düştü sağlam şeritte H05 0.583, H01 0.290. H05, sıfır bloklarla eğitildiği için "kısmi sıfır = küresel ölüm değil"
  ayrımını öğrenmiş. Ama bu ayrım, sıfır imzasına bağlı bir **H01 kusurunu geri almak**. Gerçekçi dolguda bu kusur zaten ortaya çıkmıyor, bu yüzden H05'in üstünlüğü de kayboluyor.
- **Arıza dışlama (ölçülmüş):** (i) bayt-aynılık ve eşleme temiz (tavan b, c). Dolgu yanlış modaliteye ya da şerit dışına yazılmıyor. (ii) Ek senaryolar devrede: H05 gri'de −7.15 düşüyor.
  Ek senaryo temiz görüntü olsaydı H01 temize (35.3) yaklaşırdı, 25.7'de kalıyor. (iii) Ref ve ek koşumda aynı ağırlık dosyası. (iv) Önceki satır, kayıp şeride sınırdaki **gerçek**
  satırı taşıyor. Şeridi kesen dikey nesnelerin profili uzuyor. H01'in satır dolgusunda kayıp-şerit duyarlılığı da artıyor (IR 0.19 → 0.29). Bu, uzamsal gizlemenin meşru bir
  özelliği, sızıntı değil (gizleme yalnız sağlam komşu satırı kullanıyor).
  **Kalan belirsizlik:** desenin dropout eğitimine mi özgü olduğu, yoksa her model için sıfırın mı en sert dolgu olduğu henüz bilinmiyor.
  Kontrol dalga 2'deki taban dual (sıfır eğitimde hiç görülmedi). Dual'de D_S ≈ 0 çıkarsa desen H01'e özgü, dual'de de D_S ≈ +4…+5 çıkarsa önceki satır genel olarak daha bilgili bir dolgu.
  Dual'de D_f > +5 çıkarsa tavan (f) uygulama hatası araması başlatır.
- Sonuç: bant dışı değerler **mekanizmayla açıklanıyor ve ölçümle destekleniyor.** İNCELE gerekmez, dalga 2'de doğrulanacak.

### 4c. Sahte tespit, tespit sayısı, sınıflar

| p50 | n_tespit H05 / H01 | FPPI H05 / H01 | kayıp-şerit FP H05 / H01 | People H05 − H01 | Car H05 − H01 |
|---|---|---|---|---|---|
| sıfır | 40.060 / 23.438 | 2.34 / 1.11 | 494 / 186 | +12.87 | +18.63 |
| gri | 19.703 / 19.332 | 1.51 / 1.22 | 138 / 149 | −6.74 | +4.24 |
| satır | 22.180 / 27.391 | 1.55 / 1.77 | 216 / 213 | −4.41 | +2.04 |

- Sıfır dolguda H05 ≈ 1.7 kat fazla tespit üretiyor (kayıp şeritte 2.7 kat FP). Kazanç düşük güvenli geri çağırma artışıyla geliyor. Gri ve önceki satırda bu fazlalık kayboluyor.
- Gerçekçi dolguda H05 **People'da geride** (−6.7 / −4.4), Car'da önde (+4.2 / +2.0). Aynı kayıp karelerinde H05'in People AP'si sıfır → gri −18.6 puan düşüyor.
- Kartın "önceki satırda sahte tespit artar" beklentisi H01 için tuttu (FPPI 1.11 → 1.77, tespit +%17), H05 için tutmadı (2.34 → 1.55). Bu artış H01'in mAP artışını engellemedi.
- p30 − p50 (GF tersliği dalga 2'de): H05 1.29 / 3.82 / 4.37, H01 1.96 / 2.29 / 3.17 (sıfır / gri / satır). Gerçekçi dolguda p50 daha sert.

### 4d. Kural-tanınabilirlik sayımı (bayt koşumu, temiz val, 16-satır ızgarası)
RGB ve IR'de tamamen sabit şerit 0/420, 16 satırı özdeş şerit 0/420. Yani **gri ve önceki-satır şeritleri de ilke olarak girdiden kuralla tanınabilir.**
Kartın gereği olarak sınırlılıkta tek cümleyle beyan edilir: "eğitimde görülmemiş, ama kuralla tanınabilir". Bu ÇÖKTÜ okumasını zayıflatmaz, tersine güçlendirir:
H05 tanınabilir ama eğitimde görmediği bir dolguyu kullanamıyor. Öğrendiği şey "bilgisiz bölge" değil, "sıfır".

## 5. H05 kartının kararı (tavan (b) İNCELE'nin kapanışı)

**Önceden yazılmış metinlerin söyledikleri:**
1. H05 tavanları: "(b) Δ̄ paket > +8.0 → KIRMIZI BAYRAK, TUT yok, İNCELE". Aranacaklar: sızıntı, kanal sırası, maske yanlış modalitede, değerlendirme hatası, eğitim kodunun `bozulma.py`'ye dokunması.
2. H05 s0 kapısı: "Devam koşulu (hepsi): … tavan bayrağı (a)–(f) yok … Biri tutmazsa → kuyruk DURUR, kart **ÖLDÜR (n=1, erken durdurma)**". Bu ÖLDÜR (vi).
3. H11 "H05 için önceden yazılmış okuma", **ÇÖKTÜ** dalı: "H05'in paket kazancı **sıfır-imza öğrenmesi**. H05 makalenin ana iddiası olamaz. Makalede **protokol bulgusu** olarak yazılır.
   H08 açılmaz. H06'nın paket yorumu yalnız gerçekçi dolgularla yapılır. GF-blok kolunun gerekçesi zayıflar. Yeni kart adayı (otomatik değil) … **Her dalda:** … H05 s1/s2 her dalda gereklidir."
4. H11, 1 ile 2 arasındaki çelişkiyi açıkça şefe bırakıyor.

**Tahlil:**
- İNCELE'nin amacı tavan aşımının bir **hata** olup olmadığını bulmaktı. Kod ve veri hatası dışlandı: plasebo `md_sayim` dört mod 0.075 ± 0.0004, ikisi birden 0, blok piksel oranı 0.40, tam genişlik bant oranı %0.24.
  Diğer tavanlar temiz: (a) tutma 0.91 / 0.87, (c) IR kar. 21.0, (d) temiz −1.0, (e) DDIL +3.61, (f) p30 − p50 kazanç farkı −0.66.
  Tavan aşımının nedeni H11'de ölçüldü: kazanç **sıfır-dolgu imzasına bağlı.** Gri ve önceki satırda tamamen kayboluyor. Bu bir kod hatası değil, ama gerçek dayanıklılık da değil.
  Yani tavan bayrağı yanlış alarm değildi. "Görülmemiş kadar iyi" sonuç, gerçekten de geçersiz bir ölçüme dayanıyordu. Kırmızı çizginin öngördüğü durum tam olarak bu.
- İNCELE kapanınca kartta kalan tek etiket üreten kural s0 kapısı. Bayrak doğrulandığı için kapı geçilmedi → **ÖLDÜR (vi)**. Önceden yazılmış metinlerin üçü bu okumada **birbiriyle tutarlı**:
  ONCELIK K.5 "ÖLDÜR (vi)" satırı (H06 önce H05-tamamlama ile koşar, H08 koşmaz, H05-tamamlama koşar), H11 ÇÖKTÜ dalı (H08 açılmaz, H05 s1/s2 gerekli) ve H06 kartının dalı.
  "İNCELE / tavan bayrağı" satırının gerekçesi "ebeveyn arızalı olabilir" idi. Teşhis bitti, ebeveyn arızalı değil, ölçümü imzalı. O satır askıda kalan bir teşhis içindi.
- TUT her iki okumada da imkânsız. Sonradan seçim yapılmadı: ÖLDÜR (vi), s0 kapısının metninden çıkıyor.

### **H05: ÖLDÜR (vi) — n = 1, erken durdurma** (tavan (b) bayrağı doğrulandı: sıfır-imza; İNCELE kapandı, H11 ÇÖKTÜ n = 1 tanısal)
*Şef onayı gerekir (H11 kartı çelişkiyi şefe bıraktı). Bu taslak, önceden yazılmış metinlerin üçünün birlikte tutarlı olduğu okumadır.*

- Sayaç kaydı (ONCELIK K.1, K4'ü kapatmaz): mPC Δ +1.59 (sıfır dolgu, **imzalı**). Gerçekçi dolguda paket Δ −1.22 / −0.57. Bu yüzden sayaca "≥ +1.0" diye **sayılmamalı**. Etiket ÖLDÜR olduğu için iyileştirme iddiasına zaten girmiyor.
- Holm ailesi {H05 paket, …}: H05 paket iddiası düştü. Aile üyesi olarak "ret yok" yazılır.

## 6. Bağımlı kartlar (önceden yazılmış dallar → uygulama; yoksa gerekçeli öneri)

| kart | önceden yazılmış dal (ÖLDÜR (vi) + H11 ÇÖKTÜ) | uygulama |
|---|---|---|
| **H05-tamamlama** (s1, s2; ≈ 1.9 L4-sa) | K.5: "koşar". H11: "her dalda gerekli" (protokol cümlesi ≥ 3 seed, ONCELIK K.1) | **Koşar.** H05'in kararı değişmez. Amaç: (i) H11'in n = 3 tekrarı (dalga 3, 0 L4), (ii) H06 ebeveyn hücresi, (iii) MDE_paket(H05) |
| **H06** | K.5 ÖLDÜR (vi): "koşar, önce H05-tamamlama". H06 kartı: aynı. H11 ÇÖKTÜ: "paket yorumu yalnız gerçekçi dolgularla" | **Koşar** (H05-t sonrası). Kural değişmez. Ama aşağıdaki öneriye bakın |
| **H08** | H08 kartı: "H05 ÖLDÜR (vi) → koşmaz". H11 ÇÖKTÜ: "H08 açılmaz" | **Koşmaz.** Makale: "blok-dropout'un genelliği sınanmadı, çünkü YOLOv8n'deki etki sıfır-dolgu imzasıydı" |
| **GF-blok** | K.5: "yalnız H06 TUT olursa". H11: "gerekçesi zayıflar" | **Koşmaz** (H06 TUT olmadıkça) |
| H07, H09, H10, H02-tamamlama | H05'ten bağımsız | değişmez |

**Şefe gerekçeli öneriler (önceden yazılmış kuralları değiştirmez, yalnız öncelik ve ek tanı):**
1. **H06'nın değeri düştü. Sırası öne alınmamalı.** H06'nın sorusu "kapı yerel kayıp sinyaliyle ayrım öğrenir mi?" idi. H11'e göre H05'in eğitimdeki yerel sinyali fiilen bir **sıfır dedektörü** öğretiyor.
   H06'nın kapısı da büyük olasılıkla "sıfır → kapat" öğrenir. Sıfır dolguda ÖĞRENİLDİ ve paket kazancı görülür, gerçekçi dolguda görülmez. Bu, protokol bulgusunun bir tekrarı olur.
   H06 kartının TUT/ÖLDÜR kuralları sıfır dolgulu `val_map50_paket_ort` ile tanımlı. H11 ÇÖKTÜ dalı ise "paket yorumu yalnız gerçekçi dolgularla" diyor.
   Önerim (karar dışı, sonradan eklenen tanı diye beyan edilerek): H06 koşarsa dalga 3'te R_f(H06|H05) ve **mekanizma oranının gri/önceki-satır karşılıkları** ölçülür.
   Makale cümlesi bunlarla kurulur. Bütçe tavanı kalktığı için (kullanıcı, 2026-12-08) koşmasına engel yok. Ama L4 sırasında aşağıdaki yeni karttan sonra gelmesi daha bilgilendirici.
2. **Yeni kart adayı (H11 ÇÖKTÜ dalında önceden yazılmış, otomatik değil): "dolgu-çeşitli blok eğitimi".** Ebeveyn H01. Değişen tek şey: H05'in blok modundaki dolgu rastgele {0, sabit gri, gürültü}.
   Birincil değerlendirme **önceki-satır** dolgusu (eğitimde görülmemiş). Sıfır ve gri ikincil (görülmüş dolgu, dağılım-içi diye etiketlenir). Ad önerisi **H12** (H05b, ekleme tasarımı için ayrılmış).
   Bu kart sorulması gereken asıl soruyu soruyor: "kısmi-kayıp artırımı, imza öğrenmesi engellendiğinde gerçek bir yerel güvenilirlik kuralı öğretir mi?"
   Dikkat (§4d): önceki-satır şeritleri de kuralla tanınabilir (16 özdeş satır). Kart bunu tavan/geçerlilik satırında ele almalı. Tercihen JM tipi dikey enterpolasyon dolgusu ikinci bir görülmemiş dolgu olarak eklenir.
   **O dolgu H11 onayının kapsamı dışında, KULLANICI ONAYI GEREKİR.** Kartı hipotez-tasarimcisi yazar. Maliyet ≈ H05 ile aynı (3.1 L4-sa).
3. **H11 dalga 2 hemen (0 L4, ≈ 50 dk yerel).** Bu artık H05'ten daha kritik. Ana TUT kartı **H01**'in DDIL iddiasının paket ayağını (H01|dual, Δ_0 ≈ +5.6) ve "sıfır dolgu dropout modeli için en sert mi" sorusunu (dual kontrolü, §4b) belirliyor.
   ÇÖKTÜ çıkarsa H11 kartının H01|dual satırına göre H01'in DDIL iddiası karartma üzerinden kurulur.
4. **Tavan (a) önlemi (dalga 2–3 başlamadan, ön-kayıt olarak):** Colab'da eğitilmiş her model için yerel sıfır referansı 0.01'i aşabilir.
   Şefin sapma kararının (R yerel refe göre, Colab değeri yalnız tanı) ve bu tahlildeki preds testinin (kutu > 0.1 sayıları eşit, > 0.25 ortak ≥ %95, maks. skor farkı ≤ 0.005) **koşumlardan önce** kuyruk beklenti dosyasına yazılmasını öneririm.
   Böylece aynı durum her modelde yeniden durdurma yaratmaz ve sapma ön-kayıtlı olur. Eşik 0.01 değişmez, yalnız teşhis prosedürü önceden sabitlenir.

## 7. Makale için cümle önerileri (protokol bulgusu)

**Önceden yazılmış ÇÖKTÜ cümlesi, ölçümle doldurulmuş hâli (n = 1; makaleye ≥ 3 seed ile girer, ONCELIK K.1):**
> "Sıfır dolgulu kayıp simülasyonu yanıltıcı olabilir: sıfır dolgulu bloklarla eğitilen ağ, sıfır dolgulu paket kaybında modalite-dropout'lu ebeveynine göre +8.2 mAP50 kazanıyor,
> ama aynı kayıp şeritleri gri ya da önceki satırla gizlenince kazanç tamamen kayboluyor (−1.2 / −0.6; koruma oranı < %30 eşiğinin altında, −0.15 / −0.07).
> Kısmi-kayıp dayanıklılığını ölçen çalışmalar dolgu duyarlılığını raporlamalı."
> Kapsam: yalnız iki gerçekçi dolgu, eğitim dolgusu değiştirilmedi, val, gizleme uzamsal (zamansal yok). Gri ve önceki-satır şeritleri eğitimde görülmedi ama ilke olarak kuralla tanınabilir.

**Mekanizma cümlesi (sonradan gözlem, karar dışı, dalga 2 dual kontrolüyle doğrulanınca):**
> "Kazanç, tam-kare dropout'la eğitilmiş ebeveynin sıfır şeritlerde düşen modalitenin sağlam bölgelerini de bastırmasını geri almaktan geliyor
> (IR'si sağlam bölgelerde nesne duyarlılığı 0.29 → 0.58). Gerçekçi dolguda ebeveyn bu bastırmayı yapmadığı için (0.35 / 0.48) üstünlük kalmıyor."

**Yan bulgu cümlesi (dalga 2'ye bağlı, şimdilik yazılmaz):** "Sıfır dolgu, tam-kare dropout'la eğitilmiş model için gerçekçi gizlemeden daha sert bir sınav: H01 gri / önceki satırda +2.2 / +5.0 daha iyi."
Dual de aynı deseni gösterirse cümle "sıfır dolgu kısmi kaybı abartıyor" diye genelleşir. Göstermezse "dropout'lu modellerde sıfır dolgu ölçümü kendi kusurunu da ölçüyor" diye kalır.

## 8. Sonraki adımlar ve bütçe görüşü
- **Yerel, 0 L4, hemen:** H11 dalga 2 (H01 s1/s2, dual, RGB/IR-only, GF, H02 s0). Öncesinde öneri 4 (tavan (a) prosedürü) beklenti dosyasına yazılır.
- **L4:** sıra kuralı ONCELIK'te. H05-tamamlama (1.9) K.5 gereği koşar. Ardından H11 dalga 3 (H05 s1/s2, yerel) ile protokol bulgusu n = 3'e çıkar.
  Önerim: L4 sırasında H12 (dolgu-çeşitli blok eğitimi; kullanıcı onayı gereken dolgu eklenirse onaydan sonra), sonra H06. Takas kararı şefte.
- Durma kuralı keşif kartlarına uygulanmıyor (kullanıcı 2026-12-08). H05 sayaçta "ÖLDÜR, mPC imzalı" diye kaydedilir.
- **K5 notu:** H11'in dört ek senaryosu K5 finalistlerinde testte bir kez koşulur (kart). H01 finalistse paket satırı üç dolguyla raporlanır.

## 9. Öğrenilen (başarısız denemeler tablosu)
"Sıfır dolgulu bloklarla kısmi-kayıp artırımı (H05), sıfır dolgulu paket kaybında +8.2 kazandırdı ve önceden yazılmış 'görülmemiş kadar iyi' tavanını aştı.
Dolgu duyarlılığı testi (H11) kazancın sıfır-dolgu imzasına bağlı olduğunu gösterdi: gri ve önceki-satır gizlemede kazanç −1.2 / −0.6 (n = 1).
Kazanç kayıp şeritlerden çok, ebeveynin sıfır şeritlerde düşen modalitenin sağlam bölgelerini bastırmasını geri almaktan geliyordu. Kart ÖLDÜR (vi). Bulgu protokol katkısına dönüştü."

## 10. Arıza tablosu önerisi
Günlüğe tek satır eklendi: k4-h11-d1 aşama 2 tavan (a). Kök neden donanım sayısal farkı. Geçersiz koşum yok (refler v2'de kullanıldı).
H05 tavan (b) için ayrı satır: kod/veri hatası yok, kök neden sıfır-dolgu imzası (protokol), H05 s0 koşumu **geçerli ölçüm, geçersiz iddia**.

## 11. Tekrar üretim
```
PY=env/.venv/Scripts/python.exe   # PYTHONIOENCODING=utf-8
$PY scripts/analiz/h11_dolgu.py ozet --dalga 1          # → sonuclar/analiz/h11_dolgu.json (etiket_kart: "ÇÖKTÜ — n = 1, tanısal"; etiket: tavan a bayrağı, §2)
# tavan (a) preds testi: sonuclar/_gelen/k4-h05/runs/20261208-100019_yolov8_dual_md_dilim_s0/degerlendirme/preds_paket_kaybi_p{30,50}.json.gz
#   ↔ runs/20261208-145331_h11_h05_ref_s0/degerlendirme/ aynı adlar; alan "tespitler" = [image_id, cat, score, x, y, w, h]
```
