# K4 Öncelik Sıralaması — Tur 1 (H01 → H02 ∥ H03) · Tur 2 güncellemesi (L4: H02 → H04 → H03)

*hipotez-tasarimcisi · 2026-12-07 · Girdiler: sonuclar/hata-analizi.md (§4, §7, §8), sonuclar/teshis-sahne-val-2026-12-07.md (§5),
orkestrasyon_durumu.md "Açık kapı kararları" (2026-12-07), notlar/literatur-cipa.md §6–7, konu.md, rakip/KURULUM.md (P1–P14),
scripts/bozulma.py ve BOZULMA.md, sonuclar/leaderboard.md, runs/20261206-*_yolov8_dual_s{0,1,2}/metrics.json.
Test kümesine bakılmadı. Hiçbir koşum başlatılmadı. Bu dosya SIRALAMA.md işlevini görüyor (adı orkestratör isteğine göre ONCELIK.md).*

## EK — 2026-12-08 (H05 s0 tavan aşımı + tahlil-H09b yan bulgusundan sonra): **H11** dolgu duyarlılığı (yerel, 0 L4) · H05 İNCELE testi

*hipotez-tasarimcisi · 2026-12-08 · Girdiler: `sonuclar/tahlil-H09b.md` §4d, §5; H05 s0 `metrics.json` (`20261208-100019`); `scripts/bozulma.py`; `gec_fuzyon_tabani.json`.
Tetik: **KULLANICI ONAYI 2026-12-08** (protokol eki: p30/p50 için gri ve önceki-satır dolgusu, sıfır dolgu ana senaryo, eğitim değişmez). Bu blok yalnız eklendi. Aşağıdaki bloklar değiştirilmedi.
**Körlük:** H05 s0 sonucu (paket +8.15, tavan (b) aşıldı) kart yazılmadan önce görüldü ve H11'de beyan edildi. Hiçbir modelde gri/önceki-satır değerlendirmesi yok. Test kümesine bakılmadı. Koşum başlatılmadı.*

| sıra | kart | sorduğu soru | V | P(bilgi veren \| koşar) | P(koşar) | L4-sa | skor | bağımlılık | onay |
|---|---|---|---|---|---|---|---|---|---|
| **yerel, hemen (H05 s1/s2'den önce)** | **H11** dolgu duyarlılığı | Paket kazançları (H05 +8.15, H01, GF p50 tersliği) sıfır-şerit imzasına mı bağlı? | 4 | 0.80 | 1.0 | **0** (YOLO ≈ 1.5 sa, CFT ile ≈ 4–6 sa yerel) | ∞ | H05 s0 best.pt indirmesi | **ALINDI** (protokol eki) |

**Neden hemen ve neden önce:** H05'in kararının okunuşu buna bağlı (KORUNDU → gerçek dayanıklılık, iddia gerçekçi-dolgu Δ'sıyla. ÇÖKTÜ → sıfır-imza öğrenmesi, protokol bulgusu, H08 açılmaz. ARA → İNCELE).
Dalga 1 = **H05 s0 ↔ H01 s0** (≈ 15 dk). Dalga 2 = H01 s1/s2, taban dual, RGB/IR-only, GF, H02 s0 (≈ 50 dk). Dalga 3 = H05 s1/s2, H02 s1/s2, H06 (gelince). Dalga 4 = CFT kolları (isteğe bağlı, gece).
**Bağımlılık notları:** (1) H05 s1/s2 **her dalda** gerekli (protokol cümlesi de ≥ 3 seed ister). Bu yüzden H11 dalga 1, H05-tamamlamayı bekletmemeli, yalnız yorumunu belirler.
(2) H05 kartında tavan (b) için iki okuma var ("İNCELE" ve s0 kapısı "ÖLDÜR (vi)"). H11 bunu çözmez, karar şefte. (3) H06'nın paket yorumu H11 etiketine bağlı (ÇÖKTÜ ise yalnız gerçekçi dolgularla).
(4) K5: dört ek senaryo finalistlerin tamamında testte bir kez koşulur. Finalist seçiminde kullanılmaz.
**Öldürülen kartlara referans:** H02 öldü (paket −4.1, oran 0.988). H09b'nin yan bulgusu (sıfır-şerit 0/420, kâhin girdiden türetilebilir) bu kartın gerekçesi. Sayaca ve Holm ailesine girmez.

## EK — 2026-12-08 (H09 s0 tahlilinden sonra): **H09b** (yerel analiz kartı) · **H06 ek tanı (karar dışı)**

*hipotez-tasarimcisi · 2026-12-08 · Girdiler: `sonuclar/tahlil-H09.md` (§4b, §4c, §5 madde 2, §6), `sonuclar/analiz/h09_kapi_mudahale.json`, `h09_wbar.json`, H09 ve H06 kartları.
Tetik: KULLANICI KARARI 2026-12-08 (bütçe sınırı yok, keşif öncelikli; bu blok onay gerektirmiyor). Bu blok yalnız eklendi. Aşağıdaki bloklar değiştirilmedi.
H06'nın hiçbir sonucu yok (koşmadı). H09b'nin hiçbir koşulu yapılmadı. Test kümesine bakılmadı. Koşum başlatılmadı.*

### E.1 H09b — sıralamadaki yeri

| sıra | kart | sorduğu soru | V | P(bilgi veren \| koşar) | P(koşar) | L4-sa | skor | bağımlılık | onay |
|---|---|---|---|---|---|---|---|---|---|
| yerel, hemen | **H09b** C5/C6 ayrıştırma + H01 kâhin-0 | Tam karartmada kapı ölüyü mü bastırıyor, ayakta kalanı mı yükseltiyor? H02'nin kâhin-0 kazancı (+7.27) H02'ye mi özgü? | 3 | 0.85 | 1.0 | **0** (yerel ≈ 15 dk) | ∞ (L4'süz) | yok (s0). s1/s2 H02-tamamlamadan sonra | — |

**Neden hemen:** L4 kuyruğunu etkilemiyor. Sonucu H06'nın iki ek tanı satırının (E.2) okunuşunu belirliyor, bu yüzden H06 tahlilinden önce bitmesi yararlı.
H06'nın beklentileri, eşikleri ve kararı H09b'den etkilenmez. H09b sayaca ve Holm ailesine girmez.
**Öldürülen kartlara referans:** H02 öldü (paket −4.1, oran 0.988). H09 s0 bu ölümün kısa yol açıklamasını doğrulamadı (HİÇBİRİ, n = 1, G_kar 2.76 < 3.0).
H09b, H09'un iki sınanmamış okumasını (tahlil-H09 §4b, §4c) tek değişkenle ayırıyor. H09'un etiketi ve kuralları değişmez.

### E.2 H06 ek tanı (karar dışı)

*Kaynak: tahlil-H09 §6. **H06 kartı (`hipotezler/H06.md`) değişmez**: beklentileri, eşikleri, mekanizma oranı tanımı, ÖĞRENİLDİ/ÖĞRENİLMEDİ ve TUT/ÖLDÜR kuralları aynen geçerli.
Aşağıdaki iki satır H06'nın hiçbir sonucu görülmeden ama H09 s0 sonuçları görüldükten sonra eklendi. Tahlilde ve makalede "**sonradan eklenen tanı, karar dışı**" diye beyan edilir.
Maliyet 0 L4 (yerel, H06 ablasyon (1)–(2) ile aynı koşumda, seed başına ≈ 3 dk ek).*

1. **Ayakta kalan modalite ağırlığının raporu.** H06 kapı haritası (`degerlendirme/kapi_ozet.json` ve ablasyon betiği) okunurken kartın mekanizma oranına ek olarak şunlar raporlanır:
   (a) `paket_kaybi_p50` (ve p30) karelerinde, düşen modalitenin **kayıp** şeritlerine denk gelen hücrelerde **ayakta kalan** modalitenin ortalama w'si ve bunun aynı modalitenin
   sağlam şeritlerdeki ortalama w'sine oranı ("ayakta-yükseltme oranı"; P3, P4, P5 ayrı; RGB-düştü / IR-düştü ayrı; havuz). Şerit maskesi H06 mekanizma oranıyla aynı üreticiden.
   (b) `rgb_karartma` / `ir_karartma`'da ayakta kalanın ortalama w'si ve w̄_temiz'e oranı (H09 `h09_wbar.json` biçimi, H06 best.pt'lerinden, eğitim kümesinden 300 görüntü).
   **Gerekçe:** H09 §4b, tam kayıpta kapının işe yarayan eyleminin ayakta kalanı yükseltmek olabileceğini gösteriyor. Kartın oranı yalnız bastırmayı ölçüyor.
   **Okuma kuralı:** H09b soru (i) **AY** ise (a) birincil *yorum* ölçüsü olarak tahlilde öne alınır. Etiketler yine yalnız kartın tanımıyla verilir. AY değilse betimleyici kalır.
2. **Ablasyon (2) yanına kâhin-0 satırı.** H06 kartının ablasyon (2)'si (kayıp şeritte w_düşen = w̄_kar) aynen koşar. Yanına **w_düşen = 0** satırı eklenir
   (H09 C4 tanımı, aynı betik ve maske, p30/p50). Raporlanır: O0_H06 = p50(kâhin-0) − p50(H06 öğrenilmiş) ve O_H06 = p50(kâhin-w̄_kar) − p50(H06 öğrenilmiş) yan yana,
   ayrıca H06'nın P3 w̄_kar değeri (H02'de P3'te neredeyse bastırma yoktu: IR 0.85, RGB 0.78. Bu yüzden H02'nin w̄_kar kâhini zayıf kaldı: +1.32'ye karşı kâhin-0 +7.27).
   **Okuma kuralı:** H09b soru (ii) **GENEL** ise kâhin-0 satırı yalnız üst sınır olarak yazılır, kapasite kanıtı sayılmaz. **ÖZGÜ** ya da **KISMİ** ise H06 ile H02'nin kâhin-0 değerleri
   kapılı eğitimin aşağı akışa etkisi olarak karşılaştırılabilir (betimleyici, n = H06 seed sayısı).

## TUR 3+ KEŞİF PORTFÖYÜ — 2026-12-08: H06 · H07 · H08 · H09 · H10 (L4 kuyruğu H05'ten sonra)

*hipotez-tasarimcisi · 2026-12-08 · Tetik: **KULLANICI KARARI 2026-12-08 11:05** ("Bütçe artık önemli değil, kendini sınırlama, önemli olan keşif"; orkestrasyon_durumu son blok).
Girdiler: H01/H02/H04/H05 kartları, tahlil-tur1, tahlil-H02, tahlil-H04, hata-analizi §4/§7, literatur-baskin-modalite, literatur-cipa §5–7, orkestrasyon_durumu son blokları,
taban/H01/RGB-only/CFT Kol A `metrics.json` seed değerleri, rakip yaml `yolov8-RGBT-midfusion.yaml`. Ek literatür: 1 WebSearch (ön-eğitim → modalite yanlılığı; H07 kartında).
**Körlük:** H05 uygulanıyor, **hiçbir sonucu görülmedi**. H05'e bağlı her kart için H05'in bütün sonuç dalları önceden yazıldı. Test kümesine bakılmadı. Koşum başlatılmadı.
Bu blok yalnız eklendi. Aşağıdaki tur 3, tur 2 blokları ve §0–§8 değiştirilmedi. Çeliştikleri yerde (sıra, durma kuralı, H06 açılma koşulu) bu blok geçerli.*

### K.0 Özet kutusu

| | |
|---|---|
| Yeni kartlar | **H07** baskınlığın nedensel testi (RGB dalına COCO başlatması; 2×2) · **H06** H05 + uzamsal kapı (kapı × sinyal etkileşimi) · **H09** H02'nin ters paketinin mekanizması (yerel, 0 L4) · **H08** CFT'ye blok-dropout (koşullu: H05 TUT) · **H10** p_d doz–yanıt (duyarlılık) |
| Kart değil, kol | **H02-tamamlama** (H02 s1, s2; H06 etkileşimi ve H09'u n = 3'e çıkarır) · **H05-tamamlama** (yalnız H05 s0'da öldüyse) · **GF-blok** (adil geç-füzyon: tek-modalite modelleri blok artırımıyla; koşullu) |
| L4 kuyruğu (tek L4, sıralı) | k4-h05 (koşuyor) → **H02-tamamlama** → **H07** → [H05-tamamlama] → **H06** → [**H08**] → [**GF-blok**] → **H10** → K5. Köşeli parantez = koşullu. **Yerel (0 L4), hemen:** H09 s0 |
| KULLANICI ONAYI GEREKİR | **H07** (bir kolda dış ön-eğitim ağırlığı: COCO `yolov8n.pt`; kullanıcı kararı 2026-12-07 madde 3'ün alanına değiyor. Taban protokolü, split, metrik, veri değişmiyor). Onay gelmezse kuyrukta atlanır, sıradaki hazır kart koşar. K5'teki **OOD × bozulma** önerisi (K.8 madde 5b) de onay ister. Diğer kartlar onay gerektirmez |
| Toplam L4 | Koşulsuz: H02-t 2.0 + H07 7.9 + H06 3.3 + H10 5.9 = **19.1**. Koşullular: H05-t 1.9, H08 3.5, GF-blok 4.1. Tam plan üst sınırı **≈ 28.6 L4-sa**, beklenen ≈ **22.8**. K5 ekleri ayrı (K.8) |

### K.1 Kurallar: neler değişti, neler AYNEN geçerli

**Aynen geçerli (kullanıcı kararı):** ön-kayıt (kart, ilk koşumdan önce; mtime), tek değişken (her kart ebeveyninden tek fark), test kilidi (test kümesi K5'te bir kez,
finalist listesi testten önce dondurulur), **≥ 3 seed** (bütün kartlar 3 seed; H09'un n'si H02-tamamlamaya bağlı ve öyle etiketleniyor), adil karşılaştırma (GF asimetrisi beyanı,
GF-blok kolu, ön-eğitimli hücrelerin ana tablolara girmemesi), tavan bayrakları, seed-eşli istatistik + blok tutarlılığı / blok-bootstrap (ONCELIK §7).

**Durma kuralı (konu.md: art arda 2 turda mPC Δ < +1.0 → K4 biter, K5'e geçilir) keşif kartlarına UYGULANMAZ.** Gerekçe:
1. **Kuralın amacı bütçe korumaydı.** "İyileşme gelmiyorsa L4'ü K5'e sakla" demekti ve K1'deki Ekonomik bütçe kararıyla birlikte yazıldı. Kullanıcı bütçe sınırını kaldırdı, kuralın dayanağı düştü.
2. **Kural, birincil ölçüsü mPC kazancı olan iyileştirme kartları için tanımlı.** Keşif kartlarının birincil ölçüsü mPC değil: H07'de ΔK (kapanma asimetrisi), H06'da I_kapı ve mekanizma oranı,
   H09'da R_p50/G_kar, H10'da sağlamlık. Bunlara "mPC < +1" uygulamak tanım gereği anlamsız. Bu kartlar ancak "iki yönü de makaleye girer" diye tasarlandı.
3. **Kuralın ikinci işlevi (val'de iyileşme kovalamayı, çatallanan yolları sınırlamak) başka korumalarla karşılanıyor:** bütün kartlar sonuç görülmeden birlikte ön-kayıtlı,
   her kartın etiketleri betikle denetlenebilir. Olumsuz sonuçlar dahil **her kart raporlanır** (başarısız denemeler tablosu). Özet ve Giriş'teki keşif cümleleri için portföy düzeyinde
   **Holm düzeltmesi** var (madde 6). Test kümesi bir kez açılıyor.
4. **Sayaç kaydı sürer:** H05 ve H06'nın TUT/ÖLDÜR etiketleri (iyileştirme etiketi) mPC Δ'larıyla sayaca yazılır ve makalenin "iyileştirme" iddiasının kapsamını belirler.
   Ama sayaç K4'ü kapatmaz. H04, H07, H08, H09, H10 sayaca girmez (genellik, keşif, analiz, duyarlılık).

**Tur sınırı (konu.md "K4 ≤ 4 tur"):** K1'de Ekonomik bütçeyle birlikte konmuş bir bütçe kuralı. Kullanıcının kararıyla birlikte keşif kartları için uygulanmıyor. **Şefe bilgi:**
bu bir yorum, kullanıcı tur sınırını korumak isterse portföy tur 4'e (aşağıda) indirilir ve H08, H10 düşer.

**Tur başına ≤ 3 kart:** kartların hepsi bu turda ve **hiçbir sonuç görülmeden** birlikte ön-kayda alındı (M1 açısından daha güçlü). Koşum turları ayrıldı:
**tur 4** = H06, H07, H09 · **tur 5** = H08, H10 (+ kollar). Tur 5'in kartları tur 4'ün sonucuna göre **değiştirilmez**. Yalnız önceden yazılmış koşullarıyla (H08: H05 TUT) açılır ya da açılmaz.

**s0 kapısı keşif kartlarında yalnız patoloji kapısıdır.** Yükleme, özdeşlik, sayaç, süre ve temiz çöküşü durdurur. **Sonucun yönü durdurmaz.** Gerekçe: H02'nin n = 1 erken
durdurması iyileştirme kararı için doğruydu ama mekanizma iddiasını n = 1'de bıraktı. Keşifte olumsuz yön de hakeme gösterilecek bir bulgu ve ≥ 3 seed ister.
Tek istisna H07'nin **manipülasyon kapısı**: baskınlık hiç kaymazsa nedensel test kurulamaz. O durumda Kol D koşmaz ama Kol N 3 seed'e tamamlanır.

**Portföy düzeyinde çoklu karşılaştırma (Holm):** Özet ve Giriş'te "bulduk" diye geçecek her keşif ya da iyileştirme cümlesi, aile {H05 paket, H06 I_kapı, H07 ΔK, H08 paket}
içinde **Holm düzeltmeli p < 0.05 VE blok-bootstrap %95 GA'nın 0'ı dışlaması** koşulunu ister. Tutmayan sonuç kart etiketini kaybetmez. Yalnız Özet'e değil gövdeye "keşifsel" diye girer.
H09 (eşik kurallı mekanizma tanısı) ve H10 (tabana karşı çok büyük etkinin sağlamlığı) aileye girmez.

### K.2 Önceden yazılmış kurallardan sapma beyanları (hepsi H05'in ve yeni kartların hiçbir sonucu görülmeden)

1. **H06 açılma koşulu değişti.** Tur 3 bloğu ve H05 kartının ablasyon planı (2): "H05 TUT, tur 3 Δ̄(mPC) ≥ +1.0, kalan ≥ 3.2 + 3.0". Yeni koşul: H05'in **İNCELE ya da tavan bayrağı dışındaki
   bütün dallarında** koşar (dallar H06 kartında). Gerekçe: H06'nın keşif sorusu ("kapı, yerel kayıp sinyaliyle ayrım öğrenir mi?") H05'in kendi paket kazancına değil, H05'in eğitim sinyalinin
   var olmasına bağlı. mPC şartı durma kuralıyla birlikte, bütçe şartı kullanıcı kararıyla düştü. Ad (H06) H05 kartındakiyle aynı kaldı.
2. **Durma kuralı ve tur sınırı** (K.1). Tur 3 bloğundaki "H05 büyük olasılıkla K4'ün son iyileştirme kartı" cümlesi bu bloğun koşullarıyla geçersiz.
3. **H02'nin s1/s2'si koşulacak** (H02-tamamlama). H02'nin kararı (**ÖLDÜR, n = 1, erken durdurma**) **değişmez**. Yeni seed'ler yalnız H06'nın etkileşim hücresi ve H09'un tanı modeli olarak kullanılır.
   H02 kartı değiştirilmez.
4. **H03: değişiklik yok, KOŞULMAZ.** Tur 3 bloğundaki dört gerekçeden yalnız (3) bütçe düştü. (1) ayrışma rolünün kaybı ve (2) zayıf beklenti duruyor. H03 portföyde yok.
5. **p_d taraması** (H01 kartı ablasyon planı ve §6: "seçim için kullanılmaz") H10 olarak açıldı. Seçim için kullanılmama kuralı H10 kartında aynen korunuyor.

### K.3 Portföy tablosu ve sıralama

**Bilgi değeri V** (1–5, önceden tanımlı ölçek): 5 = makalenin ana gözlemini nedensel bir bulguya çeviriyor ve literatürde bulunamayan bir soruyu yanıtlıyor; 4 = başarısız bir kartı
mekanizmalı bir bulguya çeviriyor ya da katkı adayı; 3 = bilinen bir hakem itirazını kapatıyor ya da mekanizma tanısı; 2 = duyarlılık. **Skor** = V × P(bilgi veren sonuç | koşar) × P(koşar) / beklenen L4-sa.
"Bilgi veren sonuç" = kartın önceden yazılmış etiketlerinden "BELİRSİZ" ve "İNCELE" dışındakiler (olumsuz etiketler dahil).

| sıra | kart / kol | sorduğu soru | V | P(bilgi veren \| koşar) | P(koşar) | L4-sa (plan; beklenen) | skor | bağımlılık | onay |
|---|---|---|---|---|---|---|---|---|---|
| yerel | **H09** H02 kapı müdahalesi | H02'nin paketi neden ters gitti: kısa yol mu, aktif zarar mı? | 3 | 0.85 | 1.0 | **0** (yerel ≈ 3 sa GTX 1650) | ∞ (L4'süz) | s0 hemen; s1/s2 H02-t'den sonra | — |
| 1 | **H02-tamamlama** (kol) | H06 etkileşimi ve H09 için H02 hücresini n = 3'e çıkarmak | 3 | 0.95 | 1.0 | 2.0; 2.0 | **1.43** | yok (paket 38271381e205 hazır) | — |
| 2 | **H07** baskınlık nedensel testi | Baskınlık tek değişkenle kayınca dropout'un kapanma asimetrisi de kayıyor mu? | **5** | 0.85 | ≈ 0.9 (onay) | 7.9; ≈ 7.5 | 0.51 | yok | **GEREKİR** |
| 3 | **H06** H05 + kapı | Kapı yerel sinyalle ayrım öğreniyor mu? H02'deki zarar sinyale mi bağlıydı? | 4 | 0.80 | ≈ 0.95 | 3.3; ≈ 3.8 (H05-t olasılığıyla) | **0.80** | H05 sonucu (dallar kartta) | — |
| 4 | **H08** CFT + blok | Blok-dropout ikinci mimaride de işliyor mu? | 3 | 0.80 | ≈ 0.40 (H05 TUT) | 3.5; ≈ 1.4 | 0.27 (koşulsuz) / 0.69 (koşarsa) | H05 TUT | — |
| 5 | **GF-blok** (kol) | GF uzmanlarına aynı kısmi-kayıp artırımı verilince paket üstünlükleri sürüyor mu? | 3 | 0.90 | ≈ 0.45 | 4.1; ≈ 1.8 | 0.30 | H05 ya da H06 TUT | — |
| 6 | **H10** doz–yanıt | H01'in sonucu p_d seçimine bağlı mı? | 2 | 0.90 | 1.0 | 5.9; 5.9 | 0.31 | yok | — |

**Neden bu sıra?**
- **H09 hemen ve yerelde:** L4 harcamıyor, H05'in koşumunu beklemiyor. s0 ön sonucu H06'nın yorum çerçevesini (kısa yol) erkenden verir. Kartlar zaten ön-kayıtlı olduğu için hiçbir kartın beklentisi değişmez.
- **H02-tamamlama ilk L4 işi:** skoru en yüksek. Uygulama süresi sıfır (paket hazır, yalnız yeni kuyruk adı `k4-h02-tamam`). L4, H07 ve H06 uygulanırken boş kalmaz. H06'nın
  ana keşif ölçüsü (I_kapı) ve H09'un kesin sonucu buna bağlı.
- **H07, H06'dan önce** (H06'nın skoru daha yüksek olsa da): H06'nın ebeveyni H05. H05 bitince tahlil, MDE_paket(H05) hesabı ve H06 uygulaması (gerekirse H05-tamamlama) zaman alıyor. H07 bağımsız,
  H05 koşarken uygulanabilir. İkisinin sonucu birbirini etkilemiyor. **Takas kuralı (önceden yazıldı):** L4 boşaldığında H07'nin paketi ya da kullanıcı onayı hazır değil ve H06'nınki hazırsa H06 önce koşar.
  Onay hiç gelmezse H07 kuyruktan düşer, makalede iki mimari eşleşmesi korelasyonel olarak kalır (literatur-baskin-modalite §6).
- **H08 ve GF-blok koşullu:** ikisi de yalnız H05 (GF-blok için H05 ya da H06) TUT alırsa anlamlı. Koşmadıklarında sıra kayar.
- **H10 en sonda:** savunma değeri var, keşif değeri düşük, H01'in p_d'si literatürden önceden seçildiği için itiraz zaten kısmen karşılanmış durumda.
- **Öldürülen kartlara referans:** H02 öldü çünkü kapı tam-sıfırlama dropout'uyla kayıp dilimleri ayırt etmedi (oran 0.988) ve paketi −4.1 düşürdü. H06 ve H09 bu ölümün iki ayrı
  açıklamasını (sinyal yokluğu / kısa yol) ayrı ayrı sınıyor. H03 koşulmadı (ayrışma rolü H02 ile düştü). H07, tahlil-H04 ve literatür taramasındaki iki-mimari karışıklığını sınıyor.

### K.4 L4 kuyruğu ve yerel işler (tek L4, paralel yok)

| # | kuyruk | içerik | plan L4-sa | başlama koşulu |
|---|---|---|---|---|
| 0 | k4-h05 | H05 (koşuyor ya da paketleniyor) | 3.1 | — |
| 1 | **k4-h02-tamam** | H02 s1, s2 (100 ep; H02 paketi değişmeden). Beklenti: yalnız patoloji kuralları (rc 0, özdeşlik, `md_sayim`, kapı kancası). H02 kartının s0 kapısı uygulanmaz | 2.0 | H05 kuyruğu bitti |
| 2 | **k4-h07** | N_s0 → manipülasyon kapısı → D_s0 → patoloji kapısı → N_s1, D_s1, N_s2, D_s2 → tanı kolu `yolov8_rgb_coco` s0–s2 | 7.9 (tavan 8.5) | **kullanıcı onayı** + duman birim testleri |
| 3 | k4-h05-tamam | H05 s1, s2 (H05 kararı değişmez) | 1.9 | **yalnız** H05 s0 kapısında öldüyse |
| 4 | **k4-h06** | H06 s0 → patoloji kapısı → s1, s2 | 3.3 (tavan 3.6) | H05 tahlili bitti, MDE_paket(H05) beklenti.json'da, H05 İNCELE/tavan değil |
| 5 | k4-h08 | H08 s0 → patoloji kapısı → s1, s2 | 3.5 (tavan 3.8) | **H05 TUT** |
| 6 | k4-gfblok | `yolov8_rgb_blok` s0–s2, `yolov8_ir_blok` s0–s2 | 4.1 | **H05 ya da H06 TUT** |
| 7 | **k4-h10** | Kol L s0, Kol H s0 → patoloji kapısı → s1, s2 | 5.9 (tavan 6.3) | yok |
| 8 | K5 ekleri | K.8 | — | portföy etiketleri yazıldı, finalist listesi donduruldu |

**Yerel (GTX 1650, 0 L4):** H09 s0 (hemen) → H09 s1/s2 (k4-h02-tamam bitince) → H06 ablasyon (1)–(2) aynı betikle (H06 bitince) → H04 D5 best.pt ikincil satırı (tahlil-H04 §3.4; K5 öncesi zaten açık iş).

### K.5 H05 sonucuna göre önceden yazılmış dallar (H05 sonucu görülmeden)

| H05 sonucu | H06 | H08 | GF-blok | H05-tamamlama |
|---|---|---|---|---|
| **TUT** | koşar (ebeveyn H05) | koşar | koşar | — |
| **ÖLDÜR (i)** paket Δ̄ > 0 ama < MDE | koşar | koşmaz | yalnız H06 TUT olursa | — |
| **ÖLDÜR (i)** paket Δ̄ ≤ 0 | koşar | koşmaz | yalnız H06 TUT olursa | — |
| **ÖLDÜR (iii)** karartma bedeli (H05b dalı) | koşar (ebeveyn H05) | koşmaz (H05b TUT olursa ayrı kart H08b, otomatik değil) | yalnız H06 TUT olursa | — |
| **ÖLDÜR (ii)/(iv)/(v)** | koşar | koşmaz | yalnız H06 TUT olursa | — |
| **ÖLDÜR (vi)** s0 kapısında, n = 1 | koşar, **önce** H05-tamamlama | koşmaz | yalnız H06 TUT olursa | **koşar** (s1, s2) |
| **İNCELE / tavan bayrağı / plasebo başarısız** | **bekler** (ebeveyn arızalı olabilir) | koşmaz | koşmaz | — |

H07, H09, H10 ve H02-tamamlama H05'ten bağımsız, her dalda koşar.

### K.6 Hangi sonuç makaleye hangi cümleyi kazandırır (özet; tam metinler kartların "Sonucun anlamı" tablolarında)

| kart | en güçlü sonuç → cümle | olumsuz sonuç → cümle | makaledeki yeri |
|---|---|---|---|
| **H07** | DESTEKLENDİ: "Aynı dedektörde yalnız RGB dalının başlatması baskınlığı çevirdi. Dropout'un kapanma asimetrisi de onunla birlikte döndü. Onarımın dağılımını sensör türü değil, modelin yaslandığı dal belirliyor." İki-mimari eşleşmesi **nedensel** bir müdahaleyle destekleniyor | ÇÜRÜTÜLDÜ: eşleşmenin nedensel yorumu düşer, gözlem korelasyonel kalır. MANİPÜLASYON BAŞARISIZ: "RGB ön-eğitimi tek başına baskınlığı çevirmiyor" (küçük bir bulgu) | Analiz bölümü + Giriş katkı maddesi (DESTEKLENDİ ise) |
| **H06** | TUT + ÖĞRENİLDİ + SİNYAL-BAĞIMLI: "Uzamsal kapı ancak yerel kayıp sinyaliyle çalışıyor (etkileşim I = …)." → katkı adayı | ÖLDÜR + ÖĞRENİLDİ: "Veri sinyali mimariden önce gelir: kapı, artırımın öğrettiğini tekrarlıyor." ÖĞRENİLMEDİ: "Kapı blok → şerit aktarımı yapmıyor" | Yöntem/analiz; başarısız denemeler |
| **H09** | KY: "Kapı tam kaybı çarpımsal kısa yolla çözüp aşağı akışın dilim kaybına aktarılan dayanıklılığını siliyor." | HİÇBİRİ: H02 satırı "mekanizma açık" kalır | Başarısız denemeler tablosu (H02 satırı) + tartışma |
| **H08** | TUT / GENELLEŞTİ: "Kısmi-kayıp artırımı ikinci mimaride de işliyor." | GENELLEŞMEDİ: Sınırlılıklar ("20 ep ince ayarla yetmedi") | Genellik paragrafı (H04'ün yanında) |
| **GF-blok** | H05/H06, GF-blok'a karşı da GF-EŞİT ya da ÜSTÜ: katkı cümlesi asimetri beyanı olmadan kurulur | GF-blok önde kalırsa: "Aynı artırımı alan geç-füzyon kısmi kayıpta da üstün" (D3 / çıkış B bulgusu) | Ana karşılaştırma tablosu |
| **H10** | SAĞLAM: "Sonuç p_d ∈ [0.15, 0.45]'te korunuyor." | DUYARLI: doz–yanıt ve Pareto, ekte | Ek |

### K.7 Kart değil, kol: tanımlar

- **H02-tamamlama** (`yolov8_dual_kapi` s1, s2): H02 paketi ve argümanları değişmeden. Kapı haritası (`kapi_ozet.json`) dahil. Seed-eşli H01 s1/s2 zaten var.
  Kullanımı: H06'nın I_kapı ve I_oran ölçüleri (n = 3), H09'un kesin etiketleri (n = 3), makalenin başarısız denemeler tablosunda H02 satırının n = 3 değerleri (**karar ÖLDÜR olarak kalır**, satır "n = 1 karar + n = 3 tanı" diye yazılır).
- **H05-tamamlama** (yalnız H05 s0'da öldüyse): H05 s1, s2. H05'in kararı değişmez. Yalnız H06 ebeveyn hücresi.
- **GF-blok (adil GF kolu):** `yolov8_rgb_blok` ve `yolov8_ir_blok`. K3'teki tek-modalite modelleriyle aynı argümanlar (sahne, 100 ep, cache=False, close_mosaic=0, ön-eğitimsiz).
  **Değişen tek şey:** eğitimde her görüntüye bağımsız olarak **0.15** olasılıkla H05'in blok maskesi (c ∈ {32, 48, 64}, rastgele faz, q ~ U(0.2, 0.6)) uygulanır.
  **0.15 neden:** dual'de her modalite görüntülerin 0.15'inde bozuluyor (0.075 tam + 0.075 blok). Tek-modalite modelde tam sıfırlama tanımsız (etiketli ama tamamen siyah görüntü, öğretilecek bir şey yok),
  bu yüzden bütün bozma payı blok moduna verildi. Bu, GF uzmanlarına modalite başına dual'den **daha fazla** kısmi-kayıp örneği verir. Rakibi küçültmeme ilkesine (ONCELIK §2 muhafazakâr kural) uygun.
  GF-blok = ∪+NMS ve WBF, preds düzeyinde, mevcut GF tanımıyla (`gec_fuzyon.py`, parametre değişmeden). **Karşılaştırma kuralı (önceden):** katkı cümlesi GF ve GF-blok'tan **DDIL'de güçlü olanına** karşı kurulur.
  Maliyet 6 × ≈ 0.64 + 0.2 ≈ 4.1 L4-sa. **Öldürme kuralı yok** (kol). Patoloji: temiz(GF-blok uzmanı) ≥ K3 aynı modalite temiz − 3. İkincil bulgu (betimleyici): blok artırımının tek-modalite modelinin kendi paket/p50 değerine etkisi.
  Uygulama: `varyantlar/gf_blok/egit.py` (H05'in blok üreticisi içe aktarılır), `scripts/rakip_kos.py --rakip yolov8_rgb_blok | yolov8_ir_blok`.

### K.8 K5 için öneriler (portföy sonrası; test kilidi: test kümesi bir kez)

1. **Finalist listesi testten önce dondurulur** (`sonuclar/K5-finalistler.md`, val etiketlerine göre, test görülmeden). Listede olmayan bir kol sonradan teste eklenmez.
2. **Test kümesinde tek seferlik değerlendirme** (831 kare + R5 segment-ayrık 456 kare alt kümesi, 9 senaryo, aynı cihaz ve aynı betik): taban dual, RGB-only, IR-only, GF (∪+NMS, WBF), H01;
   H05 ve H06 (TUT ise); **H07'nin dört hücresi + tanı kolu** (etiketi ne olursa olsun: nedensel iddia testte doğrulanmalı, ÇÜRÜTÜLDÜ de testte görülmeli); CFT taban / Kol B / Kol A (tahlil-H04 önerisi);
   H08 ve GF-blok (koşmuşlarsa); H10 iki kolu (ek tablo için). Değerlendirme yerelde (0 L4) ya da Colab'da (≈ 0.14 sa/koşum).
3. **DAMSDet** (R8): yayımlı M3FD ağırlığı, eğitimsiz, yalnız testte, tüm bozulma senaryoları. Önce yerel Paddle denemesi (50 kare), olmazsa Colab (≈ 0.5–1 L4-sa). Val'de kullanılmaz. Checkpoint'in iyimserliği beyan edilir.
4. **5 seed (s3, s4) — önceden yazıldı.** n = 3'teki kart kararları **değişmez**. 5 seed yalnız doğrulama değeri olarak raporlanır, sonradan karar verilmez.
   (i) taban + H01 (ana sonuç; 4 koşum ≈ 3.8 L4-sa), (ii) H07 Kol N + Kol D (DESTEKLENDİ, BELİRSİZ ya da ÇÜRÜTÜLDÜ ise; sıfırdan hücreleri (i)'den; 4 koşum ≈ 3.8), (iii) H05 ya da H06 TUT ise o kart + ebeveyni (≈ 4.0),
   (iv) **isteğe bağlı:** CFT genellik cümlesi Özet'e girecekse CFT taban s3, s4 (≈ 9.0) + Kol A/B s3, s4 (≈ 4.2). Toplam (i)–(iii) ≈ 11.6, (iv) ile ≈ 24.8 L4-sa.
5. **OOD sıfır-atış (LLVIP, FLIR-aligned).** **Kullanıcı adımı bekliyor:** iki veri setinin Drive'a "Kopyasını oluştur" ile `data/raw/` altına alınması (R7; lisans 2026-11-23'te kabul edildi).
   (a) Temiz OOD: finalist listesinin tamamı, sınıf eşlemesi cipa §5 (LLVIP: People → person; FLIR: People → person, Car → car; bicycle GT'leri hem "ignore" hem "çıkarılmış" iki varyantla).
   (b) **İsteğe bağlı, KULLANICI ONAYI GEREKİR** (yeni değerlendirme senaryosu): OOD'de yalnız iki karartma senaryosu (`rgb_karartma`, `ir_karartma`, `bozulma.py` değişmeden). Amaç: H07'nin baskınlık endeksi D'nin
   veri seti değişince korunup korunmadığı (Jiang vd. T1: LLVIP'te dedektörlerin çoğu IR'ye yaslanıyor). Onay yoksa yapılmaz.
6. **Holm ailesi** (K.1) test sonuçlarıyla yeniden hesaplanmaz. Testteki p'ler ayrı raporlanır (val ve test karışmaz).
7. **Açık iş (K5 öncesi):** H04 D5 best.pt ikincil satırı (yerel). GF ve GF-blok satırları test preds'iyle aynı tanımla (ONCELIK §2.5).

### K.9 Değerlendirilip portföye alınmayan adaylar (gerekçeli)

| aday | karar | gerekçe | ne zaman |
|---|---|---|---|
| (a) baskınlık nedensel testi | **alındı → H07** | En yüksek V. Literatürde bulunamayan soru (literatur-baskin-modalite §3 (iii)). İki-mimari karışıklığını tek değişkenle kırıyor. **Tasarım notu:** birincil ölçü mutlak kazanç asimetrisi (A) değil, kapanma asimetrisi (K). A, tavan payı yüzünden iki rakip hipotezde de aynı yöne gidiyor, ayırt etmiyor (H07 kartında sayısal örnek) | — |
| (b) H05 + kapı | **alındı → H06** | H02'nin ölümünü mekanizmalı bir bulguya çeviriyor. H02-tamamlamayla 2×2 etkileşim (kapı × sinyal) n = 3'te kuruluyor | — |
| (c) CFT'ye blok-dropout | **alındı → H08 (koşullu)** | Savunma (genellik). Ebeveyn Kol A seçildi: Kol B (dropout'suz) ebeveyn olsaydı iki şey değişirdi (dropout + blok). Kol A'dan tek fark tam/blok paylaşımı | H05 TUT |
| (d) adil GF | **kol olarak alındı → GF-blok (koşullu)** | Hipotez değil, karşılaştırma kolu. Blok oranı 0.15 (K.7) | H05 ya da H06 TUT |
| (e) H02 ters-paket yerel testi | **alındı → H09** | 0 L4, kesin tanımlı müdahaleler. H02 kartının ablasyon (1)/(3)'ü önceden tanımlıydı. H02-tamamlamayla n = 3 | hemen |
| (f) p_d doz–yanıt | **alındı → H10, en sonda** | **Keşif değil, ayar da değil: duyarlılık.** Eğrinin biçimi Scarf-DETR T6'da kısmen biliniyor (keşif değeri düşük). Seçim için kullanılmıyor (M3). Savunma değeri orta | portföyün sonu |
| H07c: IR dalı COCO (üçüncü baskınlık düzeyi) | koşullu, otomatik değil | Üç D düzeyinde doz–yanıt eğimi. H07 DESTEKLENDİ ya da BELİRSİZ olmadan anlamı zayıf | H07 sonrası, şef |
| CFT sıfırdan + dropout (H04'ün mimari/rejim karışıklığı) | **alınmadı** | 3 × 100 ep ≈ 13.6 L4-sa, savunma değeri (V 3) ama maliyeti en yüksek. Makalede kapsam "ince ayar rejimi" diye zaten dar yazılıyor. H07, karışıklığın ön-eğitim boyutunu YOLOv8n içinde zaten sınıyor | Hakem isterse (revizyon) ya da portföy bitip L4 boşta kalırsa, kullanıcı kararıyla |
| H03 küresel ağırlık | alınmadı | K.2 madde 4 | — |
| Fotometrik bozulma artırımı (Z4) | alınmadı | Füzyona özgü değil (§6). Keşif değeri düşük | — |
| V2 çapraz-modal onarım | alınmadı | Literatürde sayısal sonuç yok, maliyet yüksek. Anlamı H06'ya bağlı (yerel ayrım öğrenilmeden "neyi onaracağını" bilemez) | H06 TUT + ÖĞRENİLDİ ise aday |

### K.10 Bütçe tablosu (L4-sa; sınır yok, planlama için)

| kalem | plan | beklenen | kümülatif (plan) |
|---|---|---|---|
| harcanan (K1–K3, CFT, H01, H04, H02 s0) | — | — | ≈ 40.2 |
| H05 (koşuyor) | 3.1 | ≈ 2.8 | ≈ 43.3 |
| H02-tamamlama | 2.0 | 2.0 | 45.3 |
| H07 | 7.9 | ≈ 7.5 | 53.2 |
| H05-tamamlama (koşullu) | 1.9 | ≈ 0.5 | 55.1 |
| H06 | 3.3 | ≈ 3.2 | 58.4 |
| H08 (koşullu) | 3.5 | ≈ 1.4 | 61.9 |
| GF-blok (koşullu) | 4.1 | ≈ 1.8 | 66.0 |
| H10 | 5.9 | 5.9 | 71.9 |
| **Portföy toplamı** | **28.6** | **≈ 22.8** | |
| K5 ekleri (K.8 madde 4 (i)–(iii); (iv) isteğe bağlı +13.2) | 11.6 | — | 83.5 |

Duvar saati (tek L4, sıralı): portföy ≈ 23–29 saat L4 + Colab oturum açılış/kapanış yükleri. H09 ve bütün tahliller yerelde, L4'ü bekletmez.

---

## TUR 3 GÜNCELLEMESİ — 2026-12-08: H02 öldü → **H05** (dilim-modu dropout); H03 önerisi: KOŞULMAZ

*hipotez-tasarimcisi · 2026-12-08 · Girdiler: orkestrasyon_durumu.md (2026-12-08 11:00, H02 s0), `sonuclar/_gelen/k4-h02/runs/20261208-051836_yolov8_dual_kapi_s0/metrics.json`,
tahlil-tur1 §4–5, tahlil-H04, `runs/20261207-*_yolov8_dual_md_s{0,1,2}/metrics.json`, scripts/bozulma.py. Bu blok yalnız eklendi, aşağıdaki tur 2 bloğu ve §0–§8 değiştirilmedi.
Çeliştikleri yerde (sıra, H03 kuralı) bu blok geçerli. Test kümesine bakılmadı. Koşum başlatılmadı. Kart: `hipotezler/H05.md`.*

**Durum.**
- H01 TUT. H04 TUT (genellik testi, durma sayacına girmez). **H02 ÖLDÜR (n=1, s0 kapısı).** H01 s0'a göre: DDIL −2.12, paket ort. −4.11 (p30 −3.42, p50 −4.80), mPC −1.04, temiz −0.27.
  Mekanizma oranı 0.988 (ön-kayıtlı beklenti < 0.5) → kapı kayıp dilimleri ayırt etmiyor.
- §2.4 rota kuralı tetiklenmedi: en iyi tek-ağ H01 GF-ALTI, ama ρ_DDIL 0.73 ≥ 0.5. Yeni bir kart açılabilir.
- §6'daki "Dilim-kaybı (paket) artırımı" satırının önceden yazılmış koşulu ("H02 ÖLDÜR ve mekanizma metriği kapının kayıp dilimleri ayırt etmediğini gösterirse") **sağlandı** → kart **H05**.
  Orada geçici adı H04'tü, ama H04 adı CFT genellik kartına verildi. §3'teki "dilim artırımı bilerek kullanılmıyor" gerekçesi H02'nin genelleme sorusuna dayanıyordu. H02 öldüğü için o gerekçe düştü.
  H05 yeni bir genelleme sorusu soruyor: **blok geometrisinde eğitim → satır-şeridi geometrisinde değerlendirme**. Eğitim artırımı değerlendirme senaryosuyla birebir aynı değil (H05.md'deki ilgili satır).
- Bütçe: harcanan ≈ 40.2 / 50 → **kalan ≈ 9.8 L4-sa**.

| sıra | kart | durum | hedef metrik | beklenen Δ (merkez; aralık) | P(TUT) | plan (L4-sa) | erken durdurmalı beklenen | skor = Δ × P / maliyet | makale değeri |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **H05** dilim-modu dropout (eşit bütçe, kapısız, ebeveyn H01) | yazıldı; uygulama deney-yürütücüde | paket ort. (H01'e göre); korkuluk DDIL ≥ 0 | paket +2.0 (+0.5…+4.5); DDIL +0.75 (−0.75…+2.5); mPC +0.4 (−0.5…+1.5) | ≈0.40 (P(s0 geçer) ≈ 0.75) | 3.1 (tavan 3.3) | ≈2.8 | **0.26** (paket birimi); DDIL biriminde 0.10 | Yüksek: Z2'ye doğrudan (GF'ye kalan DDIL açığının ≈ 2/3'ü paket kaybında). RGB-T tespitte kısmi-kayıp artırımının yalın ablasyonu ve çapraz-geometri genellemesi literatürde yok (Jiang vd. 2612.01770, Scarf-DETR, Admoab-DETR yalnız tam modalite kaybı) |
| — | **H03** küresel ağırlık | uygulanmadı | mPC (H01'e göre) | +0.5 (0…+1.5) | ≈0.15 | 3.1 | ≈2.0 | 0.02 | Düştü: ayrışma rolü H02 ile öldü (aşağıda) |
| (aday) | H06 = H05 + H02'nin uzamsal kapısı | kart değil | paket (H05'e göre) | — | — | ≈3.2 | — | — | Yalnız koşullu (aşağıda) |

**Neden tur 3'te tek kart (H05)?**
- Hata kütlesi: GF'ye kalan DDIL açığı (−3.46) içinde paket −4.90 (p50 −6.72), karartma −2.03 (tahlil-tur1 §5.2). Karartma H01 ile büyük ölçüde kapandı (ρ 0.87). Kalan en büyük açık Z2'de.
- H02'nin s0 teşhisi (oran 0.988) darboğazın mimari değil **eğitim sinyali** olduğunu düşündürüyor. Bunu en ucuz ve en temiz biçimde sınayan kart H05: mimari aynı, yalnız H01'in sabit bozma bütçesinin yarısı kısmi kayba aktarılıyor.
- Tur başına ≤ 3 kart sınırının altındayız. Başka bir aday (V2 onarım, fotometrik artırım) hata kütlesine H05 kadar doğrudan değmiyor ve bütçe tek karta yetiyor.
- **Durma kuralı (konu.md):** tur 2'nin iyileştirme kartı H02'nin s0 mPC Δ'sı **−1.04** (n=1; H04 sayılmaz). Yani tur 2 "< +1.0". H05'in mPC beklentisi +0.4 (−0.5…+1.5).
  H05 de < +1.0 kalırsa kural K4'ü bitirir ve K5'e geçilir. **H05 büyük olasılıkla K4'ün son iyileştirme kartı.** Tur 4 (H06) ancak H05 Δ̄(mPC) ≥ +1.0 verirse açılabilir (pratikte paket ≈ +4 ve karartmada bedel yoksa).

**H03 önerisi: KOŞULMAZ.** Gerekçe:
1. **Ayrışma rolü düştü.** H03'ün en değerli çıktısı, H02 ile seed-eşli "uzamsal mı küresel mi?" testiydi (H03.md ön-kayıtlı tahmini: paket(H02) − paket(H03) ≥ +1.3). H02 s0'da öldü, 3 seed'i yok, yani test kurulamaz.
   Üstelik uzamsal kapı bile dilimleri ayırt etmedi (0.988). Küresel kapının (GAP) dilim kaybında yapısal olarak bir şey yapamayacağı H03 kartında zaten yazılı (paket Δ −1…+1). Karşısına konacak pozitif bir uzamsal sonuç yok.
2. **V1 rolü zayıf.** Hedef açık (Z3, asimetrik foto) H01 ile büyük ölçüde kapandı: ρ_foto 0.91; preds düzeyinde sis 32.05 > GF 31.18, IR kontrast 27.33 > GF 26.05. Merkez beklenti (mPC +0.7) MDE'nin (1.2) altında (tahlil-tur1 §5.3).
   H02'nin s0'ı aynı modül ailesinin bu eğitim sinyaliyle **zarar** da verebildiğini gösterdi (mPC −1.04). H03'ün hedef bozulmaları (sis, kontrast) eğitimde yok. H02'deki "sinyalsiz kapı" teşhisi H03'e de uyuyor. P(TUT) ≈ 0.20 → ≈ 0.15.
3. **Bütçe.** H05 (3.1) + H03 (3.1) = 6.2 → kalan 3.6. K5 asgari payı (3.0) zar zor kalır, H05 tavanına (3.3) ya da koşullu H06/H05b'ye yer kalmaz. H03'ün skoru H05'inkinin ≈ 1/10'u.
4. **Durma kuralı.** H03 tur 3'te koşsa bile mPC beklentisi < +1.0. K5'e geçişi değiştirmez.

**Ön-kayıtlı kuraldan sapma beyanı:** tur 2 bloğunun (d) maddesi "H04 bittikten sonra kalan ≥ 4.1 ise H03 tam koşulur" diyor. Kalan 9.8 olduğu için kural harfiyen uygulanırsa H03 koşar.
Kural, H03'ün H02 ile birlikte koşacağı varsayımıyla yazıldı (karar ağacı (c) ve §5 madde 4 H03'ü H02'nin sonucuna bağlıyor). H02'nin s0'da ölmesi öngörülmemişti.
Bu sapma **H03'ün ve H05'in hiçbir sonucu görülmeden** yazıldı, seçim yanlılığı yok. Karar şefte. Protokol ya da veri değişikliği olmadığı için kullanıcıya bilgi olarak iletilir.
H03 kartı değiştirilmez. Sonuç bölümüne "KOŞULMADI — rolü düştü (H02 ÖLDÜR n=1), ONCELIK tur 3" yazılır. H03 id'si yeniden kullanılmaz.
Makalede V1 (küresel güvenilirlik ağırlığı) "planlandı, H02 öldüğü için ayrışma rolü düştü, koşulmadı" diye yöntem notunda ya da ekte geçer. Başarısız deneme sayılmaz.
**Geri dönüş seçeneği (otomatik değil):** H05 ÖLDÜR alır ve kullanıcı V1 için deneysel kanıt isterse H03 yalnız s0 koşulur (keşifsel, YETERSİZ SEED, ≈ 1.35), K5 payı 3.0 korunuyorsa.

**H06 (kapı + dilim) açılma koşulları (hepsi; otomatik değil, şef kararı):** H05 TUT; tur 3 Δ̄(mPC) ≥ +1.0 (durma kuralı); kalan ≥ 3.2 + 3.0 (K5 payı).
Ebeveyn H05, değişen yalnız H02'nin `UzamsalKapiConcat`'i (tek değişken). H02 TUT almadığı için bu iki ailenin "birleşim" kartı değil, H05'in üstüne tek ek.
Sorduğu soru: "H02 dilim sinyali olmadığı için mi öldü?" Koşulmazsa makalede gelecek çalışma olarak yazılır.

**L4 sırası (tek L4):** k4-h05 (H05) → [koşullu: H06 ya da H05b (yalnız H05 ÖLDÜR (iii) dalında)] → K5.

**Bütçe tablosu (tur 3, toplam 50 L4-sa):**

| kalem | plan (L4-sa) | kümülatif | not |
|---|---|---|---|
| harcanan (K1–K3, CFT, H01, H04, H02 s0) | — | ≈ 40.2 | orkestrasyon_durumu 2026-12-08 11:00 |
| H05 (3 seed × 100 ep + duman/kurulum) | 3.1 (tavan 3.3; s0'da durursa ≈ 1.35) | ≈ 43.3 | beklenen harcama ≈ 2.8 |
| H03 | 0 (koşmaz) | — | yukarıdaki öneri |
| K5 asgari payı: DAMSDet test çıkarımı Colab'a kalırsa (≤ 1.0, R8) + finalist ve ebeveyni 5 seed (≈ 2.0) | 3.0 | ≈ 46.3 | K5 test/OOD değerlendirmesi yerelde (0 L4, §5) |
| serbest | ≈ 3.7 | 50.0 | Sıra: (1) koşullu H06 (≈ 3.2) ya da H05b (≈ 3.1); (2) kullanılmazsa K5 yedeği |

**Uygulama notu açıklaması (H05):** kartın uygulama notundaki "`super(DetectionTrainer)` ön-işlemi" ifadesi, H01'deki `super().preprocess_batch(batch)` çağrısı, yani çatalın
`DetectionTrainer.preprocess_batch`'i anlamındadır. Kart üstü değiştirilmedi.

---

## GÜNCEL PLAN — 2026-12-07 tur 2: H04 eklendi (L4 sırası ve 50 L4-sa bütçe)

*KULLANICI KARARI 2026-12-07: hakemin "yöntem yalnız YOLOv8n'e mi özel?" itirazı için CFT'de genellik testi eklendi (H04). Bütçe 45 → ~50 L4-sa, H03 korunuyor.
Bu blok güncel plan. Aşağıdaki §0–§8, tur 1 ön-kaydı olarak değiştirilmeden duruyor. Bu bloğun çeliştiği yerde (sıra, bütçe, H03 kuralı) bu blok geçerli.
H04 yazılırken k3-cft-v2 (CFT tam koşum) sonuçlarına bakılmadı. Ek KULLANICI ONAYI gereken kart yok: H04 protokol, split, metrik ya da veri değiştirmiyor.*

**L4 sırası (tek L4, paralel yok):** k3-cft-v2 (koşuyor) → **k4-h02** (H02) → **k4-h04** (H04) → **k4-h03** (H03, koşullu) → K5.

| sıra | kart | durum | hedef metrik | beklenen Δ (merkez; aralık) | P(TUT) | plan maliyeti (L4-sa) | erken durdurmalı beklenen | skor = Δ × P / maliyet | makale değeri |
|---|---|---|---|---|---|---|---|---|---|
| — | **H01** modalite-dropout (YOLOv8n) | **TUT** (kapandı; tahlil-tur1) | DDIL | ölçülen +9.02 (p 0.0026, blok 9/10) | — | 2.9 harcandı | — | — | Güçlü taban kol; H02/H03'ün ebeveyni; GF-ALTI |
| 1 | **H02** uzamsal kapı | sırada (paket 38271381e205) | DDIL (H01'e göre) | +1.5 (0…+3.5) | ≈0.40 | 3.2 | ≈2.3 | 0.19 | **En yüksek**: katkı adayı (DDIL'e özgü dilim kaybı) |
| 2 | **H04** CFT'ye dropout ince ayarı (genellik) | sırada (k3-cft-v2 bitince) | DDIL, Δ̄(Kol A − Kol B) | +5 (+2.5…+8) | ≈0.60 | 6.6 (tavan 7.0) | ≈6.0 | **0.43** | Yüksek savunma değeri (hakem genellik itirazı). Katkı değil. TUT da ÖLDÜR de raporlanır |
| 3 | **H03** küresel ağırlık | koşullu (aşağıdaki d) | mPC (H01'e göre) | +0.7 (0…+1.5) | ≈0.20 (tahlil-tur1 §5.3: hedef açık H01 ile büyük ölçüde kapandı) | 3.1 | ≈2.1 | 0.05 | H02 için ayrışma (karşı-olgusal) kolu |

**P(TUT) gerekçesi (H04):** H01'in etkisi büyük ve tutarlı (3/3 seed, blok 9/10). CFT literatürde modalite kaybında belirgin kırılgan (FlexibleFusion T-III: p_d 1.0'da tutma 0.44),
yani iyileşme payı geniş. Riskler: (1) ince ayar indirimi kaynaksız (20 ep, yakınsamış ve ön-eğitimli öznitelikler); (2) transformer füzyonda temiz bedeli
(MMP T1: −8.6) temiz koruma kuralını tetikleyebilir; (3) yeniden ısınmalı ince ayar rejimi Kol B'yi bozabilir (İNCELE dalı); (4) CFT seed σ'sı bilinmiyor (MDE formülle sonradan dolacak).
P(s0 kapısı geçer) ≈ 0.80.

**Neden bu sıra?**
- **H02, H04'ten önce**, H04'ün skoru daha yüksek (0.43 > 0.19) olsa da. (1) Kullanıcının belirlediği sıra bu. (2) H02 makalenin katkı adayı. H03'ün ayrışma rolü ve §2.4 rota kuralı
  H02'nin sonucuna bağlı, yani H02 K4'ün geri kalanını belirliyor. (3) H04, H01/H02'nin sonucundan **bağımsız** (başlangıcı CFT taban ağırlıkları), bu yüzden sırası kendi sonucunu
  değiştirmiyor. (4) H02 paketi hazır. H04'ün uygulaması (varyant, yerel duman, kuyruk) H02 koşarken yapılabilir, L4 boşta kalmaz.
  H04'ün başlangıç ağırlıkları zaten ancak k3-cft-v2 bitince var olacak.
- **H04, H03'ten önce**: skoru yaklaşık 8 kat yüksek. Kullanıcı kararı. H03'ün hedef açığı (foto) H01 ile büyük ölçüde kapandı (ρ_foto 0.91).
- Öldürülmüş kart yok. H01 TUT.

**Bütçe tablosu (toplam ~50 L4-sa):**

| kalem | durum | plan (L4-sa) | kümülatif | erken durdurmalı beklenen |
|---|---|---|---|---|
| K1–K3 YOLO kolları + kalibrasyon + H01 | bitti | 19.9 | 19.9 | 19.9 |
| k3-cft-v2 (CFT 3 seed × 100 ep) | koşuyor | 13.6 | 33.5 | 13.6 |
| H02 (3 seed × 100 ep) | sırada | 3.2 | 36.7 | 2.3 |
| H04 (3 seed × 2 kol × 20 ep ince ayar + değerlendirme + kurulum) | sırada | 7.0 (plan 6.6) | 43.7 | 6.0 |
| H03 (3 seed × 100 ep) | koşullu | 3.1 | 46.8 | 2.1 |
| **K3 + K4 toplam** | | **46.8** | | **≈ 43.9** |
| **K5 yedeği** | | **3.2** | 50.0 | ≈ 6.1 |

K5 yedeği öncelik sırasıyla şunlara gider: (1) DAMSDet test çıkarımı yerelde yapılamazsa Colab (≤ 1.0, R8), (2) finalist ve ebeveyni 5 seed'e çıkarmak (≈ 2.0).
K5 test/OOD değerlendirmesi **yerelde** yapılır (0 L4, §5). H04'ün best.pt duyarlılık değerlendirmesi de yerelde yapılır (0 L4).

**Karar ağacı güncellemesi (önceden yazıldı; §5'in 3. maddesinin H03 bütçe kuralının yerine geçer, diğer maddeler geçerli):**
- **a. H04 başlama koşulu:** k3-cft-v2'nin 3 koşumu da geçerli olmalı (rc 0, best.pt var, beklenti mekanik kuralları geçmiş). Biri geçersizse H04 eldeki seed'lerle koşar,
  "YETERSİZ SEED" diye işaretlenir ve TUT verilmez (en çok İNCELE). Geçerli koşum yoksa H04 koşmaz.
- **b.** H04 s0 başlamadan önce MDE_DDIL^CFT = max(1.3, 3.04 · σ_DDIL(CFT taban, n=3)) ve CFT taban s0 temiz değeri formülle `kuyruk/k4-h04.beklenti.json`'a yazılır (H04 kartı).
- **c.** H04, H02 ÖLDÜR alsa da koşar. §2.4 rota kuralı tetiklenirse (H02 sonrası GF-ALTI ve ρ < 0.5) H04 yine koşar, çünkü yeni bir füzyon kartı değil, H01'in tarifini sınıyor.
  Bu durumda H03 koşmaz ve payı K5 yedeğine geçer.
- **d. H03 bütçe kuralı (yeni):** H04 bittikten sonra kalan ≥ **4.1** (H03 3.1 + K5 asgari yedeği 1.0) ise H03 tam koşulur. 2.2 ≤ kalan < 4.1 ise yalnız s0 koşulur
  (keşifsel, YETERSİZ SEED). Kalan < 2.2 ise H03 koşmaz. Plan değerleriyle kalan = 50 − 43.7 = **6.3**, yani H03 tam.
- **e.** k3-cft-v2 planı (13.6) aşarsa sıra değişmez, aşım (d) kuralı üzerinden H03'ten düşer. H04'ün s0 kapısından sonra kalan bütçe H04'ün geri kalanına (≈ 4.2) ve 1.0 yedeğe yetmiyorsa
  şef kullanıcıya sorar (bütçe artışı kullanıcı kararı).
- **f.** H04 İNCELE (Kol B geçersiz) → H04b (lr0 0.001) **otomatik açılmaz**, şef ve kullanıcı bütçe kararıyla açılır.
- **g. Tur sayımı:** tur 2 = H02, H03, H04 (tur başına ≤ 3 kart sınırı içinde). konu.md durma sayacı (art arda 2 turda mPC < +1.0) H04'ü saymaz, çünkü H04 bir iyileştirme turu değil, genellik testi.

---

*(Aşağısı tur 1 ön-kaydı; değiştirilmedi.)*

## 0. Özet kutusu

| | |
|---|---|
| Sıra | **H01** modalite-dropout (A3) → **H02** uzamsal güvenilirlik kapısı (A6/A13) ∥ **H03** küresel güvenilirlik ağırlığı (A13; koşullu). H02 ve H03'ün ebeveyni H01, yani ikisi H01 TUT aldıktan sonra paralel koşabilir |
| İlk kart | **H01**. (1) H02/H03'ün ebeveyni olan "aynı artırımla eğitilmiş taban" bu kart. (2) Beklenen kazanç × olasılık / maliyet en yüksek olan kart (1.47). (3) Güçlü kol olarak her durumda gerekli (R4, orkestrasyon ilke 4). (4) CFT ilk Colab oturumunu tutarken ikinci oturumda hemen başlayabilir |
| KULLANICI ONAYI GEREKİR | (a) **H01**: K4'ün ilk kartı (otonom sınırlar). (b) **Ölçekleme kuralı değişikliği** (§4.2): konu.md'deki "eleme = 1 seed, 50 ep" yerine "s0 tam koşumu = ön-uçuş kapısı". Bu K1 bütçe kararını değiştiriyor, maliyeti eşit ya da daha düşük. Kartların **hiçbiri** split, metrik ya da veri değiştirmiyor |
| Toplam L4 planı | Tam plan **9.3 L4-sa** (H01 3.0 + H02 3.2 + H03 3.1). Çekirdek (H01 + H02) 6.2. Erken durdurmalarla beklenen harcama ≈ **7.2**. Kalan 9–12 L4-sa ile senaryolar §5'te. K5 test/OOD değerlendirmesi **yerelde** (L4 dışı) önerilir |
| Zorunlu karşılaştırma kolu | **Geç-füzyon (GF) ∪+NMS**: kart değil, eğitimsiz taban satırı. 0 L4. İlk K4 koşumundan **önce** hesaplanıp dondurulur (§2) |

## 1. Hata kütlesi → kart eşlemesi

| boşluk (hata-analizi §7) | ölçülen | kart | neden bu aile |
|---|---|---|---|
| Z1 tek-modalite kaybı | IR karartma dual 9.11 vs RGB-only 25.88 (−16.8); RGB karartma 19.53 vs IR-only 31.83 (−12.3) | **H01** (A3) | Doğrudan mekanizma (ortak uyumu kırma). Literatürde yerleşik, bu yüzden katkı değil güçlü taban |
| Z2 kısmi (dilim) kayıp | p50 dual 13.39 < IR-only 18.11. Aynı karelerde ≈14 vs ayakta kalan modalitenin tek modeli 29–30 (≈16 puan) | **H02** (A6/A13) | Kayıp uzamsal olarak yerel olduğu için konum başına ağırlık gerekiyor. DDIL'e en özgü boşluk (R4 katkı ekseni) |
| Z3 asimetrik fotometrik | sis −2.8 (IR-only'e göre), IR kontrast −3.9 (RGB-only'e göre) | **H03** (A13) | V1'in kendisi. Ayrıca H02'nin "uzamsal" tezinin karşı-olgusal kolu |
| Z4 iki-modalite fotometrik çöküş | gürültü 2.52, bulanıklık 8.14 | kart yok (§6) | Füzyona özgü değil |
| Z5 nadir sınıf, sahne genellemesi | Lamp 1.66, Truck→Car %52 | kart yok | DDIL tezinin dışında. Val bu sınıfları göremiyor, kararlarda kullanılmaz (kullanıcı kararı) |

Temiz değer: kâhin 32.4 ≈ dual 32.3 olduğu için temizde kazanç beklenmiyor. Bütün kartlarda temiz yalnız **koruma kuralı** olarak kullanılıyor: Δ̄(temiz) ≥ −1.0 (ebeveyne göre). Kazanç hedefi değil.

## 2. Geç-füzyon taban satırı (GF) — kart değil, zorunlu karşılaştırma kolu

**Tanım (birincil GF = ∪+NMS):** her seed s ∈ {0,1,2} ve 9 senaryonun her biri için `yolov8_rgb_s` ve `yolov8_ir_s` koşumlarının `degerlendirme/preds_<senaryo>.json.gz`
tahminleri görüntü başına birleştirilir (seed-eşli: RGB s_i ∪ IR s_i). Ardından **sınıf başına NMS, IoU 0.7** uygulanır (K3.5 ayarı; val'de **ayarlanmaz**), görüntü başına en çok 300 tespit tutulur,
güven ≥ 0.01 kesimi korunur (preds dosyalarındaki kesim). İki tek-modalite modeli aynı `boz()` çağrısının ilgili modalite çıktısını gördüğü için, örneğin paket kaybında
düşen modalite iki modelde de aynı karede aynıdır, senaryolar deterministik olarak tutarlıdır. mAP50 hata_kirilim.py'deki COCO eşleştirmesiyle (101 nokta) hesaplanır.
Sonra `ozet_metrikleri` mantığıyla DDIL, foto ve mPC ortalamaları alınır.
- **İkincil GF = WBF** (eşit ağırlık, iou_thr 0.55; paket kuruluysa). Raporlanır. **Muhafazakâr kural:** katkı cümlesi ∪+NMS ve WBF'den **güçlü olanına** karşı kurulur
  (rakibi küçültmemek için; önceden yazıldı, sonradan seçim yapılmaz).
- **Neden "preds düzeyi":** metrics.json tam tespit listesinden hesaplanıyor. Preds dosyalarında güven ≥ 0.01 kesimi olduğu için değerler 0.3–1.5 puan düşük çıkıyor (hata-analizi
  sayı kuralı). GF yalnız preds düzeyinde var olduğu için **GF ile yapılan her karşılaştırmada varyant da aynı boru hattından (preds düzeyi) geçer.** Varyant ile ebeveyn
  arasındaki TUT/ÖLDÜR kararı ise metrics.json anahtarlarıyla verilir.
- **Dondurma (M1):** `sonuclar/gec-fuzyon-taban.json` (seed × senaryo mAP50, DDIL/foto/mPC, aynı boru hattından taban dual satırı) **ilk K4 koşumu başlamadan önce**
  yerelde hesaplanır (0 L4). Hesaplayan betik `scripts/analiz/gec_fuzyon.py`. Bilinen K3.5 değerleri (preds düzeyi): temiz 32.2 (30.4 / 32.6 / 33.5), IR karartma 25.4,
  RGB karartma 31.4. Dual aynı boru hattında 32.3 / 7.6 / 18.8. Diğer 6 senaryo henüz hesaplanmadı. Burada tahmin yazılmıyor.
- **Maliyet beyanı (tabloda):** GF 6.01 M parametre ve iki ileri geçiş (2 × 8.9 ms); dual 4.36 M, 11.9 ms (L4, batch 1).
- **Öldürme eşiğine etkisi:**
  1. Kartların TUT/ÖLDÜR kararı **ebeveyne göre** verilir (M9). GF bir kartı öldürmez.
  2. GF **katkı kapısı**dır. Her kartta δ = varyant − GF (seed-eşli, preds düzeyi). Etiketler: **GF-ÜSTÜ** (δ ≥ MDE ve blok ≥ 7/10), **GF-EŞİT** (\|δ\| < MDE), **GF-ALTI** (δ ≤ −MDE).
     MDE DDIL için 1.3, mPC ve foto için 1.2. "Füzyon tasarımı geç-füzyonu geçer ya da tek ağla yakalar" cümlesi GF-EŞİT ya da GF-ÜSTÜ ve temiz ≥ GF temiz − 1.0 gerektirir.
  3. **Açık kapatma oranı** ρ = (varyant − taban) / (GF − taban) her kartta raporlanır (DDIL, karartma, paket, foto).
  4. **Rota kuralı (önceden yazıldı):** H02 tamamlandığında en iyi tek-ağ varyantı DDIL'de GF-ALTI ve ρ < 0.5 ise K4'te yeni füzyon kartı açılmaz. Kalan bütçe K5'e
     (5 seed / test) aktarılır ve K5 çıkışı B olarak ("dual onarıldı, eğitimsiz geç-füzyon üstün kaldı") hazırlanır. Bu bir bulgu olarak makaleye girer (D3).
  5. K5'te GF test kümesinde de aynı tanımla hesaplanır (tek-modalite modellerinin test tahminleri zaten K5'te üretilecek).
- Modalite-seçim kâhini (32.4) yalnız tanı amaçlı tutulur, karşılaştırma kolu değildir.

## 3. Adil karşılaştırma: bozulma artırımı tabana da verilmeli mi?

**Kısa cevap: evet. Kart yapısı bunu kendiliğinden sağlıyor.**
- H01'in değiştirdiği tek şey artırım. H01'in kazancı **"eğitim verisi kazancı"** olarak raporlanır, katkı sayılmaz. Mimari kartların (H02, H03) ebeveyni H01 olduğu için
  kapı kazancı **aynı artırımla eğitilmiş tabana karşı** ölçülür (orkestrasyon ilke 4, deney-sozlesmesi M2). H02/H03'ün ebeveyni temiz taban olsaydı kazanç artırımla
  kapının toplamı olurdu (saman adam). Ayrıca kapı bozulma görmeden eğitildiği için öğrenecek sinyali olmazdı.
- **Hangi değerlendirme bozulmaları eğitimde görülüyor?** H01–H03'te yalnız **tam karartma** görülüyor (modalite sıfırlama = `rgb_karartma` / `ir_karartma` ile aynı işlem).
  Paket kaybı (dilim), gürültü, bulanıklık, sis ve IR kontrast **görülmüyor**. Bu yüzden her kartta ek bir ikincil ortalama raporlanır:
  **görülmemiş bozulma ort.** = ort(p30, p50, gürültü, bulanıklık, sis, IR kontrast). Karartmadaki kazanç "dağılım-içi", diğerleri "genelleme" diye ayrı yazılır.
- **Dilim-kaybı artırımı bilerek kullanılmıyor.** Paket kaybını dağılım-içi yapar ve H02'nin asıl sorusunu ("kapı tam karartmadan kısmi kayba genellenir mi?") yok eder.
  Bunun yerine H02 daha güçlü ve daha adil bir iddia sınıyor: hiçbir kol (taban, H01, H02, GF) eğitimde dilim kaybı görmüyor.
- **CFT** artırımla yeniden eğitilmiyor (konu.md, kullanıcı kararı). CFT satırı tablolarda "temiz eğitim" diye etiketlenir. Karartmada H01–H03 ile karşılaştırılması eşit
  koşullarda değil, bu açıkça yazılır. Eşit koşullu karşılaştırmalar taban ↔ H01 (artırım etkisi) ve H01 ↔ H02/H03 (mimari etkisi) arasındadır.
- **Tek-modalite modelleri** (ve dolayısıyla GF) artırımsız. Tek modalitede modalite-dropout anlamsız, dilim artırımı yukarıdaki gerekçeyle hiçbir kolda yok. Yani
  GF ile H01–H03 arasındaki tek asimetri karartma artırımı, ve GF karartmayı zaten yapısı gereği eğitimsiz karşılıyor. Beyan edilir.
- **Fotometrik bozulma artırımı** (gürültü/bulanıklık/sis/kontrast ile eğitim) kart olarak açılmadı (§6).

## 4. Sıralama: beklenen kazanç × olasılık / maliyet

### 4.1 Tablo

| sıra | kart | hedef metrik | beklenen Δ (merkez; aralık) | P(TUT) | maliyet (L4-sa) | skor = Δ × P / maliyet | makale değeri | erken durdurmalı beklenen harcama |
|---|---|---|---|---|---|---|---|---|
| 1 | **H01** modalite-dropout | DDIL ort. (taban 15.16) | +5.5 (+2.5…+8.5) | ≈0.80 | 3.0 | **1.47** | Düşük-orta: güçlü taban kolu, H02/H03'ün ebeveyni | ≈2.8 (P(s0 geçer) ≈ 0.9) |
| 2 | **H02** uzamsal kapı | DDIL ort. (H01'e göre) | +1.5 (0…+3.5) | ≈0.40 (koşulsuz ≈0.32) | 3.2 | **0.19** | **En yüksek**: DDIL'e özgü boşluk; eğitimde görülmeyen kısmi kayba genelleme; GF karşısında tek ağ | ≈2.3 (P(s0 geçer) ≈ 0.58) |
| 3 | **H03** küresel ağırlık (V1) | mPC (H01'e göre) | +0.7 (0…+1.5) | ≈0.25 | 3.1 | **0.06** | Orta: V1'in sınanması + H02 ayrışma kolu (mekanizma tablosu) | ≈2.1 (P(s0 geçer) ≈ 0.49) |

P(TUT) gerekçesi. **H01:** iki bağımsız kaynakta tek-modalite testinde büyük kazanç var (arXiv 2511.06406 T6; 2002.02852). Risk, beklentinin alt ucunun (+5) kill eşiğine
denk gelmesi ve temiz bedeli. **H02:** uzamsal kapının küresele üstünlüğü yalnız bir kaynakta var (PG-FM +2.8). Kısmi kayba genelleme için kaynak yok. Ayrıca dropout-eğitimli
concat'in kazancın bir kısmını zaten alması bekleniyor. **H03:** merkez beklenti MDE'nin altında. Fotometrik bozulmalar eğitimde görülmüyor.

**Neden bu sıra?** Sıra skorla ve bağımlılıkla örtüşüyor. H02 ve H03 ebeveyn olarak H01'e muhtaç. H02, H03'ten önce geliyor: skoru 3 kat yüksek, DDIL'e özgü katkı
H02'de ve H03'ün en değerli çıktısı (ayrışma testi) H02 olmadan yarım kalıyor. Öldürülmüş kart yok (tur 1).

### 4.2 Ölçekleme kuralı (önceden yazıldı) — **KULLANICI ONAYI GEREKİR** (konu.md K1 kuralından sapma)
- konu.md: "eleme = 1 seed, 50 epoch (validation); yalnız TUT adayları 3 seed / tam epoch."
- **Öneri:** ayrı 50-ep eleme yok. **s0'ın 100-ep tam koşumu = ön-uçuş (aşama 2)**. Her kartta önceden yazılmış bir s0 kapısı var. Geçerse s1 ve s2 (aşama 3) koşulur,
  geçemezse kart "ÖLDÜR (n=1, erken durdurma)" diye kapanır.
- **Gerekçe:** (1) Ultralytics lr çizelgesi epoch sayısına göre ölçekleniyor (KURULUM P1). 50-ep sonucu 100-ep ebeveynle karşılaştırılamaz, ayrıca 50-ep bir taban koşumu
  gerekir (+0.47 L4-sa). (2) Kısa koşum yanlı: 20-ep ön-uçuş 22.7, 100-ep 32.7 (leaderboard). (3) s0 son 3 seed'in parçası olduğu için kart geçerse hiçbir şey boşa gitmez.
  Geçmezse maliyet 0.94 L4-sa, 50-ep elemeyle (0.47 varyant + 0.47 taban) aynı. Yani bu kural konu.md kuralından **her durumda daha ucuz ya da eşit**.
- **Tam koşuma geçiş eşikleri** (karttaki s0 kapıları, kuyruk beklenti.json'larına aynen yazılır):

| kart | s0 devam koşulu (ebeveynin aynı seed'ine göre) | gerçek etki beklentideyken geçme olasılığı | etki yokken geçme olasılığı |
|---|---|---|---|
| H01 | Δ karartma ort. ≥ +3.0, Δ temiz ≥ −2.0, tavan yok | ≈ %99 (etki ≥ +5) | < %0.1 |
| H02 | Δ DDIL ≥ +0.5, Δ paket ort. > 0, Δ temiz ≥ −2.0, epoch süresi ≤ 1.5×, tavan yok | ≈ %99 (etki +2) | ≈ %21 |
| H03 | Δ mPC ≥ +0.3, Δ foto ort. ≥ 0, Δ temiz ≥ −2.0, tavan yok | ≈ %90 (etki +1) | ≈ %29 |

  σ kaynakları: teşhis §5.1 seed std'leri (DDIL 0.44, mPC 0.39, IR karartma 0.33, RGB karartma 1.20). Tek-seed farkı için ×√2 alındı.
- **MDE güncellemesi (formül önceden yazıldı):** H02 ve H03'ün kill eşikleri max(taban MDE, 3.04 · σ(H01, n=3)). Değer H01 bitince ve H02/H03 başlamadan hesaplanıp
  beklenti dosyasına yazılır.
- **konu.md durma kuralı aynen geçerli:** ardışık 2 turda mPC'de ebeveyne göre < +1.0 → K5.

## 5. Bütçe planı ve karar ağacı

**Birim maliyetler** (ölçülen: dual s0 eğitim 3.116 s + değerlendirme 260 s = 0.94 L4-sa). Kapılı varyantlarda ek yük ≤ %10 varsayıldı, dumanda ölçülecek.
Her kartta Colab kurulumu ve duman için ≈0.2 L4-sa.

| kalem | L4-sa |
|---|---|
| GF taban satırı (val) | 0 (yerel) |
| H01: s0 1.14 + s1/s2 1.88 | 3.0 |
| H02: s0 1.18 + s1/s2 1.96 | 3.2 |
| H03: s0 1.16 + s1/s2 1.92 | 3.1 |
| **K4 tam plan** | **9.3** |
| K5 test + OOD değerlendirmesi | **0 L4, yerelde önerilir** (GTX 1650, yalnız değerlendirme). L4'te yapılırsa ≈0.14 sa/koşum test (831 × 9 senaryo) ve ≈0.09 sa/koşum OOD temiz → 18–21 koşumda ≈4–5 L4-sa olur, bütçeye sığmaz. Bütün kollar **aynı cihazda** değerlendirilir. Gecikme yalnız L4 K4 ölçümlerinden alınır |
| K5 isteğe bağlı: finalist + ebeveyni 5 seed'e (2'şer ek koşum) | ≈2.0 |

**Senaryolar (kalan bütçe B):**

| B | plan | K5 yedeği |
|---|---|---|
| 9.0 | H01 (3.0) → H02 (3.2) → H03 yalnız s0 (1.16, keşifsel, YETERSİZ SEED) | ≈1.6 (5 seed sığmaz; K5 yerelde) |
| 10.5 | H01 → H02 ∥ H03 tam (9.3) | ≈1.2 |
| 12.0 | H01 → H02 ∥ H03 tam (9.3) | ≈2.7 → 5 seed finalist çifti (2.0) sığar |

**Karar ağacı (önceden yazıldı):**
1. GF taban satırı hesaplanıp dondurulur (0 L4) → H01 kuyruğu (kullanıcı onayıyla, ikinci Colab oturumu).
2. H01 **ÖLDÜR / İNCELE** → H02 ve H03 bu hâlleriyle koşulmaz. Şef sonraki tur için kart ister. Aday: H01b, p_d = 0.20 (arXiv 2511.06406'da %20'de temiz +0.3).
   H01 temiz korumasıyla öldüyse yeniden denenebilir. Karartma kazancı < +5 ise aile kapanır ve rota GF'nin dual'den güçlü olduğu bulgusuna (çıkış B) yönelir.
3. H01 **TUT** → MDE'ler hesaplanır. H02 başlar. H03 için H01'den sonra kalan bütçeye bakılır: kalan ≥ **7.3** (H02 3.2 + H03 3.1 + K5 yedeği 1.0) ise H03 tam koşulur;
   kalan ≥ **5.4** (H02 3.2 + H03 s0 1.16 + yedek 1.0) ise H03 yalnız s0 (keşifsel) koşulur; daha azsa H03 koşulmaz.
4. H02/H03 sonuçları → §2.4 rota kuralı (GF-ALTI ve ρ < 0.5 → yeni füzyon kartı yok) → K5.
5. Tur sınırı: konu.md ≤ 4 tur. Bütçe bu planla tur 1'de büyük ölçüde tükeniyor. Tur 2 ancak erken durdurmalar bütçe kazandırırsa açılır (§6 adayları).

## 6. Değerlendirilip kart açılmayan adaylar (gerekçeli)

| aday | aile | neden şimdi değil | ne zaman / nasıl |
|---|---|---|---|
| Fotometrik bozulma artırımlı eğitim (gürültü, bulanıklık, sis, kontrast) | A3/A14 (Z4) | (i) Füzyona özgü değil (Z4 iki modaliteyi birden bozuyor). (ii) Değerlendirme bozulmalarının birebiriyle eğitmek mPC'yi dağılım-içi yapar, bu da Michaelis/Hendrycks protokolünün varsayımına aykırı. (iii) Bütçe (≈3 L4-sa) | Bütçe artarsa ayrı kart. Ebeveyn H01 (ya da o anki en iyi TUT). **Ayrık bozulma protokolü**: eğitimde farklı türler (ör. JPEG, atış gürültüsü, hareket bulanıklığı), değerlendirme kümesi değişmez. Tek-değişken gereği kartın kendisi "tabana aynı artırım" kolu olur. Sonraki mimari kartlar bu ebeveyne göre ölçülür. CFT'ye uygulanmaz (konu.md), beyan edilir |
| Dilim-kaybı (paket) artırımı | A3 | H02'nin genelleme sorusunu yok eder (§3) | H02 ÖLDÜR alırsa ve mekanizma metriği "kapı kayıp dilimleri ayırt etmiyor" derse tur 2 adayı: H04 (ebeveyn H01; değişen: dropout'a dilim modu). Tek-modalite modelleri artırımsız kaldığı için GF karşılaştırması asimetrik olur, beyan edilir |
| V2 çapraz-modal öznitelik onarımı | A6 | Literatürde sayısal sonuç yok (cipa §6). Kod ve maliyet yüksek. Ancak H02 TUT alırsa anlamlı | Bütçe artarsa, keşifsel |
| El-yapımı metaveri V1 (SNR + entropi → α, "veri kumaşı") | A13 | TriNetra'ya çok yakın (cipa §7, yenilik riski). Öğrenilmiş hâli H03'te sınanıyor | H03 TUT alırsa, makalede tartışma olarak; ya da ek kart |
| p_d taraması | A1 | Bütçe. Ayrıca val gürültüsüne göre seçim yapılmış olur (M3) | Yalnız H01b gerekirse |
| WBF / TTA / seed topluluğu | A8/A9 | Son itme aileleri, makale katkısı vermiyor. GF zaten A8/A9 benzeri bir kol | K5'te tablo kapatıcı, bütçe kalırsa |

## 7. Ortak karar kuralları (bütün kartlar; kullanıcı kararı 2026-12-07'nin işlemsel tanımı)
- **Seed-eşli:** Δ_s = X(varyant_s) − X(ebeveyn_s), s ∈ {0,1,2}; Δ̄ ortalama; `leaderboard.py` eşleştirilmiş t-testi. "Tutarlı yön" = 3/3 seed Δ > 0.
- **Blok tutarlılığı:** val'in 10 bloğu (B01–B10, teşhis §3.1). Blok düzeyinde hedef metrik (ör. DDIL = 4 DDIL senaryosunun blok mAP50 ortalaması) preds düzeyinde,
  `hata_kirilim.py` ile hesaplanır. Seed-ortalamalı Δ_blok > 0 olan blok sayısı ≥ 7 ise koşul sağlanır. Eşitlikler (ör. B01'de iki kol da 100) pozitif sayılmaz.
  **Ya da** blok-bootstrap: 10 blok iadeli 1.000 kez yeniden örneklenir, iki kolun mAP'i örneklenen blokların görüntüleri üzerinden yeniden hesaplanır, Δ seed'ler üzerinden ortalanır.
  %95 yüzdelik GA'nın alt sınırı > 0 ise koşul sağlanır.
- **Nadir sınıflar** (Bus, Truck, Motorcycle, Lamp) yalnız tanı amaçlıdır, karara girmez. Yaygın-sınıf (People + Car) mAP ikincil olarak raporlanır.
- **Val farkı < 5 puan** ise "val'e özgü olabilir" notu düşülür (blok-bootstrap SD ≈ 2.6, teşhis §5.1). Son söz K5 testinindir.
- **Tavan bayrakları** (cipa §6 kural 1–4 ve kartlardaki ek eşikler) aşılırsa TUT verilmez, İNCELE açılır (M6).

## 8. Şefe notlar
1. **cipa §6 düzeltme önerisi:** "Modalite-dropout eğitimi: +10–30" satırı birleşik yöntemlerden geliyor. Tian 2025 (arXiv 2505.22154): kapı modülü + EMA yardımcı dedektör + tutarlılık
   kaybı + kontrast-sapma artırımı. FlexibleFusion: uzman modülleri. Tian yazarları yalın artırımın normal R+T örneklerinde düşüş verdiğini yazıyor. Yalın dropout için daha uygun çıpa
   arXiv 2511.06406 T6 (FLIR, mAP50:95; %20–40'ta temiz +0.3 / −0.5, zayıf modalite +11.5…+13.6, güçlü modalite +5.1…+5.2). H01'in beklentisi buna göre yazıldı.
   Cipa'ya eklenmesi önerilir (literatür-araştırmacısının işi; künyeler bib'e).
2. Kuyruklar (`kuyruk/k4-h0{1,2,3}.jsonl` ve `.beklenti.json`) deney-yürütücü tarafından, her kartın **ilk koşumundan önce** yazılmalı. s0 kapıları ve tavanlar
   kartlardan aynen alınmalı. H02/H03'ün MDE değerleri H01 bitince formülle doldurulur.
3. `scripts/rakip_degerlendir.py`'ye `--ek-modul` bayrağı gerekiyor (H02/H03 best.pt pickle yüklemesi). Ayrıca `scripts/analiz/gec_fuzyon.py` (GF) ve blok-bootstrap betiği
   gerekiyor. Hepsi scripts/ altında, rakip koduna dokunmuyor.
4. Kart mtime'ları ilk K4 koşumundan önce olmalı (M1). H02/H03, H01'in sonucundan önce yazıldı. Bu, ebeveyn sonucuna göre beklenti uydurulmadığının kanıtı.

## BUDAMA (2026-12-08) — kullanıcı kararı ~15:30; gerekçe tablosu `hipotezler/BUDAMA.md`
Bırakılan: H05 s1/s2 (kısmi), H06, H10, H08, GF-blok, H03, H12 (yazılmadı). Önceden yazılı kuralla: H08 (+ GF-blok, koşulu H06'ya bağlı). Önceden yazılmış "koşar" dallarından SAPMA (sonradan karar, H11 d1 sonrası): H05 s1/s2, H06, H10. H03: tur 2 (d)'den sapma (önceden beyanlı). Koşulacak: H07, H11 d2/d4 + DAMSDet dolgu ekleri, K5. Geri dönüş koşulları (H02b tahlili ve H11 d2/d4 görülmeden yazıldı): BUDAMA.md §2. Bu ek hiçbir kartın kuralını değiştirmez.

## EK H13/H14 (2026-12-08) — literatür Öneri 1–2; kartlar `hipotezler/H13.md`, `hipotezler/H14.md` (H13'ün ve H14'ün hiçbir sonucu görülmeden, birlikte)
| sıra | kart | soru | V | P(bilgi \| koşar) | P(koşar) | L4-sa | skor | bağımlılık | onay |
| yerel, k4-h09-n3'ten sonra | H13 kâhin maske × dolgu | Açık kayıp maskesinin kazancı gri/önceki satırda korunuyor mu? (R_KM = Δ_K0(gri)/Δ_K0(sıfır)) | 4 | 0.85 | 1.0 | 0 (yerel ≈ 80 dk) | ∞ | yok | gerekmez |
| L4, H07'den sonra | H14 kör kayıp kestiricisi (K ↔ M, 3 seed) | Kör maske başı tutulmuş zamansal gizlemede kâhin açığının ne kadarını kapatır? | 4 | 0.80 | ≈ 0.45 (H13 dalı × onay × aşama 0) | 6.6 (tavan 7.3) | 0.22 (koşulsuz) / 0.49 (koşarsa) | H13 BAĞIMSIZ/ARA + Δ ≥ 2.15; aşama 0 Δ_kâhin(T) ≥ 2.15 | **GEREKİR** (zamansal-kopya senaryosu) |
Neden bu sıra: H13 bedava ve H14'ün açılmasını belirliyor. H14 makalenin yöntem ayağının tek adayı (literatür §6 dar boşluk: kâhin–kör ayrıştırması, sıfır imzasız dolguda). Holm ailesi {H05, H07, H14} (H07 sonucu görülmeden). Öldürülen kartlara referans: H02 öldü (denetimsiz kapı şerit kaybını ayırt etmedi, n = 3 etkisiz); H05 öldü (yerel sinyal sıfır imzasıydı). H14 ikisinin eksiğini açık maske denetimi + dolgu rastgeleleştirme + tutulmuş dolguyla gideriyor. H12 id'si kullanılmadı. Bu ek hiçbir kartın kuralını değiştirmez.

## EK H13b (2026-12-09) — tahlil-H13 §5b İNCELE alt bulgusu; kart `hipotezler/H13b.md` (H13 sonuçları görülerek, Kp-ters/Kp-ikisi'nin hiçbir sonucu görülmeden)
| sıra | kart | soru | V | P(bilgi \| koşar) | P(koşar) | L4-sa | skor | bağımlılık | onay |
| yerel, hemen (H14 kullanıcı sorusundan önce) | H13b Kp-ters / Kp-ikisi | Kp'nin kazancı (K0'ın %69–79'u, FPPI −%22) akış kimliği bilgisinden mi, genel öznitelik küçültmesinden mi? | 3 | 0.80 | 1.0 | 0 (yerel ≈ 25 dk) | ∞ | yok (H13 ağırlıkları ve referans koşumları hazır) | gerekmez |
Neden bu sıra: 25 dk yerel, L4 harcamıyor. Sonucu H14'ün (6.6 L4-sa) sorusunu yeniden çerçeveliyor (kimlik mi konum mu) ve kullanıcıya gidecek H14 sorusuna H13 + H13b birlikte girmeli. Makalenin §6.5 "akış kimliği" cümlesi buna bağlı. Holm ve durma sayacı dışı. Öldürülen kartlara referans: H02 öldü (denetimsiz kapı kayıp dilimleri ayırt etmedi); H13'ün "Kp ≈ 0" öngörüsü yanlış çıktı (P 0.80), H13b bunun yorumunu sınıyor. H13 kartı ve etiketleri değişmez.

```
## EK H15 (2026-12-09) — gerçek kodek testi (kullanıcı onaylı, dış eleştiri §1/§3.1); kart `hipotezler/H15.md` (hiçbir kodek değerlendirmesi yokken)
| sıra | kart | soru | V | P(bilgi \| koşar) | P(koşar) | L4-sa | skor | bağımlılık | onay |
| yerel, GPU boşken (H14 L4'te koşarken paralel olabilir) | H15 gerçek kodek (H.264 dilim kaybı + FFmpeg gizlemesi) | H01−taban paket kazancı kodek çıktısında sıfır dolguya mı, gri/satıra mı yakın? (R_U, H11 tanımı) | 5 | 0.90 | 0.95 (araç kurulumu riski) | 0 (yerel ≈ 3–3.5 sa) | ∞ | FFmpeg GPL yapısı indirilebilmeli | ALINDI (2026-12-09) |
Neden bu sıra: L4 harcamıyor, makalenin protokol bulgusuna yöneltilen en güçlü dış itirazı ("sentetik dolguya sentetik dolguyla itiraz") doğrudan yanıtlıyor; H13'ün yan bilgi meşruiyetini
(alıcı bit akışından türetilen harita) gösteriyor. H14'ü değiştirmez; Kol Z, H14 T senaryosunun gerçek kod çözücü karşılığı olarak betimleyici. Öldürülen kartlara referans: H05 öldü (sıfır imzası,
H11 d1) — isteğe bağlı H05|H01 satırı bu ölümün gerçek kodekte de geçerli olup olmadığını n = 1'de gösterir. H12 id'si kullanılmadı.
```
