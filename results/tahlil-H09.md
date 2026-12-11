# Tur Tahlili — K4 · Kart H09 (H02'nin paketi neden ters gitti? Çıkarım-zamanı kapı müdahalesi) · s0, n = 1, tanısal

*deney-tahlilci · 2026-12-08 · Mod 2 (K4c), analiz kartı (yeniden eğitim yok, 0 L4, durma sayacına girmez). Split: sahne/val (420 kare). **Test kümesine bakılmadı.**
Koşum başlatılmadı. Yalnız `metrics.json`, `h09_ayar.json` (uygulanan kapı ağırlıkları), `results/analysis/h09_wbar.json` ve betik özeti okundu/üretildi.*

Girdiler: `hypotheses/H09.md` (ön-kayıt; mtime 11:18:02 < ilk H09 koşumu 11:32:12 → M1 ✔), `queues/k4-h09.beklenti.json` (11:35:30, kapı koşumlarından önce),
`results/beklenti-k4-h09-asama2.md` (**GEÇTİ**), `results/tahlil-H02.md`. Kuyruk durumu `kosum.py --kok . durum` ile doğrulandı: k4-h09 6/6 BİTTİ rc = 0
(`runs/kuyruklar/k4-h09.KUYRUK.done`, 1.218 s). Aşama 3 son aşama olduğu için kapı raporu yok; kurallarını aşağıda elle denetledim (§3).

| koşul | koşum | not |
|---|---|---|
| aşama 1 (kuyruk dışı) | `20261208-113212_h09_wbar_s0`, `20261208-113329_h09_birim_s0` | w̄ (300 eğitim görüntüsü, val/test kesişimi 0); birim testi GEÇTİ (C0 bit-eşit CUDA+CPU, C2 tam 1.0, C1 sabit, C3/C4 maske hizalı ve yalnız maskeli hücre) |
| duman (karara girmez) | `20261208-113400_h09_duman_yerel_C0_s0`, `20261208-113425_h09_duman_yerel_C3_s0` | `data/m3fd_duman/val` |
| **C0** öğrenilmiş kapı | `20261208-131227_h09_kapi_C0_s0` | tavan (a) kapısı |
| **C1** w ≡ w̄_temiz | `20261208-131946_h09_kapi_C1_s0` | birincil |
| **C2** w ≡ 1 | `20261208-132354_h09_kapi_C2_s0` | ikincil |
| **C3** kâhin-kar | `20261208-132732_h09_kapi_C3_s0` | birincil kâhin, p30/p50 |
| **C4** kâhin-0 | `20261208-132853_h09_kapi_C4_s0` | ikincil, p30/p50 |
| H01 s0 referans | `20261208-133011_h09_h01_ref_s0` | kancasız |

Ağırlık: H02 s0 `runs/20261208-051836_yolov8_dual_kapi_s0/egitim/weights/best.pt` (sha256 `dec2b20c…`). Etiket betikle: `scripts/analysis/h09_gate_intervention.py ozet --seedler 0`
→ `results/analysis/h09_gate_intervention.json`.

## 0. Özet kutusu

| | |
|---|---|
| **Etiket (kart kuralı, betik)** | **HİÇBİRİ — n = 1, tanısal**. Kâhin: **ARA** (O ≥ 1.0 ama p50(C3) < p50(H01)) |
| Gerekçe | G_kar **+2.76** < 3.0 **ve** R_p50 **0.22** < 0.5 → HİÇBİRİ tanımı. KY'nin öteki iki koşulu tuttu (R_p50 < 0.5, E_IR −6.07 ≤ −3.0). Birleşik KY eşiği G_kar'da **0.24 farkla** tutmadı. Eşik gevşetilmedi (çıpa ilkesi) |
| Ana okuma | p50 açığının (−4.81) yalnız **%22'si** kapı girdi-bağımlılığı kaldırılınca (C1), **%29'u** kapı nötrlenince (C2) geri geliyor. Açığın ≈ %70–78'i çıkarım-zamanı kapı davranışında değil, **kapıyla birlikte eğitilmiş ağırlıklarda** |
| En bilgi verici ikincil | **C4 (kâhin-0)** p50 **23.78** (C0 + 7.27; H01 s0 21.32'nin **+2.46** üstü). C3 (kâhin-kar) yalnız +1.32, çünkü kapının kendi tam-karartma ağırlığı P3'te neredeyse temiz değerinde (IR 0.85, RGB 0.78) |
| Kırmızı bayrak | **0** (tavan a–d yok, plasebo yok). 1 uyarı: **n = 1** (kesin etiket H02b s1/s2 ile, kart kuralı) |
| Beklenti sapması | 4 (G_kar bandın 0.24 altı; C1 RGB karartma bandın 0.06 üstü; C2 karartma C1'den **iyi**, tahmin ters; C4 bandın 1.27 üstü). Hepsi aşağıdaki ölçümle açıklanıyor, arıza işareti yok → İNCELE gerekmiyor |
| Bütçe | 0 L4. Yerel ≈ 20 dk (kuyruk) + ≈ 2.5 dk (w̄ + birim) |

## 1. Ölçüm okuması (val, n = 1; seed 0)

| koşul | temiz | RGB kar. | IR kar. | kar. ort. | p30 | **p50** | p50 RGB-düştü / IR-düştü | FPPI temiz / p50 | p50 People / Car |
|---|---|---|---|---|---|---|---|---|---|
| C0 öğrenilmiş | 35.01 | 31.99 | 21.01 | 26.50 | 19.86 | **16.51** | 17.47 / 15.95 | 3.19 / 0.61 | 24.6 / 45.4 |
| C1 w̄_temiz | 34.68 | 31.06 | **16.42** | 23.74 | 20.14 | **17.59** | 18.37 / 16.35 | 3.85 / 0.80 | 27.4 / 47.4 |
| C2 w ≡ 1 | 33.12 | 31.80 | 20.01 | 25.91 | 20.56 | **17.91** | 15.99 / 19.86 | 5.05 / 1.48 | 32.0 / 49.8 |
| C3 kâhin-kar | — | — | — | — | 21.18 | **17.83** | 18.67 / 17.52 | — / 0.64 | 25.8 / 48.4 |
| C4 kâhin-0 | — | — | — | — | 25.27 | **23.78** | 25.81 / 21.68 | — / 0.72 | 32.1 / 59.2 |
| H01 s0 (yerel) | 35.29 | 30.75 | 22.49 | 26.62 | 23.28 | **21.32** | 21.92 / 22.08 | 3.24 / 1.11 | 39.3 / 52.7 |

H01 gürültü düzeyi (n = 3, Colab): p50 20.54 ± 0.70, IR kar. 22.38 ± 0.27, RGB kar. 31.06 ± 0.32, temiz 35.03 ± 1.38. C0–C4 aynı ağırlığın deterministik
çıkarım varyantları. Aralarındaki farkta eğitim gürültüsü yok. Seed gürültüsü yalnız s1/s2 ile ölçülür.

**Kart ölçüleri (betik, `h09_gate_intervention.json`):**

| ölçü | tanım | ölçülen | ön-kayıtlı beklenti | |
|---|---|---|---|---|
| **R_p50** | [p50(C1) − p50(C0)] / [p50(H01) − p50(C0)] = 1.075 / 4.810 | **0.224** | −0.2 … +0.3 | ✔ (kartın parantez içi "\|Δ\| < 1.0" açıklaması 1.075 ile sınırda aşıldı. Kart kendi içinde tutarsız: 0.3 × 4.81 = 1.44. Etikette R kullanılır) |
| **G_kar** | kar. ort.(C0) − kar. ort.(C1) | **+2.76** | +3 … +10 | ✘ (0.24 altında) |
| ↳ IR kar. C1 | | 16.42 | 12 … 18 | ✔ |
| ↳ RGB kar. C1 | | 31.06 | 27 … 31 | ✘ (0.06 üstünde) |
| **E_IR** | IR kar.(C1) − IR kar.(H01) | **−6.07** | −10 … −4 | ✔ |
| **O** | p50(C3) − p50(C0) | **+1.32** | 0 … +6 | ✔ |
| C2 temiz | C2 − C0 | −1.89 | −0.5 … −3 | ✔ |
| C2 karartma | "C1'den de kötü" | 25.91 > C1 23.74 (G_kar(C2) +0.59) | C1'den kötü | ✘ **ters** |
| C4 | p50(C4) − p50(C0) | **+7.27** | −2 … +6 | ✘ (1.27 üstünde, yukarı) |

## 2. Kırmızı bayrak taraması

| denetim | ölçülen | sonuç |
|---|---|---|
| Tavan (a): C0 yerel ↔ Colab, temiz ve p50 | −0.0004 / +0.0001 (öteki senaryolar ≤ 0.0062). H01 ref ↔ Colab p50 +0.0051 | ✔ (aşama 2 kapısı GEÇTİ) |
| Tavan (b): C3 p50 > 31.0 ya da tutma > 0.95 | 17.83; tutma 17.83 / 35.01 = 0.51 | ✔ |
| Tavan (c): C1 bir senaryoda > C0 + 3 **ve** temiz > C0 + 1 | C1 temiz −0.33 (iyileşme yok) | ✔ |
| Tavan (d): w̄ örnekleminde val/test kimliği | kesişim 0/0/0/0 (assert) | ✔ |
| Plasebo (müdahale devreye girmedi) | C1–C4 p50 C0'dan farklı. Uygulanan w: C1 sabit (k21 0.792/0.898 …), C2 tam 1.0, C3/C4 değişen hücre oranı p50 0.446/0.446/0.679 | ✔ |
| Kanca katmanı | 3 katman (21/22/23), param 4.491.608 (H02 ile aynı) | ✔ |
| n | n = 1 | **uyarı**: kart n = 1'de "tanısal" etiketi önceden tanımlıyor. Kesin etiket H02b (s1, s2) sonrası |
| C4 "görülmemiş kadar iyi" mi? | Kartta C4 için tavan yok. C3'ün tavanıyla kıyas: 23.78 ≪ 31.0, tutma 0.68 ≪ 0.95. Ayakta kalanın tek modeli aynı karelerde 29–30 (hata-analizi §4) | bayrak değil (gerekçe §4c) |

**Maske aritmetiği (C3/C4 hizası, bağımsız denetim):** p50'de P3 ve P4'te değişen hücre oranı 0.446. Şerit 16 satır, P3/P4 adımı 8/16, yani hücreler şeritle hizalı.
Bu yüzden oran ≈ 0.5 × (dolgu dışı pay) bekleniyor. P5'te (adım 32) bir hücre iki şerit kapsıyor. Eşik 0.5'te hücre, şeritlerden en az biri kayıpsa seçiliyor:
beklenen 1 − 0.5² = 0.75. Ölçülen 0.68. p30'da beklenen 1 − 0.7² = 0.51, ölçülen 0.45. Kenar ve dolgu payıyla tutarlı. Maske hizasızlığı işareti yok.

## 3. Aşama 3 kuralları (beklenti.json; son aşama olduğu için elle)

| kural | bulgu | |
|---|---|---|
| sonlu | tüm değerler sonlu | ✔ |
| kollar_farkli | C0 16.511 / C1 17.586 / C2 17.910 / C3 17.831 / C4 23.783 | ✔ |
| min_kosum 5 | 5 + H01 ref | ✔ |
| aralik C3 ∈ [0, 31.0] | 17.83 | ✔ |
| aralik H01 ref ∈ [21.266, 21.366] | 21.321 | ✔ |
| ikincil val_tutma p50 ≤ 0.95 | C0 0.47, C1 0.51, C2 0.54, H01 0.60 | ✔ |

## 4. Teşhis — sonuç ne diyor?

**(a) Kart kuralı: HİÇBİRİ (n = 1, tanısal).** AZ (aktif zarar) önceden beklendiği gibi zayıf. R_p50 0.22, yani kapının şeritli girdide yaptığı ağırlıklandırmayı
kaldırmak p50 açığının yalnız beşte birini kapatıyor. KY'nin sinyali de tam değil. Kapı kalkınca IR karartma −4.59 düşüyor (21.01 → 16.42), RGB karartma ise
yalnız −0.93. Ortalama G_kar 2.76, ön-kayıtlı 3.0'ın altında. p50 açığının büyük kısmı (≈ %70–78) çıkarım-zamanı herhangi bir küresel kapı ayarıyla (C1, C2)
geri gelmiyor. Açık, kapıyla birlikte eğitilmiş ağırlıklarda. Kartın HİÇBİRİ cümlesi tam olarak bunu söylüyor: "kapı parametrelerinin eğitime katılması
aşağı akışın öğrendiğini değiştiriyor".

**(b) C1–C2 karşıtlığı KY'nin önceden yazılan mekanizmasını da zayıflatıyor (ön-kayıtsız, sonradan okuma; n = 1).** Kartın KY mekanizması şuydu: C1'de "ölü" IR
öznitelikleri ≈ 2.4 kat büyük geçer ve aşağı akış bunu görmediği için düşer. IR karartmada val'de uygulanan ortalama w (P3/P4/P5, `h09_ayar.json`):

| IR karartma | ölü IR w | ayakta RGB w | IR kar. mAP50 |
|---|---|---|---|
| C0 öğrenilmiş | 0.89 / 0.44 / 0.44 | **1.08 / 1.11 / 1.01** | 21.01 |
| C1 w̄_temiz | 0.90 / 0.91 / 0.79 (P4/P5'te C0'ın ≈ 2.1 / 1.8 katı) | **0.79 / 0.72 / 0.63** (C0'ın 0.73 / 0.65 / 0.62 katı) | 16.42 (−4.59) |
| C2 w ≡ 1 | 1.00 / 1.00 / 1.00 (C0'ın 1.1 / 2.3 / 2.3 katı) | **1.00 / 1.00 / 1.00** (C0'ın 0.93 / 0.90 / 0.99 katı) | 20.01 (−1.00) |

C2'de ölü IR, C1'dekinden de büyük geçiyor. Buna rağmen düşüş yalnız −1.0. C1 ile C2'yi ayıran şey esas olarak ayakta kalan RGB'nin genliği (C1'de 0.6–0.7 kat).
Yani tam karartmada kapının işe yarayan eylemi büyük olasılıkla **ölü modaliteyi bastırmak değil, ayakta kalanı ≈ 1.0–1.1'e yükseltmek** (temizde 0.65–0.80).
Aşağı akış, bastırılmamış ölü IR'ye büyük ölçüde dayanıklı. Bu, KY'nin "aşağı akış sıfır-bölge dayanıklılığını öğrenmedi" kolunu zayıflatıyor.
RGB karartmada aynı desen daha küçük: ayakta IR C0 1.03/1.14/0.99, C1 0.90/0.91/0.79 (0.8 kat) → −0.93. C2 1.0 → −0.19.
**Sınır:** bu, iki koşulun karşılaştırmasından çıkan bir okuma. Ayrıştıran tek-değişkenli test yapılmadı (§5'teki H09b önerisi).

**(c) C4 (kâhin-0) H01'i geçiyor: arıza değil, bilgi.** Kayıp hücrelerde düşen modalitenin ağırlığı tam 0'a çekilince p50 23.78 (+7.27). Bunun +2.46'sı H01 s0'ın üstünde.
Kazanç asıl RGB-düştü karelerinde: 25.81 (H01 21.92). IR-düştü 21.68 ≈ H01 22.08. Sınıf deseni tekdüze değil: Car 59.2 (H01 52.7), People ise 32.1 (H01 39.3).
Sızıntı ya da maske hatası olsaydı her iki sınıfta da sıçrama beklenirdi. Açıklama: kâhin kayıp yerini veriyor (H01'in bu bilgisi yok) ve kesin sıfır, H02'nin kapısının
eğitimde ürettiği düşük w bölgeleriyle (temizde w_min 0.01–0.12) aynı rejimde.
C3'ün küçük kalması (+1.32) C4 ile çelişmiyor. C3'ün koyduğu değer, kapının kendi tam-karartma ortalaması w̄_kar. Bu değer P3'te neredeyse hiç bastırma değil
(IR 0.85, RGB 0.78; C0'ın p50'deki 0.81 / 0.74'ünden bile yüksek), P4/P5'te ancak 0.36–0.55. Dolayısıyla kâhin etiketi "ARA"nın anlamı şu:
"aşağı akış yerel bastırmayı kullanamıyor" (YETERSİZ) **değil**. Kapının kendi bastırma düzeyi, özellikle P3'te, yerel kullanım için zayıf.
**Eksik kontrol:** aynı kâhin-0 H01'e (kapısız Concat, katman 21–23) uygulanmadı. C4'ün kazancı H02 ağırlıklarına özgü mü, yoksa her ağın kâhin konum bilgisinden
aldığı genel kazanç mı, ayrılamıyor. Bu yüzden C4'ten "H02'nin aşağı akışı H01'den kapasiteli" sonucu **çıkarılmaz**.

**(d) Sınıf düzeyi (ikincil).** H02'nin p50 açığı büyük ölçüde People'da: H01 39.3 → C0 24.6 (−14.7). Car'da açık −7.3. Hiçbir müdahale People'ı H01'e
getirmiyor (en iyi C4 32.1 ve C2 32.0). IR karartmada C1'in kaybı da People ağırlıklı (29.9 → 14.4).

**(e) FPPI (ikincil, kartın sorusu).** p50 FPPI C0 0.61 → C1 0.80, C2 1.48 (H01 1.11). Kapı nötrlenince tespit sayısı geri geliyor ve kapı temizde de
yanlış pozitifleri bastırıyor (C2 temiz FPPI 5.05, C0 3.19). C2'nin temiz −1.89'u bu bastırmanın kaybı.

## 5. Sonraki adım önerisi

1. **Kesin etiket için H02b (s1, s2) sonrası aynı kuyruk** (ONCELIK: H02-tamamlama "H09'u n = 3'e çıkarır"). Her yeni best.pt için önce `wbar` (anahtar = run id),
   sonra C0–C4 + H01 s1/s2 referansı. Yerelde ≈ 2 × 20 dk, 0 L4. Etiket `ozet --seedler 0,1,2` ile. KY'nin 3/3 seed koşulu (G_kar > 0) o zaman devreye girer.
   G_kar'ın 3.0'a 0.24 uzaklığı, n = 3 ortalamasının etiketi KY'ye çevirebileceği anlamına geliyor. s0 etiketi bu yüzden kesin değil.
2. **İsteğe bağlı H09b (yeni ön-kayıt, bu kart değişmez; yerel, ≈ 15 dk):** (i) C5 = yalnız ölü modalite w̄_temiz, ayakta kalan öğrenilmiş. (ii) C6 = yalnız ayakta kalan
   w̄_temiz, ölü öğrenilmiş. İkisi de IR/RGB karartmada. §4b'deki "ayakta kalanın genliği" okumasını tek değişkenle ayırır. (iii) **H01 + kâhin-0** (kapısız Concat'e
   aynı maske, katman 21–23). §4c'deki C4 kazancının H02'ye özgü olup olmadığını ayırır. Kâhin-0 H01'de de +7 civarı verirse C4 yalnız bir üst sınırdır.
   Vermezse H02'nin aşağı akışı yerel sıfırı kullanmayı öğrenmiştir. Eksik olan yalnız bu sıfırı üreten sinyaldir (H05/H06 gerekçesi).
3. H09'un kendisi bir tur kartı değil. TUT/ÖLDÜR yok. Durma sayacına girmez.

## 6. H06 için çıkarım (H06'nın beklentisini değiştirmez, yalnız yorum)

H06 kartı paket alt ucunu (−3.0) "H02'deki kısa yolun yerel ölçekte de sürmesi"ne bağlıyor ve "SİNYALDEN BAĞIMSIZ ZARAR" dalını "H09'un kısa yol sonucuyla birlikte" okuyor.
H09 s0 kısa yolu **doğrulamadı** (HİÇBİRİ, sınırda, n = 1). Daha önemlisi, H02'nin p50 açığının çoğunun çıkarım-zamanı kapı davranışında değil, **kapıyla birlikte
eğitilmiş ağırlıklarda** durduğunu gösterdi (R_p50 0.22, C2 0.29). Yani H06'nın SİNYALDEN BAĞIMSIZ ZARAR dalı mekanizma olarak hâlâ açık: kapının eğitime katılması,
eğitim sinyali ne olursa olsun aşağı akışın öğrendiğini değiştirebilir. H06'nın faktöriyel I_kapı'sı bunu ayırt edecek tek ölçü olarak kalıyor.
İki okuma notu: (1) H06'nın mekanizma oranı (düşen modalitenin kayıp/sağlam w'si) yalnız bastırmayı ölçüyor. H09 §4b, tam kayıpta kapının işe yarayan eyleminin
**ayakta kalan modaliteyi yükseltmek** olabileceğini gösteriyor. H06 kapı haritası okunurken kayıp şeritlerde ayakta kalanın w'si de raporlanmalı (karar dışı).
(2) H06'nın ablasyon (2)'si kâhin olarak w̄_kar kullanıyor. H02'de bu değer P3'te neredeyse bastırma değildi, kâhin bu yüzden zayıf kaldı (O +1.32, kâhin-0 ise +7.27).
H06'nın kendi w̄_kar'ı P3'te de düşük değilse aynı tavan etkisi oluşur. Ablasyon (2) yanına kâhin-0 (w_düşen = 0) karar dışı bir ek satır olarak koşulabilir.
Bunun sonradan eklenen bir analiz olduğu belirtilmeli. H06'nın beklentileri, eşikleri ve kararı bunlardan etkilenmez.

## 7. Öğrenilen (başarısız denemeler tablosu, H02 satırına ek)

"H02'nin dilim kaybındaki geri düşüşü (p50 −4.8) çıkarım-zamanı kapı davranışından gelmiyor. Kapının girdi-bağımlılığı kaldırılınca açığın %22'si,
kapı nötrlenince %29'u geri geliyor. Geri kalanı kapıyla birlikte eğitilmiş ağırlıklarda (tanısal, n = 1, ön-kayıtlı etiket HİÇBİRİ).
Tam karartmada aşağı akış kapıya kısmen bağımlı: kapı kalkınca IR karartma −4.6. Ama bu bağımlılık ölü modalitenin bastırılmasından çok ayakta kalanın
yükseltilmesinden geliyor gibi görünüyor. Kayıp yeri bilinip düşen modalite yerelde sıfırlansa aynı ağırlıklar p50'de 23.8'e çıkıyor (H01 21.3).
Kapının kendi tam-kayıp ağırlığı ise yerel uygulanınca yalnız +1.3 kazandırıyor."

## 8. Arıza tablosu önerisi

Yok. Aşama 2 GEÇTİ, aşama 3 kuralları tuttu. Beklenti sapmaları (§1) ölçümle açıklandı. Geçersiz koşum yok. Günlüğe yalnız tur satırı eklendi.

## 9. Tekrar üretim

```
PY=env/.venv/Scripts/python.exe   # PYTHONIOENCODING=utf-8
$PY ../../tools/kosum.py --kok . durum            # k4-h09 6/6 BİTTİ rc=0
$PY scripts/analysis/h09_gate_intervention.py ozet --seedler 0                         # → results/analysis/h09_gate_intervention.json (etiket, kâhin, tavanlar)
# uygulanan w (§4b): runs/<C0|C1|C2 koşumu>/h09_ayar.json → mudahale_ozet[senaryo][katman].w_{rgb,ir}_ort_uygulanan
# w̄: results/analysis/h09_wbar.json [20261208-051836_yolov8_dual_kapi_s0] (temiz / kar / kar_kalan)
```
