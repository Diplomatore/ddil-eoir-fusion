# Tahlil — H14 aşama 0 (zamansal-kopya kâhin kapısı) · deney-tahlilci · 2026-12-09

**Girdiler:** `hypotheses/H14.md` (üst kısım ön-kayıt, satır 13 adım 3, satır 51 "Açılmadı"; Sonuç bölümü), `results/analysis/h14_asama0.json`,
`results/analysis/h14_komsu_istatistik.json`, `results/beklenti-k4-h14-a0-asama{1,2,3}.md` (3/3 GEÇTİ), `results/analysis/h11_padding.json`,
`results/analysis/h13_kahin_dolgu.json`, `hypotheses/H15.md`, `hypotheses/ONCELIK.md` (Holm §K.1).
**Bu tahlilde üretilen (yeniden üretilebilir):** `scripts/analysis/h14_gf_T.py` → `results/analysis/h14_gf_T.json` (GF ∪+NMS / WBF T satırı,
`gec_fuzyon.py` parametreleri değişmeden; H01 − GF farkı ayrıca homojen preds hattında). Test kümesine dokunulmadı.

---

## 1. Etiket: **AÇILMADI** (kart satır 51, aşama 0 dalı) — resmî kayıt

| koşul (kart satır 13) | ölçülen | durum |
|---|---|---|
| Adım 1: H13 ∈ {BAĞIMSIZ, ARA} ∧ max(Δ̄_K0(G), Δ̄_K0(S)) ≥ 2.15 ∧ tavan yok | DOLGUDAN BAĞIMSIZ; max = 3.82 (gri); tavan 0; kanca K0 (KR ÜSTÜN tutmadı) | sağlandı |
| Adım 2: kullanıcı onayı (T senaryosu) | 2026-12-09 ~08:40 | sağlandı |
| Adım 3: Δ̄_kâhin(T) ≥ 2.15 (aşama 0, n = 3) | **−0.51** (sd 0.79; s +0.19 / −0.34 / −1.37; 1/3 pozitif) | **tutmadı** |

- Satır 51'in koşulu "aşama 0 < MDE" birebir gerçekleşti → kart etiketi **AÇILMADI**. Bu bir ÖLDÜR değildir: B_T / C_T hiç ölçülmedi,
  kör kestirici sınanmadı. Kayıt dili: "H14 ön-kayıtlı açılma kapısında durdu; kör kestirici eğitilmedi".
- Kapı yalnız "anlamlı değil" değil, **MDE büyüklüğünde bir kazancı dışlıyor**: Δ̄ için %95 t-GA (df 2) **[−2.48, +1.46]**, üst sınır 2.15'in altında.
  Eşli t p ≈ 0.38. Preds hattında bağımsız yeniden hesap: Δ̄ = −0.55 (+0.17 / −0.42 / −1.39) → metrik hattından bağımsız aynı sonuç.
- Payda koruması (Δ_kâhin < 1.0) da tutmadı → C_T tanımsız; kart bunu ayrıca açılmama gerekçesi olarak yazmıştı.
- Bütçe: 0 L4 harcandı; plan 6.6 L4-sa (tavan 7.3) serbest kaldı. Durma sayacına girmez (keşif kartı).
- Önceden yazılı makale cümlesi (satır 13): "Zamansal gizlemede kayıp konumunu bilmek kazandırmıyor: iletim yan bilgisinin değeri gizleme türüne bağlı."
  **Bu cümle olduğu gibi kullanılmamalı** (bkz. §4, I-1): ölçülen şey "konumu bilmek" değil, "konumu H13'ün K0 kancasıyla kullanmak".

## 2. Dolgu merdiveni tablosu (val, paket ort. mAP50, n = 3, ort ± sd)

| dolgu | H01 + noop | H01 + K0 (kâhin) | Δ_kâhin | taban dual | RGB-only | IR-only | GF ∪+NMS | GF WBF | H01 − GF∪NMS (homojen preds) |
|---|---|---|---|---|---|---|---|---|---|
| sıfır | 21.63 ± 0.70 | 27.24 ± 1.01 | **+5.61** | 15.98 ± 0.93 | 12.96 | 18.81 | 25.82 ± 2.84 | 25.88 | −4.90 ± 3.49 (0/3 > 0) |
| gri | 23.78 ± 0.65 | 27.60 ± 1.13 | **+3.82** | 20.35 ± 0.20 | 15.84 | 19.75 | 27.25 ± 1.78 | 27.41 | −4.24 ± 2.33 (0/3) |
| önceki satır | 27.39 ± 0.57 | 29.58 ± 1.11 | **+2.19** | 24.45 ± 0.55 | 16.87 | 21.89 | 27.39 ± 1.43 | 27.94 | −0.61 ± 1.48 (1/3) |
| zamansal kopya (T) | 31.39 ± 0.76 | 30.88 ± 1.44 | **−0.51** | koşulmadı | 21.63 | 26.55 | **28.36 ± 1.57** | 29.65 ± 1.44 | **+2.55 ± 1.85 (3/3)** |

Kaynak: sıfır/gri/satır `h11_padding.json` + `h13_kahin_dolgu.json`; T `h14_asama0.json` + `h14_gf_T.json`. H01 temiz (3 seed) 35.03.
GF seed değerleri T: ∪+NMS 26.56 / 29.05 / 29.47; WBF 27.98 / 30.50 / 30.46.
**Hat notu:** GF ve son sütun güven ≥ 0.01 kesimli preds dosyalarından; model sütunları metrics hattından (preds 0.3–0.9 puan düşük; H01 T preds 30.91).
H01 − GF farkı bu yüzden yalnız homojen hatta verildi (metrics − preds karışık fark T'de +3.03, şişirir). Taslağın genel hat notu (satır 169) ile tutarlı.

**Mekanizma (H13 kartında önceden yazılı cebir, yeni varsayım yok):** Δ_K0(f) = Δ_K0(0) + E_f − D_f(H01).

| f | D_f(H01) (taban iyileşmesi) | E_f (kâhin uç nokta kayması) | Δ_K0(f) |
|---|---|---|---|
| gri | +2.15 | +0.36 | +3.82 |
| satır | +5.76 | +2.34 | +2.19 |
| T | **+9.76** | +3.64 | −0.51 |

Gizleme kayıp şeride kullanılabilir içerik koydukça H01'in kendisi toparlanıyor (T'de temize göre yalnız −3.6 puan, tutma 0.90). K0 kayıp hücreleri füzyon
noktasında sıfırladığı için bu içeriği atıyor; uç noktası tabandan yavaş yükseliyor. p30'da üç seed'de de zarar (−0.85 / −0.85 / −1.54) bu okumayla tutarlı:
az kayıpta içerik atmanın bedeli baskın. Kâhinin T'de "kaybedecek açığı" zaten en çok ≈ 3.6 puan; MDE 2.15, bu açığın %60'ını geri almayı isterdi.

## 3. Holm ailesi {H05, H07, H14} — m kararı (öneri; karar şef/kullanıcı)

**Öneri: m = 3 kalır, H14 p ≡ 1 (reddedilmemiş) olarak sayılır.** H14 aileden çıkarılmaz.

Gerekçe:
1. **Ön-kayıt metni:** kart satır 28 ailenin ekini "H07'nin kuralını sıkılaştırır (m büyür), gevşetmez" diye bağladı. H14'ü şimdi çıkarmak m'yi 3 → 2 yapar
   ve H07'nin Holm eşiğini 0.0167 → 0.025'e **gevşetir**. Çıpa ilkesi: eşik sonuç yönünde gevşetilmez.
2. **Zamanlama:** H07 kısmen görüldü (Kol N s0–s2, tanı kolu, Kol D s0 val 36.67). Aile tanımını H07 verisi görüldükten sonra küçültmek, sonuç-bağımlı bir
   seçim sayılır. Ek, H07'nin hiçbir sonucu görülmeden yapılmıştı; geri alınması aynı korumaya sahip değil.
3. **Emsal tutarlılığı:** H05 öldü ve ailede "p = 1 kabul" olarak kaldı. Aynı muamele H14'e: koşulmamış/kapıda durmuş test = reddedilmemiş hipotez.
   Bu, önceden belirlenmiş seri kapı (gatekeeping) yapısıyla da uyumlu: kapı kapanınca alt hipotez reddedilemez, α başka teste aktarılmaz.
4. **Bedel küçük ve şeffaf:** pratikte yalnız H07 ΔK için Holm eşiği p < 0.0167 (m = 3). H07 p'si (0.0167, 0.025] aralığına düşerse "m = 2'de geçerdi"
   yalnız duyarlılık notu olarak yazılır; Özet'teki etiketi belirlemez. Holm şartının ikinci kolu (blok-bootstrap GA 0'ı dışlar) değişmez.
   Tutmayan sonuç kart etiketini kaybetmez, gövdeye "keşifsel" diye girer (ONCELIK satır 105).

Alternatif (önerilmez): m = 2 ("test edilmeyen hipotez aileye girmez" okuması). Genel istatistik pratiğinde savunulabilir, ama burada ön-kayıtlı metne ve
H07 kısmi verisi görüldükten sonraki zamanlamaya aykırı.

## 4. Makale cümlesi (abartısız) ve sınırlılık

**Önerilen sonuç cümlesi (Bulgular):**
> Kayıp şeritler sıfır, sabit gri, önceki satır ve komşu kareden konumdaş kopya ile gizlendiğinde, kayıp konumunu bilen kâhin kancasının (düşen modalitenin
> kayıp hücrelerini füzyon noktasında sıfırlama) dropout'lu modele kazancı sırasıyla +5.61, +3.82, +2.19 ve −0.51 mAP50 oldu (val, n = 3; son değer için
> %95 GA [−2.48, +1.46]). Gizleme kayıp şeride kullanılabilir içerik koydukça modelin kendisi toparlanıyor ve aynı içeriği atan kâhin kancasının payı
> kapanıyor. Kayıp konumu bilgisinin bu biçimde kullanılmasının değeri, alıcının uyguladığı gizlemeye bağlı.

**Sınırlılık cümlesi (kısa, koz vermeyen):**
> Zamansal kopya bir vekil gizlemedir: komşu kare bozulmamış varsayıldı ve M3FD kareleri videodan seyrek örneklendiği için komşular arası değişim
> sabit kare hızlı bir akıştakinden büyüktür (komşu pHash medyanı 8/64, rastgele çift 30; komşuların %9–10'u özdeş). Ölçüm tek kâhin kancasıyla (K0)
> yapıldı; gizlenmiş içeriği koruyan başka bir kullanım biçimi sınanmadı.

Kurulmayacak cümleler: "kayıp konumunu bilmek gerçekçi gizlemede işe yaramaz" (yalnız K0 ölçüldü); "kör kestirici başarısız" (H14 eğitilmedi);
"zamansal gizleme kâhini gereksiz kılar" (vekil gizleme, tek veri kümesi).

## 5. H15 (gerçek kodek) bu tabloya nasıl bağlanır — okuma kuralı (H15 sonucu görülmeden yazıldı)

H15 kartı kâhin K0'ı ikincil ölçü olarak zaten taşıyor (R_KM^U, R_KM^Z; ablasyon (3) K0 ↔ Kp; maske kodek bit akışından türetilebilir, tavan (b)).
Bağlantı önerisi:

1. **Tabloya iki satır eklenir:** U (FFmpeg uzamsal gizleme, `guess_mvs+deblock`) ve Z (kod çözücünün zamansal gizlemesi, Kol Z düşmediyse). Aynı sütunlar:
   H01 noop, H01 + K0, Δ_kâhin, taban dual, RGB/IR-only, GF ∪+NMS/WBF, H01 − GF (homojen). Satırlar D_f(H01) sırasıyla dizilir (x ekseni taban iyileşmesi,
   y ekseni Δ_K0) → tek "merdiven" figürü (sentetik 4 nokta + kodek 2 nokta).
2. **Okuma (eşik yeni değil, MDE 2.15 ve H13 cebiri):**
   - Δ̄_K0(U) ≥ 2.15 → iletim yan bilgisi **gerçek uzamsal gizlemede** değerini koruyor; sentetik T'deki sıfırlanma "zamansal içerik" özgüdür.
     Bu durumda şef notundaki kodek-gizlemeli **H14b** (ayrı kart, kullanıcı kararı) gündeme gelir; açılma kapısı aynı MDE ile, H14 kartı değişmez.
   - Δ̄_K0(U) < 2.15 → "gizlemeye bağlılık" bulgusu gerçek kodekte de geçerli; H14b önerilmez.
   - Z satırı: Δ̄_K0(Z) < 2.15 ise T sonucu gerçek kod çözücüyle **tekrarlandı** (sentetik vekilin ana sınırlılığı daralır). Z ≥ 2.15 iken T < 2.15 ise
     fark, T'nin "komşu temiz" basitleştirmesine ya da Kol Z'nin farklı gizleme kararlarına atfedilir ve sınırlılığa yazılır; T yeniden yorumlanmaz.
   - E_f ve D_f(H01) her kodek satırı için de raporlanır; cebirin tuttuğu (Δ = Δ_0 + E − D) kontrol satırı olarak denetlenir.
3. **H01 − GF yönü:** sentetik merdivende sıfır/gri'de GF önde, T'de H01 önde (aşağıda I-2). H15'in U/Z satırları bu dönüşün gerçek kodekte de olup
   olmadığını gösterir; makaledeki "GF altında" cümlesinin kapsamı buna göre yazılır.

## 6. Kırmızı bayrak taraması (S / D / I)

**S (sayı sağlam mı):** temiz.
- Beklenti kapısı aşama 1–3 GEÇTİ; 13/13 rc 0. Bayt testi: 9 ana + 4 H11 ek senaryo eski ↔ yeni 0 fark; T 840 kare-senaryoda 0 ihlal; kayıp şerit
  piksellerinin %87'si özgünden farklı (senaryo gerçekten değişiyor, kopya ≠ özgün).
- Komşu eşleme dondurulmuş (sha256 `1d9a620e…`), komşu ≠ kendisi, aynı segment, aynı boyut, val dışı komşu 0.
- Δ_kâhin(T) metrics ve preds hatlarında aynı (−0.51 / −0.55). GF T değerleri tek-modalite koşumlarının kendi metrics.json'ıyla tutarlı sapmada
  (preds − metrics: RGB −0.35…−0.44, IR −0.28…−0.44; sıfır GF'de de aynı desen).
- Tek bozulma çekilişi (`bozulma_seed` 0): şerit gerçekleşmesinin varyansı örneklenmedi (H11/H13 ile aynı tasarım; seed varyansı model seed'inden).

**D (değişiklik devreye girdi mi):** temiz.
- K0 ≠ noop her seed'de (bit-aynı değil); p30'da tutarlı negatif → kanca etkin. `h13_c_oran_fark_maks` 0.0 → T maskesi ana senaryoyla aynı
  (kâhin doğru şeritleri biliyor). `h13_f_ihlal` 0, `h13_esleme_ihlal` 0, `h13_tp_tutarsiz` 0.

**I (yorum / ikincil):** 2 yorum bayrağı (karar değiştirmez, metin değiştirir).
- **I-1 (aşırı genelleme riski):** önceden yazılı cümle "kayıp konumunu bilmek kazandırmıyor" diyor; ölçülen yalnız K0 kancası. Cümle §4'teki gibi
  kancaya bağlanmalı. Beklentinin tersi değil: H13 kartı "taban kayması" mekanizmasını önceden yazmıştı ve cebir T'de birebir tutuyor → İNCELE gerekmez.
- **I-2 (taslak iddiasına dokunan yan bulgu):** H01 − GF∪NMS (homojen) sıfır −4.90 → gri −4.24 → satır −0.61 → T **+2.55** (3/3 seed pozitif; eşli
  t p ≈ 0.14; WBF'ye karşı +1.26, 2/3). Geç füzyonun paket kaybındaki üstünlüğü dolguya bağlı ve T'de yön dönüyor. Ham taslağın (ii) iddiası
  ("küçük ağda eğitimsiz geç füzyonun altında kalıyor, δ −3.46") sıfır dolgulu DDIL ortalamasına dayanıyor; paket ayağı için dolgu kaydı eklenmeli.
  T satırı H14 kartında betimleyici olarak önceden listelendi (satır 29); bulgu iddiası değil, kapsam notu. Anlamlılık yok, n = 3.
- **Vekil iyimserliği:** komşu temiz alındı ve %9–10 komşu özdeş → T, gerçek akıştakinden kolay bir gizleme olabilir; bu H01'in T değerini yukarı,
  kâhin kazancını aşağı çeker. Yön, sonucu (kazanç yok) zayıflatmaz ama genellemeyi sınırlar (§4 sınırlılık).

**Bayrak sayısı:** engelleyici 0 · yorum bayrağı 2 (I-1, I-2).

## 7. Sonraki adım ve bütçe görüşü

- H14: kapandı (AÇILMADI). H14b yalnız H15 U satırında Δ̄_K0(U) ≥ 2.15 çıkarsa ve kullanıcı isterse, ayrı kartla.
- İsteğe bağlı, 0 L4 (~10 dk yerel, betimleyici, ön-kayıtsız diye etiketlenir): **taban dual × T, s0–s2.** Merdiven tablosundaki tek boş hücre; H01|dual
  dropout kazancının T'de korunma oranını (R_T) verir ve H11'in "sıfır dolgu kazancın büyüklüğünü değiştirir" bulgusunu dördüncü dolguya uzatır.
  Karar etiketi üretmez. Şef uygun görürse k4-h14-a0 makinesiyle koşulur.
- L4: 6.6 L4-sa serbest. Sıra değişmez: H07-devam1 → H05b → K5. Yeni L4 kartı önerilmiyor.

---

## Ek — `taslak/ham-taslak.md` için önerilen güncelleme (şef uygular; tahlilci taslağı düzenlemedi)

**(a) §4.4 kutusunun (satır 145–157) yerine:**

> **4.4 Kör kayıp kestiricisi (ön-kayıtlı, açılmadı).** Kayıp maskesini görüntüden kestiren hafif bir baş (kör kestirici) planlandı ve ön-kayda alındı.
> Değerlendirmesi, eğitimde görülmeyen bir gizlemede yapılacaktı: kayıp şerit, aynı video segmentindeki komşu karenin aynı konumdaki pikselleriyle
> dolduruluyor (zamansal kopya). Eğitimden önce, ön-kayıtlı bir kapı bu gizlemede kapatılacak bir açık olup olmadığını ölçtü: gerçek kayıp maskesini
> bilen kâhin kancası dropout'lu modele kazanç sağlamadı (Δ = −0.51 mAP50; n = 3, %95 GA [−2.48, +1.46]). Eşik +2.15 idi. Kapatılacak açık olmadığı
> için kör kestirici eğitilmedi.[^h14]

**(b) §5.6 sonuna (H13 tablosunun altına) bir satır ve paragraf:**

Tablo 8'e satır: `| zamansal kopya | H01 + noop 31.39 | K0 kazancı −0.51 |` (ya da Tablo 8 dolgu sütunu olarak "zamansal kopya": K0 −0.51; diğer kollar ölçülmedi, "—").

> Kâhin kancasının kazancı dolgu gerçekçileştikçe azalıyor: sıfır +5.61, gri +3.82, önceki satır +2.19, zamansal kopya −0.51 (n = 3). Azalma kâhinin
> kötüleşmesinden çok modelin kendisinin toparlanmasından geliyor: zamansal kopyada dropout'lu model temiz başarımının %90'ını koruyor. Kanca kayıp
> hücreleri sıfırladığı için gizlemenin koyduğu kullanılabilir içeriği de atıyor. Bu yüzden kayıp konumu bilgisinin bu biçimde kullanılmasının değeri
> alıcının gizleme yöntemine bağlı. Zamansal kopya bir vekil gizlemedir: komşu kare bozulmamış varsayıldı ve M3FD kareleri videodan seyrek örneklendiği
> için komşu kareler arası değişim gerçek bir akıştakinden büyük. Gerçek kod çözücü gizlemesinde aynı ölçüm §5.x'te (H15).

**(c) Okuyucu notu (satır 3–10):** "H14 kararı için" notu kaldırılır; yerine tek satır: "H14 (kör kestirici) ön-kayıtlı aşama-0 kapısında durdu
(zamansal gizlemede kâhin kazancı −0.51 < 2.15); makale analysis/protokol makalesidir." Satır 20'deki dördüncü başlık adayı çıkarılır.

**(d) Katkı (ii) iddiası (satır 5) ve GF karşılaştırmasının geçtiği yer:** "geç füzyonun altında kalıyor" cümlesine kapsam eki:
"(sıfır dolgulu protokolde; paket kaybında bu fark dolguya bağlı: zamansal kopya gizlemesinde dropout'lu model geç füzyonun üstünde, +2.55, n = 3, anlamlı değil)".

**(e) Gelecek çalışmalar (satır 409) (i):** "Kayıp konumunun görüntüden kestirilmesi, gizlenmiş içeriği atmadan kullanan bir füzyon kancasıyla birlikte
(K0 zamansal gizlemede kazandırmadı)."

**(f) Başarısız/koşulmayan denemeler tablosu:** satır ekle — `| H14 kör kayıp kestiricisi | kör maske başı tutulmuş zamansal gizlemede kâhin açığını kapatır mı? |
ön-kayıtlı aşama-0 kapısı: Δ̄_kâhin(T) = −0.51 < 2.15 (n = 3) | kapatılacak açık yok; 0 L4 harcandı | H15 U satırına bağlı (H14b, kullanıcı kararı) |`.
