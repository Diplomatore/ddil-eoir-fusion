# Tahlil — H11 dalga 2 (dolgu duyarlılığı, n = 3: H01|dual, taban dual, tek-modalite, GF, H02 s0)

*deney-tahlilci · 2026-12-09 · Mod 2 (tur tahlili, analiz kartı) · yalnız CPU (GPU şefin kuyruklarında)*

**Girdiler:** `hypotheses/H11.md` (üst kısım ön-kayıt kopyasıyla birebir: `diff` ilk 55 satır boş; kopya `results/analysis/H11.onkayit-kopya.md` mtime 14:21:15, sha256 `6e6ceb3f…`),
`results/tahlil-H11-d1.md` (§4b dual öngörüsü), `hypotheses/BUDAMA.md` §2, `queues/k4-h11-d2(.beklenti).json` (14:46, dalga 2'nin hiçbir koşumu yokken), `k4-h11-d2-v2` (23:09, bayt-aynı),
`k4-h11-d2-v3` (23:25), `results/beklenti-k4-h11-d2-v2-asama2.md`, `WORKLOG.md` (arıza satırları 23:08, 23:24), `results/analysis/h11_padding.json` (şef, `ozet --dalga 2`, 23:54:49).
**Bu tahlilde üretilen (karar dışı, CPU):** `results/analysis/h11_d2_teshis.json` (`scripts/analysis/h11_d2_teshis.py`: bağımsız bayt/sızıntı denetimi, sınır basamağı, aktivasyon),
`results/analysis/h11_cift_bootstrap_h01_dual.json` (`scripts/analysis/h11_cift_bootstrap.py`: H01|dual seed-havuzlu blok-bootstrap).

**Koşumlar (yerel GTX 1650, val 420, `bozulma_seed` 0, hepsi rc 0):** sıfır referansları k4-h11-d2-v2 aşama 2 (`20261208-2309xx…2323xx_h11_*_ref_s*`, 12 koşum), ek dolgular k4-h11-d2-v3 (`20261208-2326xx…2350xx_h11_*_s*`, 12/12).
k4-h11-d2 (23:08) ortam arızası (rc 97, 0 değerlendirme) geçersiz, hiçbir sayı ondan alınmadı.

---

## 1. Ölçüm okuması (paket_f = ort(p30_f, p50_f), mAP50; D_f = paket_f − paket_0; n = seed sayısı)

| model | n | paket_0 | D_G ort ± sd [min, max] | D_S ort ± sd [min, max] | kart bandı D_G / D_S | FPPI p50 0 / G / S |
|---|---|---|---|---|---|---|
| H05 (sıfır blokla eğitildi) | 1 | 30.46 | −7.15 | −3.74 | −8…−1 / −9…−2 (içinde) | 2.34 / 1.51 / 1.55 |
| H01 (tam-kare sıfır dropout) | 3 | 21.63 | **+2.15 ± 0.32** [+1.80, +2.42] | **+5.76 ± 1.17** [+4.99, +7.11] | −3…+2 / −4…+2 (**üstünde**) | 1.46 / 1.35 / 1.63 |
| taban dual (sıfır görmedi) | 3 | 15.98 | **+4.36 ± 0.98** [+3.79, +5.50] | **+8.46 ± 0.79** [+7.72, +9.29] | −3…+3 / −4…+3 (**üstünde**) | 1.35 / 1.60 / 1.79 |
| RGB-only | 3 | 12.96 | +2.87 ± 0.93 [+2.32, +3.95] | +3.91 ± 1.35 [+2.40, +5.02] | −3…+3 / −4…+3 (D_S üstünde) | 1.92 / 1.32 / 1.56 |
| IR-only | 3 | 18.81 | +0.94 ± 0.54 [+0.32, +1.30] | +3.08 ± 0.74 [+2.24, +3.55] | −3…+3 / −4…+3 (sınırda) | 1.91 / 2.19 / 2.19 |
| GF ∪+NMS | 3 | 25.82 | +1.43 ± 1.06 | +1.57 ± 1.63 | −5…+1 / −5…+1 (ortalama üstünde) | — |
| H02 s0 | 1 | 18.18 | +4.93 | +8.84 | −3…+2 (**üstünde**) | 0.61 / 1.00 / 1.35 |

**14 model-seed'in 13'ünde D_G > 0 ve D_S > 0.** Tek istisna, eğitimde sıfır bloğu gören H05 (n = 1). Sıra her modelde sıfır < gri < önceki satır, H05'te tersi.
Kart bantlarının ortak öncülü ("üç dolgu sıfır görmemiş modeller için eşit derecede dağılım dışı", merkez 0) **ölçümle yanlışlandı**. Bantlar kural değil. Kural etkisi tavan (f) üzerinden (§2–3).

## 2. Kırmızı bayrak taraması

| tavan | bulgu | durum |
|---|---|---|
| (a) sıfır ref ↔ kendi `metrics.json` ≤ 0.01 | 36 hücrenin 3'ünde aşım: RGB s1 p30 −0.050, IR s2 p30 −0.034, dual s2 p50 −0.038 (+ d1'deki H05 s0 p50 0.018) | **Tetiklendi → teşhisle KAPANDI** (aşağıda) |
| (b) bayt-aynılık | `h11_bayt_s0`: fark 0, `--oztest` geçti | temiz |
| (c) eşleme | her değerlendirmede kare başına `ek_esleme_denetle`: 13 model × 1.680 kare, ihlal 0, `tp_tutarsiz` 0. Bağımsız tekrar (§3 T1) de 0 | temiz |
| (d) tutma > 0.95 ya da p50 > temiz + 1 | en yüksek tutma 0.87 (H05 sıfır). Gerçekçi dolguda en yüksek p50 / temiz: dual s0 satır 21.95 / 33.26 = 0.66 | temiz |
| (e) D_f(H05) − D_f(H01) > +2 | −9.38 / −8.73 (n = 1, s0) | temiz |
| (f) D_f(dual) > +5 | dual s0 S +8.38, s1 S +7.72, s2 G +5.50 / S +9.29 | **Tetiklendi → teşhisle KAPANDI** (§3) |

**Tavan (a).** (i) Özet, R ve D'yi **yerel** sıfır referansından hesaplıyor (kod doğrulandı: `cmd_ozet` → `paket(k, "sifir")` = `run_sifir` = yerel `h11_*_ref` koşumu; `ref_fark` yalnız tanı alanı). 14:57 şef kararı uygulanmış. Yeniden hesap gerekmiyor.
(ii) d1 emsalindeki preds testini üç hücrede tekrarladım. Kontrol olarak eşiğin **altında** kalan bir hücre de eklendi:

| hücre (Colab ↔ yerel) | fark | kutu > 0.1 | kutu > 0.25 | > 0.25 birebir ortak | ortak kutuda maks. skor farkı |
|---|---|---|---|---|---|
| RGB s1 p30 | −0.050 | 3421 / 3423 | 1913 / 1913 | %96.1 | 0.0012 |
| IR s2 p30 | −0.034 | 4038 / 4038 | 2736 / 2737 | %97.8 | 0.0016 |
| dual s2 p50 | −0.038 | 2651 / 2650 | 1751 / 1751 | %95.9 | 0.0016 |
| *kontrol: dual s0 p50* | *+0.002* | *2153 / 2154* | *1428 / 1426* | *%96.7* | *0.0014* |

İhlalli hücreler, eşiği geçen kontrol hücresiyle aynı profilde: ±1–2 eşik-yakını kutu, alt-piksel yuvarlama. Ağırlık ve bozulma bayt-aynı. Kök neden L4 ↔ GTX 1650 sayısal farkı, **arıza değil**.
Etkisi: Colab değerleri kullanılsaydı Δ̄_0(H01|dual) en fazla ≈ 0.02 oynardı, R ≈ 0.002 oynardı (eşiğe uzaklık 0.008, bkz. §4 notu). **Eşik 0.01 gevşetilmedi.**
*Not:* d1 tahlilinin öneri 4'ü (bu prosedürü koşumdan önce beklentiye yazmak) d2 beklentisine işlenmemişti (beklenti 14:46'da, d1 tahlilinden önce yazıldı). Bu yüzden kuyruk ikinci kez durdu (23:24). Dalga 3 / d4 beklentilerine **koşumdan önce** yazılması önerisi geçerli.

## 3. Tavan (f) teşhisi: uygulama hatası mı, gerçek etki mi?

Kartın gerekçesi: "eğitimde dolgu görmemiş modeli dolgu değişikliği bu kadar iyileştiriyorsa uygulama hatası". Aranacak hatalar: dolgunun şerit dışına ya da öteki modaliteye taşması, önceki-satır dolgusunun kayıp satırın **özgün** içeriğini sızdırması, ek senaryonun hiç uygulanmaması, ref/ek koşum karışması.

| test | ölçüm | sonuç |
|---|---|---|
| **T1 bağımsız bayt denetimi** (bu tahlil, `h11_d2_teshis.py`; bozulma.py'nin denetleyicisini kullanmadan) | 420 val × {p30, p50} × {gri, satır}, YOLO girdi ölçeği: şerit dışı piksel farkı 0, düşmeyen modalite farkı 0, gri ≠ 128 olan kare 0, satır kaynağı (üstteki son **sağlam** satır) uyuşmazlığı 0 | dolgu yalnız kayıp şeritte, sağlam şeritler bit-aynı |
| **T2 sızıntı** | satır dolgusunda kayıp satırın özgün içeriğine birebir eşit satır oranı **0.000** (p30 ve p50). Tek-modalite modelleri, kendi modalitesi düşen karelerde kayıp-şerit nesne duyarlılığı (p50, satır): RGB-only 0.017–0.024, IR-only 0.041–0.061 (sıfırda 0.000–0.002) | Kayıp şeritte özgün içerik yok. Sızıntı olsaydı bu duyarlılık temize yaklaşırdı |
| **T3 yerleşik plasebo** | Tek-modalite modeli, **öteki** modalitenin düştüğü karelerde (girdisi üç dolguda bayt-aynı): RGB-only IR-düştü p50 28.98 / 28.98 / 28.98 (s0; s1, s2 ve IR-only aynı desen), 12/12 hücre bit-eşit | Dolgu kaybın olmadığı yere etki etmiyor. Ref ve ek koşum aynı boru hattı |
| **T4 ek senaryo devrede** | dual satır p50 21.95 (temiz 33.26). Gri ↔ satır farklı. H05'te aynı kod D_G −7.15 veriyor | Ek senaryo temiz görüntü değil. Kod tüm modeller için aynı, işaret yalnız sıfırla eğitilen modelde ters |
| **T5 sınır basamağı** (girdi, düşen modalite) | kayıp bloğun üst/alt sınırında ortalama \|satır farkı\|: **sıfır 103–104**, gri 48.6–48.7, satır 7.5–8.3. Doğal ardışık satır farkı 4.1–4.3 | Sıfır, doğal kenarın ≈ 25 katı yatay basamak üretiyor (gri ≈ 12, satır ≈ 2 kat). Sıra D_f sırasıyla aynı |
| **T6 ilk-katman dağılım-dışılığı** (60 val karesi, p50, CPU; temiz kanal ortalaması/sapmasına göre kayıp-şerit konumlarında ort. \|z\|) | dual s0: temiz 0.63 · **sıfır 1.27** · gri 0.45 · satır 0.60. H01 0.63 / **1.30** / 0.39 / 0.60. H05 0.60 / **1.25** / 0.41 / 0.55. RGB-only 0.65 / 0.84 / 0.26 / 0.60. IR-only 0.61 / **1.39** / 0.58 / 0.59 | İlk katmanda yalnız sıfır dağılım dışı (\|z\| ≈ 2 × temiz; RGB-only'de 1.3 ×). Gri düşük aktivasyonlu düz bölge, satır temiz düzeyinde |
| **T7 sağlam satırlara bulaşma** (aynı kareler; sağlam şerit satırlarında göreli öznitelik sapması ‖F_f − F_temiz‖ / ‖F_temiz‖) | **dual s0** füzyon-sonrası P3 / P5: sıfır **0.91 / 1.33**, gri 0.77 / 0.90, satır 0.48 / 0.60. **H01** 0.82 / 1.20, 0.72 / 0.89, 0.50 / 0.68. RGB-only P5 1.97 / 1.25 / 1.03. IR-only 1.42 / 1.18 / 1.04. **H05: sıfır 0.52 / 0.57 < gri 0.71 / 0.81** (satır 0.49 / 0.58) | Sıfır görmemiş modellerde sıfır şeritler **sağlam** bölgelerin özniteliklerini en çok bozuyor. Sıfır blokla eğitilen H05'te sıra **tersine** dönüyor. mAP'teki tersinmenin (H05 D_G −7.15, diğerleri +) aktivasyon düzeyindeki karşılığı bu |
| **T8 nerede kazanılıyor** (dual, p50, IR-düştü, seed 0 / 1 / 2) | kayıp-şerit duyarlılığı sıfır 0.106 / 0.108 / 0.109 → satır 0.280 / 0.287 / 0.277. **Sağlam**-şerit 0.258 / 0.230 / 0.242 → satır 0.491 / 0.475 / 0.491. RGB-only sağlam 0.04–0.06 → 0.12–0.17, IR-only 0.08–0.09 → 0.18–0.26 | Kazancın büyük kısmı **sağlam** şeritlerde. Bu, d1 §4b'de H01 için görülen desenin aynısı ve sızıntıyla açıklanamaz (sızıntı kayıp şeridi düzeltirdi) |

**Karar: KIRMIZI BAYRAK (f) KAPANDI (teşhisle; eşik +5 gevşetilmedi).**
Gerekçe: uygulama hatası için önceden sayılan her yol ölçümle dışlandı (T1–T4). Büyük D_f'nin nedeni ölçüldü: sıfır dolgu, sıfırı eğitimde görmemiş her modelde ilk katmanda dağılım dışı tepki üretiyor (T6), sınırlarda doğal kenarın ≈ 25 katı yatay basamak yaratıyor (T5) ve bu bozulma alıcı alan üzerinden **sağlam** bölgelere taşınıyor (T7, T8).
Etki tek-modalite modellerinde de var (füzyonsuz, dolgu görmemiş). Düşen modalitenin kendi karelerinde RGB-only p30 3.1 → 14.3, IR-only 7.7 → 15.3 (s0). Paket ortalamasında D_f'nin küçük görünmesi, bu modellerde karelerin yalnız yarısının etkilenmesinden. Dual'de iki akış da etkileniyor, P3'te birleşip bulaşıyor.
Tavanın öncülü ("dolgu görmemiş model için üç dolgu eşit derecede dağılım dışı") yanlıştı. Bu sonradan ölçümle saptandı, literatürle değil. Destekleyici dış kanıt (dolaylı, sınıflandırma/yerelleştirme): Singh & Lee (ICCV 2017, Hide-and-Seek) gizlenen yamalarda **sıfır yerine veri ortalaması** kullanmanın, ağın eğitim ve test davranışını tutarlı tutmak için "kritik" olduğunu bildiriyor.
**Bant dışı değerler bulgu olarak raporlanır**, arıza olarak değil. "Sıfır dolgu, sıfır görmemiş modeller için en sert kısmi-kayıp gizlemesi" cümlesi (d1 §7 yan bulgu) **genelleşti** (§6).
*Kalan sınır:* T6–T7 60 karede, tek seed'de ölçüldü. Karar dışı, mekanizma kanıtı. Etiketlerde kullanılmadı.

## 4. Etiketler (kart "Karar kuralı", eşikler AYNEN; betik `etiket_kart` alanı)

Kırmızı bayraklar (a) ve (f) teşhisle kapandığı için `h11_padding.json`'daki "KIRMIZI BAYRAK — etiket yok" yazısı yerine kart etiketleri geçerli (d1'deki emsal).

### 4a. H05 | H01 (birincil): **ÇÖKTÜ — n = 1, tanısal** (değişmedi; dalga 3 = H05 s1/s2 yok, BUDAMA)

### 4b. H01 | dual (ikincil, n = 3, seed-eşli): **ARA**

| seed | Δ_0 | Δ_G | Δ_S | R_G | R_S |
|---|---|---|---|---|---|
| 0 | +5.61 | +4.04 | +2.22 | 0.720 | 0.395 |
| 1 | +4.57 | +3.20 | +3.96 | 0.701 | 0.867 |
| 2 | +6.76 | +3.06 | +2.66 | 0.453 | 0.393 |
| **seed-eşli ort.** | **+5.65** | **+3.43** | **+2.94** | **R̄_G 0.608** | **R̄_S 0.522** |

- KORUNDU: iki dolguda R ≥ 0.6 **ve** Δ ≥ 2.15 **ve** 3/3 seed Δ > 0 → R_S 0.522 < 0.6 → **hayır**. Δ koşulu (3.43 / 2.94 ≥ 2.15) ve 3/3 seed pozitifliği **sağlanıyor**.
- ÇÖKTÜ: iki dolguda R < 0.3 → **hayır**. → **ARA.** Alt not yok (DÜZLÜK: R_G ≥ 0.6 ama R_S 0.522 ≥ 0.3).
- **Eşiğe yakınlık notu (yalnız not):** R̄_G = 0.608, 0.6'ya 0.008 uzak. Tavan (a) farkı ≈ 0.002 oynatır, etiketi değiştirmez. R_S de 0.6'ya 0.078 uzak.
- Bant: R_f 0.3…1.1 (merkez 0.7) → **içinde**. Önsel P(KORUNDU) ≈ 0.50.
- **Karar dışı blok-bootstrap** (10 sahne bloğu, 2.000, rng 0, aynı blok örneği üç seed'e; preds düzeyi AP; seed gürültüsünü ölçmez): nokta Δ_0 +5.50 · Δ_G +3.32 · Δ_S +2.88 · R_G 0.604 · R_S 0.525 (COCO değerinden < 0.01 farklı). GA95: Δ_0 [+4.33, +8.36] · Δ_G [+0.73, +5.21] · Δ_S [+1.15, +5.26] · R_G [0.15, 0.76] · R_S [0.21, 0.73]. P(R_G ≥ 0.6) 0.49, P(R_S ≥ 0.6) 0.16, P(R_G < 0.3) 0.03, P(R_S < 0.3) 0.08. **Etiket olasılığı (R ve Δ koşulları; seed-pozitiflik hariç): ARA 0.88 · KORUNDU 0.10 · ÇÖKTÜ 0.01.** Yani ARA sahne örneklemesine sağlam. R_G'nin 0.6'nın hangi tarafında olduğu ise değil (P ≈ 0.49). Etiket R_S tarafından belirleniyor.
- Okuma: H01'in tabana göre paket kazancı gerçekçi dolguda **yarıdan biraz fazla** korunuyor (gri %61, satır %52). Kazancın ≈ %40–48'i sıfır dolguya bağlı.
  Kart dalı ("H01|dual herhangi bir etiket"): paket satırlarına dipnot. ÇÖKTÜ olmadığı için H01'in DDIL iddiası paket ayağını korur, ama paket Δ'sı **gerçekçi dolgularla da** raporlanır: +3.4 / +2.9 (sıfırda +5.6).

### 4c. H02 | H01 (betimleyici, n = 1): Δ̄_0 = −4.12 ≤ +1 → R hesaplanmaz. Δ_G −1.41, Δ_S −0.27
H02 s0'ın sıfır dolgudaki paket açığı gerçekçi dolguda büyük ölçüde kapanıyor. H02 kararı (ÖLDÜR, n = 3, tahlil-H02b) bundan etkilenmez: karar DDIL Δ̄ ile verildi, s0'ın "ters" paket etkisi n = 3'te zaten tekrarlanmadı.

## 5. Mekanizma: H01'in dual'e üstünlüğü hangi şeritte kalıyor? (p50, H01 − dual duyarlılık farkı, seed ortalaması)

| dolgu | kayıp şerit | sağlam şerit |
|---|---|---|
| sıfır | +0.111 | +0.108 |
| gri | +0.060 | +0.021 |
| satır | +0.036 | +0.013 |

Sıfır dolguda H01'in üstünlüğü iki şerit türüne eşit bölünüyor. Gerçekçi dolguda **sağlam-şerit üstünlüğü neredeyse sıfırlanıyor** (0.108 → 0.021 / 0.013), kayıp-şerit üstünlüğünün yarısı-üçte biri kalıyor.
Yorum (karar dışı): tam-kare sıfır dropout'u H01'e sıfırın sağlam bölgelere bulaşmasına karşı bir **bağışıklık** kazandırıyor (T7: H01 sağlam bulaşma 0.82 < dual 0.91). Bu bağışıklık yalnız sıfırda işe yarıyor.
Gerçekçi dolguda kalan kazanç, kayıp şeritte öteki modaliteye yaslanma. Bu, dropout'un iddia edilen gerçek mekanizması. Bu pay küçük ama 3/3 seed'de pozitif.

## 6. Geç füzyon (betimleyici, n = 3)

- GF ∪+NMS paket: sıfır 25.82 → gri 27.25 / satır 27.39. GF de sıfırda en kötü, ama dual ve H01'den az etkileniyor. Bozulan uzman siyah şeritte tespit üretmiyor, dolayısıyla etkisi füzyona taşınmıyor.
- **H01 − GF:** sıfır **−4.19** (−0.35 / −7.26 / −4.96), gri −3.47, satır **+0.00** (+1.53 / +0.01 / −1.54). **dual − GF:** −9.83 → −6.90 → −2.94.
  GF'nin H01'e paket üstünlüğü önceki-satır dolgusunda **kapanıyor**. Sıralama tersine dönmüyor (seed işaretleri karışık). Sıfır dolgu GF'yi kayırıyor.
- GF tersliği (p50 > p30): p30 − p50 sıfır −1.51, gri −1.33, satır **+0.38** (3 seed'in 2'sinde işaret dönüyor). Kart cümlesi ("terslik sıfır dolguya bağlı") **önceki satır için** tutuyor, gri için tutmuyor.

## 7. Protokol bulgusu: hangi cümle n = 3'te duruyor?

**"Paket kaybında dolgu biçimi sonucu çevirir" iddiası, n = 3'lük H01 | dual çiftinde DURMUYOR.** Δ_f 3/3 seed'de ve üç dolguda da pozitif. Sıra çevrilmiyor, kazanç küçülüyor (%52–61 korunuyor).
"Çevirme" yalnız H05 | H01 çiftinde var (sıfırda +8.16 → gri −1.22 / satır −0.57) ve o çift **n = 1**. GF | H01 de kapanıyor (−4.2 → 0.0) ama çevrilmiyor.

**n = 3'te duran (önerilen makale cümleleri):**
> (1) "Kısmi paket kaybının sıfır dolguyla simülasyonu dayanıklılığı sistematik olarak olduğundan kötü gösteriyor: kayıp şeritler gri ya da önceki satırla gizlendiğinde sıfır dolgu görmemiş her modelin paket skoru yükseliyor (taban füzyon +4.4 / +8.5 mAP50, üç seed; tek-modalite ve geç-füzyon modellerinde de aynı yön, 14 model-seed'in 13'ü).
> Kaybın büyük kısmı kayıp şeritlerde değil, sağlam bölgelerde. Sıfır şeritlerin yarattığı dağılım-dışı kenarlar sağlam bölgelerin özniteliklerine taşınıyor."
> (2) "Dolgu biçimi yöntem karşılaştırmasının büyüklüğünü değiştiriyor: modalite-dropout'un paket kazancı sıfır dolguda +5.6, gerçekçi gizlemede +3.4 / +2.9 (korunma %61 / %52, üç seed). Geç füzyona karşı açık −4.2'den 0.0'a iniyor."
> (3) [n = 1, örnek olay] "Sıfır dolgulu bloklarla eğitilen bir varyantta sıralama tamamen tersine döndü (+8.2 → −1.2 / −0.6, tek seed)."

Kapsam: val, iki gerçekçi dolgu (biri sabit gri), uzamsal gizleme yalnız satır tekrarı, eğitim dolgusu değişmedi, YOLOv8n (CFT d4 bekliyor). "Çevirir" fiili Özet/Giriş'e ancak (3) ≥ 3 seed'e çıkarsa ya da d4 Kol A | Kol B'de Δ_f işareti dönerse girer (ONCELIK K.1).

**BUDAMA §2 geri dönüş koşulu (H05 s1/s2): TETİKLENDİ (d2 ayağı). Nihai hâli d4'e bağlı.**
- Koşul: "H11 d2/d4, 'dolgu biçimi sonucu çeviriyor' cümlesini 3 seed'li bir çiftte vermezse H05 s1/s2 yeniden açılmalı."
- d2: H01 | dual cümleyi **vermiyor** (çevirme yok). Koşulun örnek ölçütü "iki dolguda R_f < 0.6" de sağlanmıyor (R_G 0.608, eşik gevşetilmez).
- Koşulun ikinci örneği "H01'in sıfır ↔ gerçekçi farkı 3 seed'de işaret tutarsız" ise **tetiklenmedi** (D_S +4.99 / +7.11 / +5.19, D_G +2.23 / +2.42 / +1.80, hepsi aynı işaret).
- Kalan tek n = 3 aday: d4 Kol A | Kol B (CFT; kuyruk `k4-h11-d4-v2` ERTELENDİ, şef sırası H09-n3 → H13 → d4).
- **Sonuç:** makalede "çevirir" cümlesi kurulacaksa H05 s1/s2 (≈ 1.9 L4-sa) gerekiyor. Ya da cümle (1)–(2) biçimine indirilir ve H05 örnek olay (n = 1) olarak kalır. Bu bir kapsam kararı, **kullanıcıya/şefe aittir**.
  Önerim: d4'ü beklemeden karar verilebilir. d4 Kol A | Kol B'nin "çevirme" vermesi beklenmiyor (H04 Kol A, H01 etkisinin %87'sini taşıyor, aynı ARA desenine yatkın). Bu yüzden "çevirir" isteniyorsa H05 s1/s2'yi L4 sırasına almak daha az gecikmeli yol.

## 8. Sonraki adımlar ve bütçe görüşü
- **d4 (CFT, yerel 4–6 sa):** Kol A | Kol B etiketi + CFT'de "sıfır en sert" deseninin tekrarı (mimari genelliği). Beklentiye tavan (a) preds prosedürü **ve** tavan (f) teşhis prosedürü (T1–T3 + T7 özet) koşumdan önce yazılmalı. Tavan (f) CFT tabanında da tetiklenecek: sıfır görmemiş taban, beklenen yön bu.
  Eşik değişmez, ama teşhisin ölçütleri önceden sabitlenirse ikinci bir duraklama yaşanmaz.
- **H05 s1/s2:** §7, kullanıcı kararı.
- **K5:** dört ek senaryo testte finalistlerde bir kez (kart). H01 finalistse paket satırı üç dolguyla raporlanır. Ana tablo dipnotu: "sıfır dolgu en sert, gerçekçi dolguda tüm skorlar yükselir".
- Analiz kartı, 0 L4. Durma sayacına ve Holm ailesine girmez.

## 9. Öğrenilen (başarısız denemeler / bulgular tablosu)
"Sıfır dolgulu paket kaybı, sıfırı eğitimde görmemiş her modelde dayanıklılığı olduğundan kötü gösteriyor. Taban füzyonda önceki-satır gizlemesi +8.5 mAP50 kazandırıyor (n = 3). Kayıp, sağlam bölgelere taşınan dağılım-dışı kenar etkisinden geliyor.
Modalite-dropout'un paket kazancının %52–61'i gerçekçi gizlemede korunuyor (ARA, n = 3). Kalan pay kayıp şeritte öteki modaliteye yaslanma. Sıralamanın tersine döndüğü tek örnek, sıfır blokla eğitilmiş H05 (n = 1)."

## 10. Arıza tablosu (günlüğe eklendi)
1. 23:08 k4-h11-d2 rc 97 (kuyruk uv Python 3.11 ile, torch yok), ortam hatası. Koşum geçersiz, sayı alınmadı.
2. 23:24 k4-h11-d2-v2 tavan (a) 3/36 hücre, donanım farkı. Teşhis preds testiyle yapıldı (bu tahlilde tekrarlandı). Geçersiz koşum yok.
3. Tavan (f) d2-v3 özetinde tetiklendi. Teşhis T1–T8 ile yapıldı: uygulama hatası yok, kök neden sıfır dolgunun dağılım-dışı olması (gerçek etki). Geçersiz koşum yok.

## 11. Tekrar üretim
```
PY=env/.venv/Scripts/python.exe   # PYTHONUTF8=1 PYTHONIOENCODING=utf-8; GPU gerekmez (CUDA_VISIBLE_DEVICES="")
$PY scripts/analysis/h11_padding.py ozet --dalga 2                      # → results/analysis/h11_padding.json (etiket_kart)
$PY scripts/analysis/h11_d2_teshis.py . results/analysis/h11_d2_teshis.json 60          # T1, T2 (sızıntı oranı), T5, T6, T7 (~4 dk CPU)
$PY scripts/analysis/h11_cift_bootstrap.py . h01 dual 0,1,2 results/analysis/h11_cift_bootstrap_h01_dual.json
# tavan (a) preds testi: runs/<Colab koşumu>/degerlendirme/preds_paket_kaybi_p{30,50}.json.gz ↔ runs/<h11_*_ref>/degerlendirme/ aynı ad;
#   ölçütler: kutu > 0.1 / > 0.25 sayıları, > 0.25 kutuların yuvarlanmış konumla birebir ortak oranı, ortak kutuda maks. skor farkı
```
Kaynak: Singh, K. K., Lee, Y. J. (2017). Hide-and-Seek: Forcing a Network to be Meticulous for Weakly-supervised Object and Action Localization. ICCV 2017, arXiv:1704.04232.
