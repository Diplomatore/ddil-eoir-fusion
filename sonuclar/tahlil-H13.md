# Tahlil — H13 (kâhin kayıp maskesi × dolgu; K0 / KR / Kp / K0-kay; H01 n = 3, dual tanı n = 3)

*deney-tahlilci · 2026-12-09 · Mod 2 (tur tahlili, analiz kartı; durma sayacına ve Holm ailesine girmez) · yalnız CPU*

**Girdiler:** `hipotezler/H13.md` (ön-kayıt; mtime 2026-12-08 23:32:11, ilk H13 koşumu 2026-12-09 00:41 → M1 sağlanıyor. Sonuç bölümü doldurulmadan önce kopyalandı: `sonuclar/analiz/H13.onkayit-kopya.md`, mtime korunarak, sha256 `43c8904d…`),
`hipotezler/H14.md` (açılma koşulu, ablasyon notu), `kuyruk/k4-h13-v2(.beklenti).json`, `sonuclar/beklenti-k4-h13-v2-asama{1,2}.md` (ikisi de GEÇTİ), `orkestrasyon_durumu.md` (00:43 / 00:49 arıza satırları),
`sonuclar/analiz/h13_kahin_dolgu.json` (şef, `ozet --seedler 0,1,2`, 03:24:30), `runs/*_h13_*/h13_ayar.json`.
**Bu tahlilde üretilen (karar dışı):** `scripts/analiz/h13_tahlil_dogrula.py` → `sonuclar/analiz/h13_tahlil_dogrula.txt` (21 koşumun `metrics.json`'ından bağımsız yeniden hesap, seed başına farklar, betimleyici kırılım).

**Koşumlar (yerel GTX 1650, val 420, `bozulma_seed` 0, hepsi rc 0; k4-h13-v2 23/23):** birim `20261209-004813_h13_birim_s0`, duman `20261209-004900_h13_duman_K0kay_s0`;
H01 s0 `20261209-004950 / 005427 / 005904 / 010425 / 010839` (noop / K0 / KR / Kp / K0kay); H01 s1/s2 `20261209-011336 … 015549`; dual `20261209-020049 … 022158` (noop / K0, s0–s2).
k4-h13 (v1) aşama 1 koşumları (`20261209-004123`, `-004213`) duman alt kümesindeki yarım şerit yüzünden durdu (§8). Hiçbir sayı onlardan alınmadı.

---

## 1. Bağımsız doğrulama

Kendi betiğim (`h13_tahlil_dogrula.py`) yalnız koşum `metrics.json`'larını okuyor (`val_map50__paket_kaybi_p{30,50}{,_gri,_satir}`). Betiğin özetindeki **bütün** büyüklükler 3. ondalığa kadar aynı çıktı:
Δ̄ (4 kol × 3 dolgu × paket/p30/p50), R_KM^G 0.6814 / R_KM^S 0.3903, Ē_G 0.362 / Ē_S 2.340, D̄_G 2.150 / D̄_S 5.762, L̄, KR − K0, dual Δ̄_K0, I_do.
Kontroller seed başına: (a) noop ↔ H11 yerel referansı fark 0.0 (s0, s1, s2); (b) K0 ↔ H09b / k4-h09-n3 fark 0.0 (s0, s1, s2); (c) maske hash'i üç dolguda eşit, oran farkı 0; (f) K0 dilim dışı 0 ihlal, Kp ölçek sapması ≤ 1.7e-8; (d) p50 maks 30.40 < 31.0, tutma maks 0.862 < 0.95; (e) E maks +3.02 (s1) < +6.0.
D̄_G / D̄_S (H01) H11 d2'nin n = 3 değerleriyle (+2.15 / +5.76) aynı: aynı noop koşumları, tutarlı.

## 2. Ölçüm okuması (paket = ort(p30, p50) mAP50; Δ_k(f) = paket_f(A + k) − paket_f(A + noop), seed-eşli; n = 3)

**Mutlak paket (ort):**

| model + kol | sıfır | gri | önceki satır |
|---|---|---|---|
| H01 + noop | 21.63 | 23.78 | 27.39 |
| H01 + K0 | 27.24 | 27.60 | 29.58 |
| H01 + KR | 26.92 | 27.26 | 28.39 |
| H01 + Kp | 25.63 | 26.81 | 28.90 |
| H01 + K0-kay | 24.53 | 25.55 | 27.61 |
| dual + noop | 15.98 | 20.35 | 24.45 |
| dual + K0 | 20.12 | 22.05 | 24.76 |

**Kazançlar (ort ± sd; seed değerleri s0 / s1 / s2):**

| ölçü | sıfır | gri | önceki satır |
|---|---|---|---|
| Δ_K0 (H01) | **+5.61 ± 0.82** (6.05 / 6.12 / 4.67) | **+3.82 ± 0.81** (4.12 / 4.45 / 2.90) | **+2.19 ± 0.84** (3.10 / 2.04 / 1.44) |
| Δ_KR | +5.29 ± 0.87 | +3.48 ± 1.05 | +0.99 ± 0.71 |
| Δ_Kp | +4.01 ± 0.69 (3.88 / 4.75 / 3.39) | +3.03 ± 0.47 (2.73 / 3.57 / 2.80) | +1.51 ± 0.43 (1.94 / 1.50 / 1.09) |
| Δ_K0-kay | +2.90 ± 0.57 | +1.77 ± 0.57 | +0.22 ± 0.56 (0.85 / 0.00 / −0.20) |
| L = Δ_K0 − Δ_K0-kay | **+2.71** (2.76 / 2.96 / 2.42) | +2.06 | +1.97 |
| K0 − Kp (konumun oran üstüne katkısı; ön-kayıt dışı, betimleyici) | +1.61 (2.17 / 1.37 / 1.28) | +0.79 (1.39 / 0.88 / 0.10) | +0.68 (1.16 / 0.53 / 0.35) |
| KR − K0 | −0.32 (−1.41 / +0.15 / +0.28) | −0.35 (−1.48 / +0.20 / +0.24) | −1.20 (3/3 negatif) |
| Δ_K0 (dual) | +4.14 (4.04 / 3.34 / 5.03) | +1.71 | +0.31 (−0.86 / 1.21 / 0.58) |
| I_do = Δ_K0(H01) − Δ_K0(dual) | +1.47 (2.01 / 2.78 / −0.36) | +2.12 (3/3 > 0) | +1.88 (3/3 > 0) |

**Oranlar ve uç nokta:** R_KM^G = **0.681** (p30 0.560, p50 0.781), R_KM^S = **0.390** (p30 0.183, p50 0.560). Ē_G = +0.36, Ē_S = **+2.34**. Cebir kontrolü: 5.61 + 0.36 − 2.15 = 3.82 ✓; 5.61 + 2.34 − 5.76 = 2.19 ✓.
**Blok-bootstrap (karar dışı, %95 GA):** Δ_K0 sıfır [3.22, 11.83], gri [1.29, 7.36], satır [0.98, 4.63]. Üçü de 0'ı dışlıyor. R_G [0.33, 0.97]: 0.3'ü dışlıyor, 0.6'yı **dışlamıyor**, P(R_G ≥ 0.6) = 0.644. R_S [0.16, 0.69]. L_0 [1.09, 5.87]: 0'ı dışlıyor, 2.15'i dışlamıyor.

**Betimleyici mekanizma (sıfır dolgu, p30 + p50 ort, n = 3):**

| kol | kayıp-şerit duy. | sağlam-şerit duy. | FPPI | tespit | YP kayıp şerit | YP sağlam şerit | RGB-düştü / IR-düştü mAP50 |
|---|---|---|---|---|---|---|---|
| noop | 0.304 | 0.428 | 1.65 | 26.6 k | 153 | 538 | 23.66 / 21.23 |
| K0 | **0.401** | **0.484** | 1.81 | 29.9 k | 226 | 533 | 29.23 / 26.78 |
| KR | 0.539 | 0.525 | **3.38** | **47.9 k** | **780** | 642 | 28.46 / 26.59 |
| Kp | 0.350 | 0.435 | **1.29** | 22.0 k | 170 | **373** | 28.15 / 24.35 |
| K0-kay | 0.345 | 0.429 | 1.55 | 27.1 k | 186 | 464 | 27.30 / 22.77 |

Gri ve önceki satırda örüntü aynı. Örneğin gride Kp'nin FPPI'ı 1.69 → 1.25, sağlam-şerit YP'si 581 → 377.

## 3. Etiketlerin kartla doğrulanması (kart "Karar kuralı", eşikler aynen)

| kural | değer | sonuç |
|---|---|---|
| Payda koruması Δ̄_K0(0) > 1.0 | 5.61 | R hesaplanır |
| **Birincil (gri):** R_G ≥ 0.6 VE Δ̄_K0(G) ≥ 2.15 VE 3/3 Δ_K0(G) > 0 | 0.681 · 3.82 · 3/3 | **DOLGUDAN BAĞIMSIZ** ✓ (eşiğe uzaklık 0.081 > 0.05, not gerekmez) |
| **İkincil (satır):** 0.3 ≤ R_S < 0.6 | 0.390 | **ARA (ikincil)** ✓ |
| TABAN KAYMASI: R_S < 0.6 VE \|Ē_S\| ≤ 1.0 VE D̄_S ≥ 2.0 | \|Ē_S\| = 2.34 | **tutmadı** ✓ |
| UÇ NOKTA DEĞİŞMEZ: \|Ē_G\| ≤ 1 VE \|Ē_S\| ≤ 1 | 0.36 · 2.34 | tutmadı ✓ |
| KR ÜSTÜN: Δ̄_KR(G) − Δ̄_K0(G) ≥ 1.0 VE 3/3 | −0.35 | tutmadı → **H14 kancası K0** ✓ |
| Kp ≈ 0: \|Δ̄_Kp(0)\| < 1 VE \|Δ̄_Kp(G)\| < 1 | 4.01 · 3.03 | **tutmadı** ✓ |
| Tavan (g): L̄_0 ≥ 2.15 | 2.71 | geçti, kâhin yorumu kurulabilir |
| H14 adım 1: etiket ∈ {BAĞIMSIZ, ARA} VE max(Δ̄_K0(G), Δ̄_K0(S)) ≥ 2.15 VE tavan yok | BAĞIMSIZ · 3.82 · 0 bayrak | **AÇILIR** ✓ |

Betiğin "Δ̄_K0(S) = 2.19 eşiğe < 0.05 uzak" notu doğru ama **karar dışı**: H14 koşulunda max() gri üzerinden (3.82) sağlanıyor, satır ARA etiketi R_S'den geliyor. Etiket betikle aynı, sapma yok.

## 4. Kırmızı bayrak taraması

| bayrak | durum |
|---|---|
| Görülmemiş kadar iyi (tavan d/e, p50 > 31, tutma > 0.95, E > 6) | yok (maks p50 30.40, tutma 0.862, E +3.02) |
| Ebeveynle bit-bit aynı (plasebo) | yok. Kollar farklı, noop ↔ H11 tam eşit (beklenen) |
| n < 3 | yok (H01 ve dual 3/3) |
| İkincil metrik bedeli | **KR:** FPPI × 2.05, tespit + %80, kayıp-şerit YP × 5 → KR zaten seçilmedi, ödünleşim notu. **K0:** FPPI + %10 (sıfır) / + %16 (gri) / + %17 (satır), kayıp-şerit YP + %48. Hafif ödünleşim, makalede yazılır (M7) |
| Beklentinin tersi + mekanizma açık değil | **Kp** (§5b): yön ters (öngörü ≈ 0 / negatif), mekanizma kısmen ölçüldü (YP azalması). Etiketi etkilemez, ama **Kp'nin yorumu İNCELE** (alt bulgu) |
| Doygunlukta gürültü içi Δ | yok (Δ_K0 sd 0.8, ort. 2.19–5.61) |

**Kırmızı bayrak: 0.** Alt bulgu İNCELE: 1 (Kp yorumu). Bant sapması: 2 (Kp, L_0).

## 5. S / D / I

### 5a. K0-kay: konum plasebosu ne kadar plasebo?
Kaydırılmış maskenin gerçekten kayıp olan payı **o = 0.276 (p30) / 0.482 (p50)** (`h13_ayar.json`; q10–q90 p50 0.40–0.60). Bu, rastgele dairesel kaydırmada beklenen değer (o ≈ p).
Yani K0-kay saf bir plasebo değil. Maskenin %28 / %48'i hâlâ doğru hücrede, kalanı sağlam hücreleri sıfırlıyor. Kaba doğrusal ayrışım (betimleyici, model varsayımlı):
o · Δ_K0 = 1.40 (p30) / 2.97 (p50), ölçülen Δ_K0-kay 1.66 / 4.14. Artık +0.26 / +1.17, Kp türü bir "küresel zayıflatma" payıyla uyumlu. K0-kay'ın sağlam-şerit duyarlılığı noop'la aynı (0.429 ↔ 0.428), YP sağlamı ise −%14.
**Okuma:** L̄_0 = 2.71 tavan (g)'yi geçiyor, yani konumun **özgül** bir katkısı var. Ama L, örtüşme yüzünden konum katkısını **eksik** ölçüyor. Saf plaseboya (o = 0) kaba düzeltme L/(1 − o) ≈ 4.7 (p30) / 3.9 (p50) verir (post-hoc, karar dışı).
L, gri ve satırda da ≈ 2 kalıyor (L_G 2.06, L_S 1.97, 3/3 seed > 1.6). Doğru konumun yanlış konuma üstünlüğü dolgudan **bağımsız**. Dolguyla küçülen şey L değil, K0-kay'ın kendisi (2.90 → 0.22).

### 5b. Kp neden ≈ 0 değil? ("oran bilgisi" mi, başka bir düzeltme mi?)
**Ölçülen:** Kp, K0 kazancının %71 (sıfır), %79 (gri), %69 (satır) kadarını konumsuz veriyor. 9/9 seed-dolgu pozitif. Konumun Kp üstüne katkısı (K0 − Kp) +1.61 / +0.79 / +0.68. Üç dolguda da MDE 2.15'in altında, ama 9/9 pozitif.
**Kartın mekanizma öngörüsü** ("bütün hücreleri ölçeklemek sağlam kısmı da kısar, H01'in 'kısmi sıfır = küresel ölüm' kusurunu taklit eder"): **büyük ölçüde yanlış.** Sağlam-şerit duyarlılığı düşmüyor (0.428 → 0.435). Öngörülen etki yalnız IR-düştü karelerde küçük ölçekte görülüyor (0.408 → 0.388, baskın modalite kısılınca).
**Kp'nin gerçekte yaptığı:** yanlış pozitifleri azaltıyor. FPPI −%22, tespit −%17, sağlam-şerit YP −%31, üç dolguda da benzer. K0 ise başka yoldan kazanıyor: duyarlılığı artırıyor (kayıp +0.10, sağlam +0.06), YP'yi değiştirmiyor. **İki kol aynı mAP'e iki farklı mekanizmayla yaklaşıyor.**
**Sıfır imzası mı düzeliyor?** Hayır görünüyor. Kp/K0 oranı gride düşmüyor, artıyor (0.71 → 0.79). Kp'nin kendi koruma oranı Δ_Kp(G)/Δ_Kp(0) = 0.76, K0'ınkinden (0.68) yüksek. Sıfırın dağılım-dışı kenarlarını bastırmak olsaydı gride çökerdi.
**"Oran bilgisi" ifadesi bu protokolde fazla güçlü.** `h13_ayar.json`'a göre p̂ senaryo içinde neredeyse sabit: p30'da 0.286–0.300, p50'de tam 0.500. Kp fiilen "**hangi akış** kayıp yaşıyor + senaryo düzeyinde sabit zayıflatma (× 0.7 / × 0.5)" bilgisini sınıyor, kare başına değişen oranı değil.
Dolayısıyla kanıtlanabilen: **H01, kısmen bozulan modaliteye fazla güveniyor ve o akışı küresel olarak kısmak yanlış pozitifleri temizliyor.** Ayırt edilemeyen alternatif: herhangi bir öznitelik küçültmesinin (hangi modalite olursa olsun) skorları düşürüp YP'yi azaltması, yani "bilgi" değil "kalibrasyon" etkisi.
**İNCELE testi (alt bulgu; kart etiketini değiştirmez):** (i) **Kp-ters:** aynı × (1 − p̂) ayakta kalan modaliteye. Kazanç ≈ Kp ise etki modalite-kimliği bilgisi değil, genel küçültme. (ii) **Kp-ikisi:** iki modaliteye birden.
Kp-ters ≤ 0 VE Kp-ikisi < Kp ise "akış kimliği bilgisi" yorumu kurulur. Maliyet: 2 kol × 3 seed × ≈ 3.5 dk ≈ 21 dk yerel, 0 L4. Yeni kol olduğu için kısa bir ön-kayıt (**H13b**) koşumdan önce yazılmalı. H13 kartı değişmez.
Bu test yapılmadan makalede Kp yalnız "konumsuz ölçekleme de kazancın büyük kısmını veriyor (keşifsel)" diye geçer. "Oran bilgisi yeter" diye geçmez.

### 5c. Önceki satırda neden ARA? (TABAN KAYMASI neden tutmadı?)
Δ_K0 5.61'den 2.19'a, 3.42 puan düşüyor. Bunun tamamı H01 tabanının yükselmesinden (D̄_S +5.76). Kâhinli uç nokta düşmüyor, tersine **+2.34 yükseliyor** (Ē_S). Önceki satır dolgusu omurga ve alıcı alan üzerinden kâhinli ağa da faydalı içerik taşıyor (kartın bağımlılık kaynağı (i), olumlu yönde).
Alt not, \|Ē_S\| ≤ 1.0 şartı yüzünden kurala göre verilmez. Betimleyici okuma yine de kartın "taban kayması" mekanizmasıyla uyumlu: kâhin satır dolgusunda **bozulmuyor**, H01 kâhine **yaklaşıyor**.
Gride uç nokta sabit (Ē_G +0.36): maske, gri dolgunun içeriğini füzyondan fiilen çıkarıyor (kartın bağımsızlık mekanizması).

### 5d. KR
Kayıp hücrede ayakta kalanı × 2 yapmak duyarlılığı en çok artıran kol (kayıp-şerit 0.54), ama YP'yi patlatıyor (FPPI 3.38, kayıp-şerit YP × 5). Net mAP K0'ın altında (−0.32 / −0.35 / −1.20). Kartın "× 2, tam karartmadaki ≈ 1.4–1.5 katından büyük, aşma riski" uyarısı doğrulandı. H09b'nin "ayakta kalanı yükselt" bulgusu yerel kayıpta bu ölçekle taşınmıyor. Ölçek ayarlanmadı (önceden sabit).

### 5e. Dual (dropout'suz taban): I_do
Kâhin dropout'suz ağda da işe yarıyor (sıfır +4.14, kart bandı 2–9 içinde). Ama gerçekçi dolguda hızla eriyor: gri +1.71 (R 0.41), satır +0.31 (R 0.08; s0 −0.86).
I_do 1.47 / 2.12 / 1.88. Gri ve satırda 3/3 pozitif, sıfırda 2/3 (s2 −0.36). **Kâhin maskesinin dolguya dayanıklılığı dropout eğitimine bağlı.** Mekanizma kartta önceden yazıldığı gibi: maske bozuk özniteliği kaldırıyor, ama ayakta kalanla tek başına tespit etmeyi ağ dropout'la öğrenmiş olmalı.
Dual'de uç nokta da dolguyla kayıyor (Ē_G +1.93, Ē_S +4.64). Dropout'suz ağ maskelenmeyen komşu hücrelerdeki dolgu içeriğine daha bağımlı. Bu nedenle dual'deki küçük gri/satır kazancı, "kâhin de sıfır onarımı" (DOLGUYA BAĞLI) okumasına yakın. Betimleyici, karar dışı.

## 6. Kartın öngörüsüyle karşılaştırma

| büyüklük | ön-kayıt bandı (merkez) | ölçülen | durum |
|---|---|---|---|
| Δ̄_K0(0) | +4.5 … +7.5 (+6.0) | +5.61 | içinde |
| Ē_G | −3 … +3 (+0.5) | +0.36 | içinde, merkezde |
| Ē_S | −3 … +4 (+1.0) | +2.34 | içinde, merkez üstü (TABAN KAYMASI'nı düşürdü) |
| Δ̄_K0(G) | +1.0 … +6.5 (+4.0) | +3.82 | içinde |
| R_KM^G | 0.15 … 1.1 (0.65) | 0.681 | içinde, merkezde |
| Δ̄_K0(S) | −1.5 … +4.5 (+1.5) | +2.19 | içinde |
| R_KM^S | −0.25 … 0.75 (0.25) | 0.390 | içinde |
| KR − K0 | −3 … +2 (−0.3) | −0.32 / −0.35 / −1.20 | içinde |
| **Δ_Kp(f)** | **−3 … +1 (−0.5); P(Kp ≈ 0 ya da < 0) = 0.80** | **+4.01 / +3.03 / +1.51** | **üç dolguda da bant DIŞI (üstünde)** |
| Δ_K0-kay(0) | −2 … +3 (+0.5) | +2.90 | içinde, üst sınırda |
| **L_0** | **+3 … +8** | **+2.71** | **bant ALTI** (tavan (g) 2.15 üstü) |
| Δ_K0(dual, 0) | +2 … +9 (+5) | +4.14 | içinde |
| I_do(0) | −3 … +4 | +1.47 | içinde |
| önsel birincil | BAĞIMSIZ 0.50 / ARA 0.35 / BAĞLI 0.15 | BAĞIMSIZ | en olası dal |
| önsel ikincil | BAĞIMSIZ 0.20 / ARA 0.35 / BAĞLI 0.45 | ARA | — |

**Sapmalar tek eksende: konum.** Kart, kâhin kazancının çoğunun **konumdan** geldiğini varsaydı (Kp ≈ 0, L 3–8). Ölçüm, kazancın çoğunun **hangi akışın bozulduğunu bilmekten ve o akışı kısmaktan** geldiğini, konumun sıfırda ≈ 1.6–2.7, gerçekçi dolguda ≈ 0.7–2.1 eklediğini gösteriyor (hangi sıfır hipotezine göre ölçüldüğüne bağlı: Kp ya da K0-kay).
Dolguya dayanıklılık öngörüsü (R, E, Δ) ise bantların merkezinde tuttu.

## 7. H14 açılma koşulu (kart düzeyi) ve Kp'nin H14 tasarımına etkisi (öneri; kartlar değişmez)

| adım | durum |
|---|---|
| (1) H13 dalı | **✓** DOLGUDAN BAĞIMSIZ, max(3.82, 2.19) ≥ 2.15, tavan yok. Kanca **K0** |
| (2) kullanıcı onayı (zamansal-kopya senaryosu) | **bekliyor** |
| (3) yerel aşama 0, Δ̄_kâhin(T) ≥ 2.15 | **koşulmadı.** Risk: T doğal içerikli bir gizleme. H13'te içerik doğallaştıkça Δ_K0 düşüyor (sıfır 5.61 → gri 3.82 → satır 2.19, eşiğe 0.04 uzak). T'nin satıra yakın davranması makul, aşama 0'ın geçme olasılığını ≈ 0.5 görüyorum. Aşama 0 ucuz (≈ 30 dk yerel), L4 hazırlığından **önce** koşulmalı |

**Kp'nin H14'e etkileri (öneri, karar şef + kullanıcı):**
1. **H-KF notu tetiklendi.** H14 ablasyon planı: "H-KF (FiLM, oran koşullama): yalnız H13'te 'Kp ≈ 0' tutmazsa not olarak aday yazılır (otomatik değil)". Kp ≈ 0 tutmadı. Aday not: "akış başına güvenilirlik skaleri (kör ya da iletimden) → füzyon koşullama". Otomatik açılmaz.
2. **H14'ün sorusu daraldı.** Gri dolguda kâhin açığının ≈ %79'u konumsuz bir akış düzeyi müdahaleyle kapanıyor (5b testi bekliyor). Kör maske başının **konum** kestiriminden bekleyebileceği özgül pay gride ≈ 0.8, MDE'nin altında.
H14'ün C_T'si K0 paydasıyla iyi tanımlı kalıyor. Ancak Kol M'nin kazancı, başın bozuk modalitede m̂'yi her yerde yükseltmesinden (Kp benzeri küresel kısma) gelebilir. O zaman "kör konum kestirimi" diye okunamaz.
Öneri: H14 çalıştırılacaksa koşumdan önce **H14b** ön-kaydıyla karar dışı bir **M_ort** ablasyonu eklensin (m̂ yerine kare-modalite ortalaması, bütün hücrelere). Aşama 0'a da karar dışı **Kp(T)** satırı (≈ 7 dk) eklensin.
3. **Kör kestiricinin oran/akış tahmini yeterli olabilir mi?** Bu protokolde p̂ sabit olduğundan gereken kör bilgi neredeyse ikili: "bu karede hangi modalite kayıp yaşıyor". Bu, konum haritasından çok daha kolay bir kestirim.
Pratikte akış başına kayıp **alıcıda RTP sıra numarasından doğrudan** biliniyor. Kartın kapsam sınırındaki "makroblok haritası FFmpeg'de kendiliğinden gelmeyebilir" engeli akış düzeyinde yok. Akış düzeyi yan bilgi, konum haritasından daha konuşlandırılabilir.
H13b (Kp-ters/Kp-ikisi) Kp'yi doğrularsa, H14'ün (6.6 L4-sa) maliyet/değer oranı düşer. Daha ucuz bir aday "akış-kimliği koşullu H01" olur (yeni kart).
**Önerilen sıra:** H13b (21 dk yerel) → kullanıcıya H14 sorusu H13 + H13b sonucuyla → onay gelirse aşama 0 (+ Kp(T)) → ancak sonra L4.

## 8. Arıza kaydı (günlüğe eklendi)
k4-h13 (v1) aşama 1, 00:43: duman K0-kay `h13_kay_f_ihlal = 15` (stdout "f ihlal 0" ile çelişki), k21 hücre oranı farkı 0.000235. Teşhis (00:49): duman alt kümesinde yüksekliği 16'ya bölünmeyen 2 karenin yarım şeridi. Val'de (840 kare-senaryo) 0. Kod hatası değil.
Düzeltme: v2 duman yüksekliği 16'nın katı (62 kare), beklenti bayt-aynı. Geçersiz: v1'in 2 koşumu (`20261209-004123`, `-004213`). Eşik gevşetilmedi.

## 9. Bütçe görüşü
H13 0 L4 (≈ 80 dk yerel, plana uygun). Durma sayacına girmez. Kalan bütçenin en verimli kullanımı: önce 21 dk'lık H13b (H14'ün 6.6 L4-sa'lik sorusunu yeniden çerçeveleyebilir), sonra kullanıcı H14 kararı.
H07 (L4) ve H05b (BUDAMA §2 dalı) H13'ten etkilenmez.

## 10. Öğrenilen (başarısız denemeler / bulgular tablosu)
- **Kâhin maske dolguya dayanıklı (H01):** gri gizlemede kazancın ≈ 2/3'ü korunuyor (R 0.68; GA 0.3'ü dışlıyor, 0.6'yı dışlamıyor). Önceki satırdaki düşüş kâhinin bozulmasından değil, H01'in zaten iyileşmesinden.
- **Kazancın çoğu konumdan değil:** konumsuz akış kısma (Kp) K0'ın %69–79'unu veriyor, başka bir mekanizmayla (YP ↓). Kartın Kp ≈ 0 öngörüsü (P 0.80) yanlıştı. Yorum H13b'ye bağlı.
- **Konum plasebosu saf değil:** rastgele kaydırma maskenin ≈ p kadarını doğru bırakıyor (o 0.28 / 0.48). L konum katkısının alt sınırı. Gelecek kartlarda plasebo örtüşmesi sıfırlanmalı (örn. yalnız sağlam şeritlere taşıma).
- **KR × 2 aşıyor:** duyarlılık ↑, YP × 5, net negatif.
- **Dropout × kâhin etkileşimi:** dropout'suz ağda kâhin gerçekçi dolguda neredeyse sıfır (satır +0.31). Yan bilgi, ağ tek-modaliteyle çalışmayı öğrenmediyse işe yaramıyor.

---

## Taslak için (`taslak/ham-taslak.md` §5.6 Tablo 8 ve ilgili paragraflar; taslağa dokunulmadı)

**Tablo 8.** H01 + kâhin kolları, paket ort. kazancı Δ_k(f) (mAP50, val, n = 3, ort ± sd; noop'a göre seed-eşli).

| kol | sıfır | gri | önceki satır |
|---|---|---|---|
| K0 | +5.61 ± 0.82 | +3.82 ± 0.81 | +2.19 ± 0.84 |
| KR | +5.29 ± 0.87 | +3.48 ± 1.05 | +0.99 ± 0.71 |
| Kp | +4.01 ± 0.69 | +3.03 ± 0.47 | +1.51 ± 0.43 |
| K0-kay (plasebo; örtüşme o = 0.28 / 0.48) | +2.90 ± 0.57 | +1.77 ± 0.57 | +0.22 ± 0.56 |
| L = K0 − K0-kay | +2.71 | +2.06 | +1.97 |
| R_KM = Δ_K0(f) / Δ_K0(sıfır) | — | 0.68 [0.33, 0.97] | 0.39 [0.16, 0.69] |
| dual + K0 (dropout'suz, tanı) | +4.14 | +1.71 | +0.31 |

*Köşeli parantez: 10 sahne bloklu bootstrap %95 GA (karar dışı). K0 kazancı üç dolguda üç tohumda da pozitif; GA'lar 0'ı dışlıyor.*

**Paragraf (3–5 cümle; [BEKLİYOR: H13] yerine):**
Alıcının bildiği kayıp konumu füzyona açıkça verildiğinde (K0), H01'in paket kazancı sıfır dolguda +5.61, gri dolguda +3.82, önceki-satır gizlemede +2.19 mAP50. Üç tohumda da pozitif. Gri dolguda koruma oranı 0.68 (ön-kayıtlı etiket DOLGUDAN BAĞIMSIZ; GA 0.3'ü dışlıyor, 0.6'yı dışlamıyor).
Önceki satırdaki düşüş kâhinin bozulmasından değil: kâhinli ağ bu dolguda sıfıra göre +2.34 iyileşirken kâhinsiz H01 +5.76 iyileşiyor (ikincil etiket ARA).
Beklentimizin aksine, konum vermeden yalnız kayıp yaşayan modaliteyi küresel olarak kısmak (Kp) K0 kazancının %69–79'unu sağlıyor. Konumun bunun üstüne kattığı pay sıfırda +1.6, gerçekçi dolgularda +0.8'in altında. Kp bu kazancı duyarlılığı artırarak değil, yanlış pozitifleri azaltarak elde ediyor (keşifsel).
Ayakta kalan modaliteyi kayıp hücrelerde ikiye katlamak (KR) bir şey eklemiyor ve sahte tespitleri ikiye katlıyor. Dropout'suz ağda aynı kâhinin gerçekçi dolgudaki kazancı neredeyse sıfır (+0.31), yani yan bilgi ancak ağ tek modaliteyle çalışmayı öğrenmişse işe yarıyor.

**§6.5 madde 4 için:** "Alıcı en azından hangi akışın paket kaybettiğini füzyona iletmeli. Konumsuz bu bilgi, kayıp konum haritasının kazancının çoğunu veriyor. Konum haritası gerçekçi gizlemede bunun üstüne 1 mAP50'den az ekliyor (val, n = 3; keşifsel, [BEKLİYOR: H13b])."
**Özet / §1 cümlesi için:** "İletim katmanından gelen kayıp bilgisi gerçekçi gizlemede de kazancının yaklaşık üçte ikisini koruyor; bu kazancın çoğu kaybın konumundan değil, hangi akışın bozulduğundan geliyor."
(Özet şartı: Δ için sağlandı (3/3, GA 0 dışı). "Bağımsız" (R ≥ 0.6) iddiası GA 0.6'yı dışlamadığı için Özet'te kurulmaz, "yaklaşık üçte iki" yazılır. Kp cümlesi H13b'ye kadar gövdede "keşifsel" kalır.)
