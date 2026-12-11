# Tahlil — H13b (Kp-ters / Kp-ikisi; H01 n = 3; analiz kartı)

*deney-tahlilci · 2026-12-09 · Mod 2 (tur tahlili, analiz kartı; durma sayacına ve Holm ailesine girmez) · yalnız CPU*

**Girdiler:** `hipotezler/H13b.md` (ön-kayıt; mtime 03:37:28, birim koşumu `20261209-035230` 03:52 → M1 sağlanıyor; kopya `sonuclar/analiz/H13b.onkayit-kopya.md`, mtime aynı, sha256 `3f79f1c8ab54044e…` kartla aynı),
`sonuclar/beklenti-k4-h13b-asama{1,2}.md` (aşama 2 İHLAL, tavan (e)), `orkestrasyon_durumu.md` 04:00 satırı (şef teşhisi), `sonuclar/analiz/h13b_kp_kontrol.json` (şef, `ozet --seedler 0,1,2`, 04:16), `runs/*_h13b_*/{h13b_ayar,metrics}.json`, preds.
**Bu tahlilde üretilen (karar dışı):** `scripts/analiz/h13b_tavan_e_tani.py` → `sonuclar/analiz/h13b_tavan_e_tani.json`. Betik `h13b_kp_kontrol.py` ve `h13_kahin_dolgu.py`'yi **kullanmaz**. Kancayı kendisi kurar (torch `forward_pre_hook`, Concat 21–23). A: metrics tablosu, B: preds eşleme, C1: bağımsız yeniden üretim, C2: doz-yanıt.

**Koşumlar (yerel GTX 1650, val 420, `bozulma_seed` 0, hepsi rc 0):** birim `20261209-035230_h13b_birim_s0` (gecti, 40/40 ve 120/120 alt test, GPU + CPU). Duman `-035315` / `-035354`.
k4-h13b aşama 2 (s0): Kp-ters `20261209-035431`, Kp-ikisi `-035745` → **DURDU** (tavan (e)). k4-h13b-v2 aşama 3 (s1/s2): Kp-ters `-040122` / `-040751`, Kp-ikisi `-040443` / `-041108`.
Sabit referanslar (H13, yeniden koşulmadı): noop `-004950 / -012315 / -012731`, Kp `-010425 / -014228 / -014639`, K0 `-005427 / -011336 / -011822`.

---

## 1. Tavan (e) bağımsız teşhisi

**Belirti.** Kart (e) şöyle der: "herhangi bir kolda tespit sayısı noop'un %30'unun altında → patoloji (ölçek kancası yanlış katmanda), etiket verilmez." Ölçülen tespit oranları (n_tespit kol / noop; NMS sonrası, conf ≥ 0.001, s0 / s1 / s2):

| kol | p30 sıfır | p30 gri | p30 satır | **p50 sıfır** | **p50 gri** | **p50 satır** |
|---|---|---|---|---|---|---|
| Kp (H13, ref) | .81 / .85 / .87 | .84 / .88 / .89 | .81 / .88 / .86 | .78 / .84 / .81 | .90 / .93 / .91 | .78 / .87 / .86 |
| Kp-ters | .63 / .57 / .68 | .67 / .69 / .72 | .76 / .82 / .80 | .33 / **.23** / .34 | .38 / .37 / .39 | .54 / .56 / .52 |
| Kp-ikisi | .41 / .39 / .49 | .45 / .48 / .53 | .52 / .60 / .57 | **.09 / .06 / .11** | **.14 / .12 / .15** | **.15 / .18 / .17** |

- **Kp-ikisi:** 9/9 p50 hücresinde (3 dolgu × 3 seed) < 0.30.
- **Kp-ters:** 1/9 p50 hücresinde < 0.30 (s1 p50 sıfır, 0.233). Kp-ters s0 aşama 2'de 0.325 ile geçmişti. **s1'de kendisi de tavanı deliyor.** Bu yüzden şefin 04:00 notundaki rota ("birincil etiket Kp-ters'ten, Kp-ters kapıyı geçti") n = 3'te geçerli değil.
- **p30'da (ölçek ≈ 0.70)** hiçbir kol < 0.30 değil (en düşük Kp-ikisi s1 sıfır 0.390).

**Hata hipotezleri → ölçülebilir test → sonuç:**

| hipotez | test | sonuç |
|---|---|---|
| Ölçek değeri yanlış | Birim testi `Kpikisi_iki_dilim_x_(1-phat)` ve `Kpters_kalan_dilim_x_(1-phat)` 120/120 (GPU + CPU), ± 1e-6. Koşum içi `olcek_sapma_maks` 1.7e-8. Ölçek özeti p30 ort 0.7008 (0.700–0.714), p50 0.500. p̂ farkı H13'e göre 0 | **Reddedildi** |
| İki kez uygulanmış / zincirleme | Mimari dökümü (CPU, s0 best.pt): katman 21 `Concat` f = [6, 16], 22 = [8, 18], 23 = [10, 20]. Üçü de ayrı omurga çıkışlarını alıyor. Birbirinin girdisi değil. Neck'teki Concat'ler (26/29/32/35) kancasız. Kanca katman başına her dilimi bir kez ölçekliyor (kod: `dus * c`, `kal * c`, tek atama). C2'de Concat girdi normu oranı = c (bkz. aşağı) | **Reddedildi** |
| Yanlış katman | Aynı kanca ve katmanlar H13 Kp ile H09b/H13 K0'da kullanıldı. Kp'de tespit oranı .78–.93 normal. Birim testi `Kp_H13_Kp_ile_bit_esit` 40/40 | **Reddedildi** (kartın (e) gerekçesi bu ağda geçerli değil) |
| Akış kimliği ters | `olceklenen_akis_kare` Kp-ters s1 p30: rgb 219 / ir 201. Aynı koşumda rgb-düştü 201 / ir-düştü 219. Yani ölçeklenen akış = düşenin tümleyeni ✓. Kp-ikisi 420/420 iki akış. `akis_kimlik_ihlal` 0. Birimde `Kpters_dusen_dilim_bit_esit` 120/120 | **Reddedildi** |
| Uygulama kayması (betik ↔ bağımsız kanca) | C1: kendi `forward_pre_hook`'umla val 10 kare yeniden üretim | **Reddedildi** (sayılar birebir, güven farkı ≤ 5e-5) |
| **Gerçek etki** (öznitelik genliği → güven) | B + C2 + doz-yanıt | **Destekleniyor** (aşağıda) |

**B — preds düzeyinde (s0–s2).** noop'un ≥ 0.25 güvenli tespitleri için kolda aynı sınıf ve IoU ≥ 0.5 olan bir eş (≥ 0.01) arandı. Eşin güveninin noop güvenine oranı alındı.
p30'da nesneler büyük ölçüde yerinde (eşleşme Kp-ters %92–97, Kp-ikisi %87–96), ama güven düşüyor (medyan oran Kp-ters 0.76–0.91, Kp-ikisi 0.61–0.75).
p50'de eşleşme Kp-ters %42–65, Kp-ikisi %27–49'a iniyor. Eşlerin güven oranı Kp-ters 0.25–0.63, Kp-ikisi 0.18–0.37.
Kp'de eşleşme %97–100, güven oranı 0.99–1.02. Örüntü kutu bozulması değil, **güvenin tekdüze olmayan biçimde eşik altına itilmesi**. Ayakta kalan akış küçüldükçe büyüyor (doz-yanıt: ölçek 0.7 → orta kayıp, 0.5 → çöküş).

**C1 — bağımsız yeniden üretim (CPU, val 10 kare, s0, p50 sıfır/gri).** Kendi kancamla (her iki dilim × 0.5 ya da ayakta kalan × 0.5) üretilen tespitler, kayıtlı GPU preds ile karşılaştırıldı (≥ 0.01). Tespit sayısı 4/4 hücrede birebir aynı: Kp-ikisi 12 / 15, Kp-ters 39 / 64. Eşsiz tespit 0. Güven farkı en çok 5.0e-5 (CPU↔GPU sayısal fark). **Betiğin uyguladığı müdahale, tanımlandığı müdahaleyle aynı.**

**C2 — doz-yanıt (CPU, train 30 kare, val/test kesişimi 0, s0 ağırlık; karar dışı, n = 1 seed).** Ölçülen: tespit oranı (conf ≥ 0.001) / ≥ 0.25 oranı / kare başı ortalama en yüksek güven / Concat girdi normu oranı.

| senaryo, hedef | c = 0.85 | c = 0.70 | c = 0.50 |
|---|---|---|---|
| temiz, iki akış | .87 / .97 / .88 / .85 | .75 / .91 / .86 / .70 | .48 / .62 / .74 / .50 |
| p50, iki akış | .74 / .71 / .61 / .85 | .45 / .46 / .47 / .70 | **.09 / .14 / .15** / .50 |
| p50, düşen | .94 / 1.04 / .72 / .92 | .90 / 1.04 / .75 / .85 | .91 / **1.07 / .78** / **.76** |
| p50, ayakta kalan | .82 / .69 / .58 / .94 | .65 / .48 / .46 / .88 | .42 / **.26 / .29** / **.81** |

(ref: temiz en yüksek güven 0.886, p50 0.693.)
- Norm oranı tam c (iki akış: .85 / .70 / .50). Tek kanca, tek çarpım. Zincirleme yok.
- Etki tekdüze (monoton). Bozuk karede, temiz kareye göre çok daha sert: iki akış × 0.5 → temizde 0.48, p50'de 0.09.
- **Genlik eşlemesi:** p50'de düşen × 0.5, Concat normunun %24'ünü siliyor ve güveni artırıyor (≥ 0.25 tespit × 1.07; en yüksek güven 0.69 → 0.78). Ayakta kalan × 0.5 normun yalnız %19'unu siliyor ama güveni çökertiyor (≥ 0.25 × 0.26; en yüksek güven 0.29).
  Yani hasar silinen toplam genlikle açıklanmıyor. Hangi akışın kısıldığına bağlı.

**Teşhis:** **uygulama hatası yok, gerçek etki.**
- Bağımsız kanca, kayıtlı preds'i 5e-5 içinde yeniden üretiyor.
- H01'in füzyon girdisi (Conv-BN kaynaşık + SiLU, sapmalı) genliğe ölçek-değişmez değil. Bozuk karede güveni ayakta kalan akışın genliği taşıyor. Onu × 0.5 kısmak sınıf güvenlerini topluca conf eşiğinin altına itiyor. Düşen akışı aynı oranda kısmak bunu yapmıyor (Kp .78–.93).
- Çöküş p50'de (ölçek 0.5). p30'da (ölçek 0.7) kayıp var ama tavanın üstünde.
- Kartın (e) gerekçesi ("kanca yanlış katmanda") yanlışlandı, ama (e) kuralı yazıldığı gibi tetiklendi.

## 2. Kart kuralının uygulanması

- Kart, Literatürde görülmemiş kadar iyi / kırmızı bayrak satırı: "Herhangi biri → KIRMIZI BAYRAK, etiket yok, İNCELE". (e) için ayrıca: "Bu patolojidir …, **etiket verilmez**".
- Kart, Sonucun anlamı satırı: "Kırmızı bayrak → Etiket yok, İNCELE | **H14'e H13b'den girdi yok**".
- Kartta **"İNCELE kapanınca etiket verilir"** diye bir prosedür **yok**. Tek yol "Düzeltme gerekirse yeni kart (H13c) açılır". Burada düzeltilecek bir hata da yok.
- (e) kolları ayırmıyor ("herhangi bir kolda"). Kp-ters de s1'de delindi. Bu yüzden "bayrak Kp-ikisi'de kalsın, etiket Kp-ters'ten verilsin" yolu karta aykırı. Eşik gevşetilmedi.

**Karar: İNCELE kapandı (uygulama hatası yok) → H13b ETİKETSİZ, BETİMLEYİCİ.**
- Betiğin kart-eşdeğeri etiketi ("BİLGİ" + "GÖRELİ AĞIRLIK", sıfırda "BİLGİ (ikincil)") **yalnız kayıt**. Makalede etiket olarak kullanılmaz. Özet şartı da sağlanmıyor (`ozet_cumlesi_kurulur` false).
- Ek beklenti ihlali: dört kolun hepsi beklenen Δ bantlarının dışında (Kp-ters gri −8.35, bant [−4.0, +3.0]). Mekanizma bantlarının da dışında (Kp-ters tespit −%49, bant [−%40, −%5]; sağlam-şerit duyarlılığı −0.184, bant [−0.12, +0.01]).
- Yön (B)'nin öngördüğü gibi. Büyüklük ise önsel bandın 2–3 katı. Önsel (B)/(G) çerçevesinin öngörmediği bir kanal (genlik → güven çöküşü) baskın.

## 3. Betimleyici bulgu: Kp − Kp-ters (seed-eşli, n = 3)

| ölçü | sıfır | gri | önceki satır |
|---|---|---|---|
| Δ̄_Kp (ref) | +4.01 ± 0.69 | +3.03 ± 0.46 | +1.51 ± 0.43 |
| Δ̄_Kp-ters | −10.09 ± 0.93 | −8.35 ± 1.12 | −6.07 ± 0.45 |
| Δ̄_Kp-ikisi | −9.05 ± 1.79 | −8.23 ± 1.51 | −7.32 ± 0.77 |
| **I = Kp − Kp-ters, paket** (s0 / s1 / s2) | 14.97 / 14.70 / 12.63 (ort 14.10) | 12.10 / 12.10 / 9.94 (ort 11.38) | 8.42 / 7.66 / 6.68 (ort 7.59) |
| I, p30 (ölçek ≈ 0.70) | 9.30 / 10.71 / 7.51 (9.17) | 7.22 / 7.54 / 5.08 (6.61) | 4.01 / 4.29 / 2.48 (3.59) |
| I, p50 (ölçek 0.50) | 20.63 / 18.69 / 17.76 (19.02) | 16.98 / 16.65 / 14.80 (16.14) | 12.82 / 11.03 / 10.88 (11.58) |
| Kp-ikisi − Kp-ters, paket | +1.04 | +0.12 | −1.25 |
| blok-bootstrap %95 GA (karar dışı) | I_0 [10.70, 23.52] | I_G [7.25, 17.23]. Q_ters,G [−5.00, −1.92] | (payda koruması: betimleyici) |

**Söylenebilir (betimleyici, "keşifsel"):**
1. Aynı skaler (1 − p̂), konumsuz uygulandığında işaretini **hangi akışa** uygulandığı belirliyor. Düşen akışa uygulanınca kazanç (gri +3.0), ayakta kalana uygulanınca büyük kayıp (gri −8.3). 3/3 seed, iki şiddet ve üç dolguda aynı yön.
2. Kimliksiz kısma (Kp-ikisi) de kayıp veriyor (−8.2). Kp'nin kazancını "herhangi bir Concat girdisini küçültmenin genel faydası" (kartın (G) okuması, kazanç yönünde) açıklamıyor.
3. Ayakta kalan kısıldığında düşeni de kısmak artık ölçülür bir şey eklemiyor (Kp-ikisi − Kp-ters gri +0.12). Kp'nin kazancı, sağlam akışa dokunulmamasına koşullu.
4. Ağın füzyon girdisi genliğine duyarlılığı yüksek ve asimetrik. Sağlam akış genliği tespit güvenini sürüyor (H13 KR × 2 bulgusunun öteki yüzü).

**Söylenemez:**
1. "Kazanç akış kimliği **bilgisinden** geliyor / alıcı hangi akışın kaybettiğini iletmeli". Kartın BİLGİ etiketi yok, cümle kurulamaz.
2. I'nın büyüklüğü (11.4) kimlik bilgisinin pratik değeri **değildir**. I = (doğru akışı kısmanın faydası) + (yanlış akışı kısmanın cezası). İkinci terim baskın ve eşik-doğrusal değil (p50'de I, p30'un ≈ 2 katı).
   Kimliksiz bir alıcının gerçekçi seçeneği "yanlış akışı kısmak" değil, "hiç müdahale etmemek"tir (Δ = 0). Bu yüzden bu müdahale türü için kimliğin değeri en çok Δ_Kp kadardır (gri +3.0), 11.4 değil.
   C2'deki genlik eşlemesi (ayakta kalanı kısmak daha az norm silip daha çok zarar veriyor), hasarın "fazla genlik silindi" diye açıklanmadığını gösteriyor. Ama bu gözlem karar dışı: n = 1 seed, 30 kare, yalnız sıfır dolgu.
3. Okuma bağının iki kolu da "tutarlı" çıktı (B: sağlam-şerit duy. −0.18; G: FPPI −%55). Yani ayırt edici değil. FPPI düşüşü çöküşün yan ürünü.
4. Satır dolgusu payda koruması nedeniyle (Δ̄_Kp 1.51 < 2.15) yalnız betimleyici.
5. Sonuç bu ağa (H01, YOLOv8n mid-fusion, Concat 21–23) özgü. Başka füzyon mimarisine genellenmez.

## 4. H14 tasarım notu (kartın satırı)

Kart: kırmızı bayrak → **"H14'e H13b'den girdi yok."** Uygulandı. H14 kartı değişmez ve H14b eki önerilmez. H13 tahlilinin H14 kancası seçimi (K0) H13b'den etkilenmez.
*Karar dışı uygulama gözlemi (H13b sonucu sayılmaz; şefe bilgi):* Bu ağ sağlam akışın genliğindeki küresel küçülmeye çok duyarlı. H14 Kol M'nin w = 1 − m̂ kancası, temiz ya da sağlam akışta yanlış ateşlerse bu kanaldan zarar görebilir.
H14 kartında bunu zaten izleyen kapılar var: temiz m̂ ≤ 0.10 ve temiz-kare m̂ haritası. Ek kapı gerekmiyor.

## 5. Sonraki adım / bütçe

- **H13c (isteğe bağlı, düşük öncelik):** Kimlik sorusunu eşit-hasarlı kontrolle yeniden sormak gerekir. Seçenekler: Concat normu Kp ile eşlenmiş Kp-ters ölçeği (C2'nin val n = 3 hâli) ya da kare başı rastgele akış (%50 doğru). Bunun için yeni ön-kayıt gerekir.
  Ayrıca (e) tavanı bu teşhis kaynak gösterilerek yeniden türetilmeli: bu ağda sağlam akış × 0.5 tasarım gereği < 0.30 veriyor. Bu bir H13c kartı işidir. H13b'nin eşiği gevşetilmez.
  Değeri sınırlı: akış kimliği pratikte RTP'den biliniyor ve H13'ün ana bulgusu H13b'den bağımsız duruyor. Öneri: **şimdi koşma.** Sıra H14 kullanıcı sorusunda (H13 + bu tahlil birlikte).
- Bütçe: 0 L4. Yerel ≈ 25 dk + tahlil CPU ≈ 6 dk. Durma sayacına girmez.

## 6. Taslak için
- Konumsuz akış kısmanın kazancı (+3.0, gri) yalnız düşen akışa uygulandığında görüldü. Aynı ölçek ayakta kalan akışa ya da iki akışa birden uygulandığında mAP50 8–10 puan düştü (n = 3, 3/3 seed aynı yön).
- Bu kontroller ön-kayıtlı patoloji tavanını (tespit sayısı < noop'un %30'u) deldi. Bağımsız kanca ve doz-yanıt testi uygulama hatası göstermedi. Ağın bozuk karede güveni sağlam akışın genliğinden aldığını gösterdi. Bu yüzden sonuç etiketsiz ve betimleyicidir.
- Kimliğin bu müdahale için değeri en çok Kp'nin kendi kazancı kadardır. Kp ile Kp-ters arasındaki fark bilgi değeri olarak okunmaz. Makale "akış kimliği iletilmeli" demez. Yalnız "füzyon özniteliklerine ölçek müdahalesinin işareti hangi akışa uygulandığına bağlıdır" der.
