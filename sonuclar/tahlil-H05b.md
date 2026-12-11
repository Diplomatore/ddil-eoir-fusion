# Tur Tahlili — K4 · H05b (H05 blok-dropout s1/s2 tamamlaması; BUDAMA §2 geri dönüş dalı) · H05 n = 3, sıfır dolgu

*deney-tahlilci · 2026-12-09 · Mod 2 (K4c). Split: sahne/val (420 kare, 10 blok). **Test kümesine bakılmadı.** Koşum başlatılmadı
(H11 dalga 3 kuyruğu hazırlandı, şef başlatır). Yerelde yalnız CPU analizi (metrics.json + preds düzeyi).*

**Girdiler:** `hipotezler/H05.md` (ön-kayıt 2026-12-08 10:56, kopya `sonuclar/analiz/H05.onkayit-kopya.md`; Sonuç bölümü 23:21), `kuyruk/k4-h05b.beklenti.json`
(03:28, k4-h05b'nin hiçbir koşumu yokken; tavan (b) İHLAL → UYARI gerekçesi `_degisiklik_gunlugu` (1)), `hipotezler/BUDAMA.md` §2 madde 1, `hipotezler/ONCELIK.md` K.1/K.5,
`sonuclar/tahlil-H11-d1.md` (H05 s0 dolgu, n = 1), `tahlil-H11-d2.md`, `tahlil-H11-d4.md`, `tahlil-H14-a0.md` (Holm m kararı), `orkestrasyon_durumu.md` 02:20 / 03:40 blokları.

**Entegrasyon (bu tahlilde):** `sonuclar/k4-h05b_sonuc.zip` (sha256 `95230663…`, Drive kopyasıyla eşit) → `sonuclar/_gelen/k4-h05b/` (arşiv, tam içerik) →
`runs/` ← `20261209-070853_yolov8_dual_md_dilim_duman_s0`, `20261209-071317_yolov8_dual_md_dilim_s1`, `20261209-081111_yolov8_dual_md_dilim_s2`;
`runs/kuyruklar/k4-h05b.{KUYRUK.done,baslat.json}`; `sonuclar/beklenti-k4-h05b-asama{1,2,3}.md`, `beklenti-ozel-k4-h05b-asama3.md`; `env/*-colab-k4-h05b.*`.
`kuyruk/k4-h05b.{jsonl,beklenti.json}` zip ↔ WS **bayt-aynı** (ön-kayıt sonradan değişmedi). Zip'te `.pt` yok; best.pt'ler Drive'da (s1, s2 9.028.213 B), H11 dalga 3 aşama 1 kopyalar.

**Koşumlar:** H05 = `20261208-100019_yolov8_dual_md_dilim_s0` (k4-h05, L4) + s1/s2 yukarıda (k4-h05b, L4). Ebeveyn H01 = `20261207-044840 / 054530 / 064208_yolov8_dual_md_s{0,1,2}`.
Duman karara girmez. **Maliyet:** KUYRUK-BİTTİ 3/3 rc = 0, 7.171,6 s ≈ **2.0 L4-sa** (plan ≈ 2.2). Epoch süresi H05/H01 = 30.95 / 30.88 s (×1.002).

**Kuyruk kapıları (Colab):** aşama 1–3 **GEÇTİ**; özel kapı **GEÇTİ (uyarılı)** — tek uyarı tavan (b) (beklenen, aşağıda). Leaderboard'lar env/.venv (scipy) ile yeniden üretildi:
`sonuclar/leaderboard.md` (temiz), `leaderboard-ddil.md`, **yeni** `leaderboard-paket.md` (baseline H01).

---

## 0. Özet kutusu

| soru | cevap |
|---|---|
| H05 − H01, sıfır dolgu, n = 3 | paket **+9.37** (s +8.15 / +9.97 / +10.00; p 0.004; 3/3), p30 +9.10, p50 +9.64; DDIL +4.44 (p 0.010); mPC +2.16 (p 0.018); karartma −0.49 (ns); temiz +0.32 (ns) |
| Sıfır-imza büyüklüğü n = 3'te tekrarlandı mı? | **Evet, büyüyerek.** s1/s2'nin ikisi de s0'dan büyük (+10.0); tavan (b) (+8.0) seed ortalamasında ve **her seed'de ayrı ayrı** aşıldı. Ortalamaya gerileme yok |
| ÖLDÜR (vi) n = 3'te | **TEYİT (değişmedi).** (vi) s0 kapısının olayıdır, s1/s2 onu değiştiremez (kart metni, BUDAMA §1). Bağımsız ikinci yol: n = 3'te de tavan (b) bayraklı → TUT kuralının "tavan bayrağı yok" şartı tutmuyor, (vi) olmasaydı bile sonuç TUT değil İNCELE olurdu; İNCELE H11 d1'de (n = 1) "sıfır imzası" diye kapandı, n = 3 kapanışı H11 dalga 3'te |
| Tavan (b) seviyesi | Kart düzeyinde **KIRMIZI BAYRAK sürer** (eşik aynen, +9.37 > +8.0). k4-h05b kuyruğunda UYARI seviyesi koşumdan önce yazılmış gerekçeyle (teşhis kapalı) — doğru uygulanmış, kuyruk durmadı, başka tavan tetiklenmedi |
| Kırmızı bayrak sayısı | **1** (tavan (b), bilinen; teşhisi n = 1'de kapalı, n = 3'te açık kalan tek parça: gerçekçi dolgu) + 2 ödünleşim notu (FPPI p50 ×1.9; tutma p30 0.917 eşiğe 0.03) |
| GF karşısında | DDIL δ +1.09 → **GF-EŞİT**; paket δ +4.69 (ρ ≈ 2) sayısal GF-ÜSTÜ ama tavan bayraklı + asimetri → katkı değil (§6) |
| Holm {H05, H07, H14}, m = 3 | H05 **p ≡ 1** kalır (tavan bayraklı iddia test edilmez). Duyarlılık: H05'in ham p'si (0.004) kullanılsa bile H07 düzeltilmiş p = 0.140 > 0.05 → **hiçbir Özet kararı değişmez** |
| Makaleye ne girer | "Sıfır dolgulu blok kaybıyla eğitim, sıfır dolgulu paket kaybında üç tohumda da ≈ +9 puan" (n = 3, geçerli ölçüm) + "bu kazanç gerçekçi dolguda kalıyor mu" → **H11 dalga 3 bekleniyor** (öngörü: ÇÖKTÜ, P ≈ 0.85) |
| Sıradaki | H11 dalga 3 (`kuyruk/k4-h11-h05t.jsonl`, beklenti hazır, yerel ~15 dk) — GPU k4-h15-v2'den boşalınca şef başlatır |

---

## 1. Ölçüm okuması (metrics.json, seed-eşli, n = 3; `sonuclar/analiz/tahlil_h05b_metrik.json`)

| metrik | H05 ort ± sd | H01 ort ± sd | Δ̄ (H05 − H01) | seed farkları s0 / s1 / s2 | p (eşli t, df 2) | + |
|---|---|---|---|---|---|---|
| **paket ort. (ana, kart)** | 31.00 ± 0.63 | 21.62 ± 0.71 | **+9.37** | +8.15 / +9.97 / +10.00 | **0.004** | 3/3 |
| p30 | 31.81 ± 0.77 | 22.71 ± 0.77 | +9.10 | +7.82 / +9.88 / +9.60 | 0.005 | 3/3 |
| p50 | 30.18 ± 0.50 | 20.54 ± 0.70 | +9.64 | +8.48 / +10.05 / +10.39 | 0.004 | 3/3 |
| DDIL (korkuluk) | 28.61 ± 0.74 | 24.17 ± 0.40 | +4.44 | +3.61 / +4.60 / +5.12 | 0.010 | 3/3 |
| karartma ort. | 26.23 ± 0.86 | 26.72 ± 0.23 | −0.49 | −0.93 / −0.77 / +0.24 | 0.31 | 1/3 |
| ↳ RGB karartma | 30.37 ± 0.02 | 31.06 ± 0.32 | −0.69 | −0.37 / −0.69 / −1.00 | 0.063 | 0/3 |
| ↳ IR karartma | 22.09 ± 1.71 | 22.38 ± 0.27 | −0.29 | −1.49 / −0.86 / +1.48 | 0.78 | 1/3 |
| foto ort. (tamamen görülmemiş) | 17.94 ± 0.29 | 18.07 ± 0.40 | −0.13 | −0.42 / −0.05 / +0.08 | 0.48 | 1/3 |
| mPC | 23.28 ± 0.30 | 21.12 ± 0.22 | +2.16 | +1.59 / +2.27 / +2.60 | 0.018 | 3/3 |
| görülmemiş ort. (H01 tanımı, dipnotlu) | 22.29 ± 0.21 | 19.26 ± 0.34 | +3.04 | +2.44 / +3.29 / +3.38 | 0.010 | 3/3 |
| temiz mAP50 | 35.36 ± 0.98 | 35.03 ± 1.38 | +0.32 | −1.01 / −0.07 / +2.04 | 0.75 | 1/3 |
| mAP50-95 | 21.46 ± 0.34 | 20.93 ± 0.67 | +0.53 | +0.21 / −0.04 / +1.43 | 0.36 | 2/3 |
| tutma p30 / p50 | 0.900 / 0.854 | 0.649 / 0.587 | +0.25 / +0.27 | 3/3 | 0.003 / 0.001 | |
| FPPI temiz | 3.33 | 3.05 | +0.28 | −0.32 / +1.66 / −0.49 | 0.72 | |
| **FPPI p50** | **2.76** | 1.46 | **+1.30 (×1.9)** | +1.23 / +2.12 / +0.54 | 0.11 | 3/3 |
| epoch_sure_sn / gecikme_ms | 30.95 / 11.79 | 30.88 / 11.51 | ×1.002 / ×1.024 | | | |
| param | 4.362.434 | 4.362.434 | 0 | | | |

**Okuma.** Kartın ana metriğinde etki büyük, tutarlı ve kesin (3/3, p 0.004). Kazanç **tamamen paket ailesinde**: karartma (eğitimde görülen) ve foto (görülmeyen) farkları
seed gürültüsü içinde, temiz korunmuş. DDIL ve mPC'deki artış yalnız paket payından geliyor (DDIL = (kar + paket)/2 → (−0.49 + 9.37)/2 = +4.44 ✓; mPC aritmetiği de tutuyor).
Ön-kayıtlı bantlarla: paket +9.37 ≫ bant **[+0.5, +4.5]**; p50 +9.64 > [+1, +6]; p30 +9.10 > [0, +3.5]; DDIL +4.44 > [−0.75, +2.5]; karartma, foto, mPC, temiz bant içinde.
**Bant dışı olan yalnız paket ailesi** — tam da sıfır-imza açıklamasının öngördüğü yer (tahlil-H11-d1 §4b).

**Değişiklik devrede mi (plasebo, `md_sayim`):** dört mod oranı s1 0.0754/0.0751/0.0747/0.0745, s2 0.0747/0.0751/0.0752/0.0751 (hedef 0.075); ikisi birden 0; blok piksel oranı 0.399 / 0.401;
tam-genişlik bant %0.20 / %0.19 (< %1); temiz 0.700. Ebeveynle bit-bit aynı sonuç yok. Best epoch s1 84, s2 99 (H01 s1 92, s2 49) — eğitim eğrisi patolojisi yok.

**Preds düzeyi (GF ile aynı boru hattı, `sonuclar/analiz/tahlil_h05b.json`, `tur_tahlil.py`):** Δ̄ paket **+9.59** (s +8.40 / +10.33 / +10.03), p30 +9.33, p50 +9.85, DDIL +4.55,
karartma −0.49, foto −0.15, mPC +2.20, temiz +0.35. metrics.json ile aynı tablo (fark ≤ 0.25, COCO ↔ preds AP yolu); hiçbir işaret değişmiyor.

## 2. Kartın kuralları (H05.md "Öldürme kuralı", birebir; MDE_paket = 2.15)

| kural | ölçülen | tetiklendi mi |
|---|---|---|
| (i) Δ̄ paket < 2.15 | +9.37 | hayır |
| (ii) Δ̄ DDIL < 0 | +4.44 | hayır |
| (iii) Δ̄ karartma < −2.0 | −0.49 | hayır |
| (iv) Δ̄ temiz < −1.0 | +0.32 | hayır |
| (v) epoch > 1.25× ya da gecikme > 1.5× | ×1.002 / ×1.024 | hayır |
| **(vi) s0 kapısı geçilemedi** | k4-h05 aşama 2 İHLAL (tavan (b), Δ_s0 +8.15) | **evet (olay, n = 1'de; s1/s2 değiştiremez)** |
| TUT: paket ≥ 2.15; p < 0.05 ya da 3/3; blok ≥ 7/10 ya da GA alt > 0; DDIL ≥ 0; mPC ≥ 0; temiz koruma | hepsi sağlanıyor (blok 10/10, GA [+5.1, +17.8]; §3) | — |
| TUT: **tavan bayrağı yok** | **tavan (b) bayraklı** | **sağlanmıyor** |

**Etiket: ÖLDÜR (vi) — TEYİT, n = 3'te değişmedi.** İki bağımsız gerekçe:
1. **Kural metni:** (vi) s0 kapısının sonucudur; BUDAMA §1 ve k4-h05b ön-kaydı "H05 KARARI DEĞİŞMEZ" diye koşumdan önce yazdı. s1/s2'nin amacı karar değil, sıfır-imza bulgusunun n = 3'ü.
2. **Sonuçtan bağımsız sağlama:** (vi) hiç olmasaydı bile n = 3'te TUT verilemezdi, çünkü tavan (b) ortalamada ve her seed'de aşıldı (kart: "herhangi biri → KIRMIZI BAYRAK, TUT yok, İNCELE").
   O İNCELE'nin teşhisi H11 d1'de "geçerli ölçüm, geçersiz iddia: sıfır-dolgu imzası" diye kapandı (n = 1). **n = 3'te o teşhisin sıfır tarafı tekrarlandı, gerçekçi dolgu tarafı H11 dalga 3'te.**
   Dalga 3 KORUNDU çıkarsa (öngörü P ≈ 0.01) bu satır yeniden açılır ve şefe gider; kart kararı yine (vi) kalır, ama makale cümlesi değişir (§7).

**"Kartın beklentisi tutmadı, ama ters yönde değil"** — bu bir beklenti-ihlali mi? Evet, büyüklük ihlali (bant üst ucu +4.5, ölçülen ×2.1). Arıza alarmı olarak ele alındı (n = 1'de)
ve dışlandı: bayt-aynılık, eşleme, plasebo sayaçları, ref/ek ağırlık eşitliği temiz; açıklama mekanizma ile ölçülü (H01'in sıfır şeritte düşen modalitenin sağlam kısmını da bastırması;
IR-düştü sağlam-şerit duyarlılığı H01 0.290 → H05 0.583). s1/s2 bu açıklamanın öngördüğü deseni verdi: kazanç paket ailesine hapsolmuş, karartma/foto/temiz değişmemiş.
Başka bir arıza imzası (temiz sıçraması, tutma > 0.95, p30 ≫ p50) **yok**.

## 3. Blok tutarlılığı ve blok-bootstrap (preds düzeyi, seed ortalaması; 10 sahne bloğu, 1.000 örnek, rng 0)

| analiz (H05 − H01) | blok + / − | blok Δ'ları (B01…B10) | bootstrap Δ (%95 GA) | P(Δ ≤ 0) |
|---|---|---|---|---|
| **paket** | **10 / 0** | +28.5, +23.5, +9.5, +5.6, +13.7, +1.2, +1.2, +7.1, +0.0, +1.2 | **+9.70 [+5.11, +17.77]** | 0.000 |
| DDIL | 9 / 1 | +15.1, +10.5, +5.0, +2.1, +7.1, +2.6, +0.0, +2.9, −2.6, +0.7 | +4.61 [+2.39, +8.69] | 0.000 |
| mPC | 8 / 2 | | +2.26 [+1.30, +4.27] | 0.000 |
| karartma | 5 / 5 | | −0.48 [−1.49, +0.70] | 0.79 |
| temiz | 6 / 3 | (B06 −8.15) | +0.20 [−0.96, +0.96] | 0.28 |

- Kartın TUT koşulundaki blok şartı (≥ 7/10 ya da GA alt > 0) **iki yoldan da** sağlanıyor: 10/10 ve GA [+5.1, +17.8]. Etki sahneye yayılmış, tek blok taşımıyor.
- **Heterojenlik (bilgi):** paket kazancı B01–B02'de +23…+29, B06/B07/B09/B10'da ≈ +0…+1. Sıfır-imza açıklamasıyla uyumlu bir okuma: kazanç, H01'in sıfır şeritte modaliteyi
  küresel bastırdığı (çok nesneli, düşen modaliteye bağımlı) sahnelerde büyük. Blok başına mekanizma testi yapılmadı, yorum keşifsel.
- Karartma ve temiz blok düzeyinde de nötr → kazanç paket ailesine hapsolmuş (§1 okumasıyla aynı).

## 4. Kırmızı bayrak taraması (S/D/I)

| tavan / bayrak | ölçülen (n = 3) | durum |
|---|---|---|
| (a) tutma > 0.95 (herhangi seed) | p30 en çok 0.9165 (s2), p50 en çok 0.869 | temiz — **eşiğe 0.03**; sıfır dolgu imzasıyla tutarlı yükseklik (H01 en çok 0.69) |
| **(b) Δ̄ paket > +8.0** | **+9.37** (s0 +8.15, s1 +9.97, s2 +10.00) | **KIRMIZI BAYRAK (kart düzeyi)** — teşhis: sıfır imzası (n = 1 kapalı); kuyrukta önceden yazılı UYARI |
| (c) IR kar. > 27.88 / RGB kar. > 33.83 | 22.09 / 30.37 | temiz |
| (d) Δ̄ temiz > +3 | +0.32 (s2 +2.04) | temiz |
| (e) Δ̄ DDIL > +5.0 | +4.44 (s2 tek başına +5.12) | temiz — **eşiğe 0.56**; DDIL'in yarısı paket olduğu için (b)'nin gölgesi, bağımsız bayrak değil |
| (f) Δ̄p30 − Δ̄p50 > +3 | −0.54 (p50 kazancı büyük, kartın mekanizma yönü) | temiz |
| Bit-bit aynı (plasebo) | hayır; md_sayim hedefte | temiz |
| n < 3 | n = 3 | temiz |
| İkincil bedel | FPPI p50 +1.30 (×1.9, 3/3 +); s0'da kayıp-şerit FP ×2.7 (tahlil-H11-d1 §4c) | **ödünleşim notu** — kazanç kısmen düşük güvenli geri çağırma artışıyla geliyor |
| Beklentinin tersi | yok (yön doğru, büyüklük ×2) | — |
| Doygunluk / seed gürültüsü içi Δ | hayır (Δ ≫ σ) | — |

**Kırmızı bayrak sayısı: 1** (tavan (b)). Yeni bayrak yok.

## 5. Holm ailesi {H05, H07, H14}, m = 3 (şef kararı, tahlil-H14-a0 §3)

- Ailedeki H05 testi "H05 paket" (blok-dropout paket kaybını iyileştirir). Bu iddia kart gereği **kurulamaz**: tavan (b) bayraklı, "teşhis bitene kadar hiçbir cümle kurulmaz",
  teşhis "sıfır imzası" dedi. Bu yüzden H05 **p ≡ 1** (ret yok) kalır — H14.md satır 28'de H07 sonucu görülmeden yazılan beyanla aynı ("H05 paket (p = 1 kabul)").
- **Bunu şimdi değiştirmek sonuç-güdümlü olur:** ham p 0.004 görüldükten sonra aileye sokulursa H05 Holm'dan geçer (0.004 < 0.0167) ve "bulduk" cümlesine kapı açılır —
  oysa ölçülen şey kartın kendi tanımıyla geçersiz iddia. Çıpa ilkesi.
- **Duyarlılık (karar dışı):** H05 ham p kullanılsa: sıralı p {0.004, 0.070, 1} → H05 reddedilir, H07 düzeltilmiş p = max(3·0.004, 2·0.070) = **0.140**; kullanılmazsa H07 = 3·0.070 = **0.209**.
  **H07 her iki okumada > 0.05** → H07'nin "keşifsel" statüsü değişmez. Ailenin hiçbir üyesi Özet/Giriş'e "bulduk" diye girmez.

## 6. Geç-füzyon karşılaştırması (bilgi; etiket TUT/ÖLDÜR'ü değiştirmez)

δ = H05 − GF (∪+NMS, preds, seed-eşli; GF = dondurulmuş `gec_fuzyon_tabani.json` tanımı):

| analiz | δ̄ (s0 / s1 / s2) | blok + | bootstrap GA | etiket (kart kuralı, MDE 1.3) |
|---|---|---|---|---|
| **DDIL** (birincil) | **+1.09** (+2.79 / −0.70 / +1.17) | 6/10 | [−0.68, +2.19] | **GF-EŞİT** |
| paket | **+4.69** (+7.24 / +2.29 / +4.54) | 7/10 | [+2.64, +7.38] | sayısal olarak GF-ÜSTÜ (δ ≥ 1.3, blok ≥ 7) — **kurulamaz**, aşağıda |
| karartma | −2.51 (3/3 −) | 1/10 | [−5.50, −1.14] | GF-ALTI |
| temiz | +2.68 (3/3 +) | 6/10 | [−0.03, +3.92] | ek koşul (temiz ≥ GF − 1) sağlanıyor |

ρ (açık kapatma, preds): **paket 1.96** (H01 → GF paket açığını ≈ 2 kez kapatıp geçiyor), DDIL 1.31, karartma −0.24, mPC 1.18.

- **Paket "GF-ÜSTÜ" sayısı makaleye katkı diye girmez:** (1) tavan (b) bayraklı ölçüm; (2) kartın asimetri beyanı — GF uzmanları hiçbir artırım görmedi, H05 sıfır blok gördü;
  (3) ρ_paket ≈ 2: eğitimde artırımsız iki uzmanın paket üstünlüğünü bir artırımla iki katı geçmek, kartın tavan gerekçesinde "beklenmez" diye yazılmıştı. Sıfır dolgunun GF'yi
  kayırdığı da ayrıca ölçüldü (tahlil-H11-d2: bozulan uzman siyah şeritte tespit üretmiyor). Bu satır yalnız "sıfır dolguda sıralama: H05 > GF > H01" betimlemesi olarak, dolgu sonuçlarıyla yan yana verilebilir.
- s0'da gerçekçi dolguda H05 − GF: gri −1.97, önceki satır +0.96 (tahlil-H11-d1, n = 1). n = 3 karşılığı dalga 3 + GF ek dolguları (d2'de hazır) ile hesaplanır.

## 7. H11 dalga 3 (H05 s1/s2 gri/satır dolgu) — kuyruk hazır, BAŞLATILMADI

- `varyantlar/h11_dolgu/h05t_hazirla.py` koşuldu (13:24): `modeller.py` dalga 3'e `h05_s1 = 20261209-071317…`, `h05_s2 = 20261209-081111…` eklendi;
  `kuyruk/k4-h11-h05t.beklenti.json` ön-kaydı yazıldı (k4-h11-h05t'nin hiçbir koşumu yokken). `kuyruk/k4-h11-h05t.jsonl` (03:31 taslağı) değişiklik gerektirmedi:
  aşama 1 ağırlık kopyası (Drive → `runs/<id>/egitim/weights/`, sha256), aşama 2 sıfır ref × 2 (tavan (a), durdurur), aşama 3 gri/satır × 2. Yerel GTX 1650, ≈ 15 dk, 0 L4.
- **Tahlilci öngörüsü** beklenti dosyasına kural olmayan alan olarak eklendi (`tahlilci_ongorusu_n3`; kurallar bayt-aynı, ilk hâl `sonuclar/_gelen/k4-h05b/k4-h11-h05t.beklenti.ILK.json`):
  Δ_gri seed başına [−2.5, +2.0], Δ_satır [−3.0, +1.5], R̄ < 0.2 → **ÇÖKTÜ 0.85 / ARA 0.14 / KORUNDU 0.01**. Gerekçe: KORUNDU için H05 gri ≥ H01 gri + 0.6·Δ_0 ≈ 29.3
  (D_G(H05) ≈ −1.5) gerekir; s0'da −7.15. n = 3'te ÇÖKTÜ sınırı Δ̄_f < 0.3·Δ̄_0 ≈ 2.8.
- **Şefe iki uyarı (karar şefte):**
  1. **Tavan (a) büyük olasılıkla tetiklenir** (±0.01; d1'de H05 s0 p50 0.018, d2'de 3/36 hücre, d4'te CFT 0.13; d4 teşhisi: GTX 1650 = CPU-FP32 bit-eşit, sapan Colab L4).
     Emsal yolu: aşama 2'de durur → preds testi (kutu sayıları birebir, ortak kutu ≥ %95) → yalnız aşama-3 satırlı `-v2`, beklenti bayt-aynı (~5 dk kayıp).
     Alternatif (H05b'de tavan (b) için yapılan emsal): başlatmadan **önce** (a)'yı UYARI'ya indirip gerekçeyi `_degisiklik_gunlugu`'na yazmak + aşama 2'ye preds testi kuralı eklemek.
     Eşik değişmez, yalnız seviye; ikisi de meşru — tahlilci tercihi birincisi (kapı bir kez daha bağımsız denetim yapmış olur).
  2. **Özet komutu `ozet --dalga 4` olmalı, `--dalga 3` değil.** `ozet` kümülatif (1..N) ve `sonuclar/analiz/h11_dolgu.json`'ı ezer; şu anki dosya `dalga: 4` (CFT Kol A|B dahil).
     `--dalga 3` d4 sonuçlarını dosyadan düşürür. Beklenti `_aciklama`'sındaki "--dalga 3" ifadesi bu açıdan eksik (kural değil, değiştirmedim).
- Dalga 3 sıfır ref koşumları (aşama 2) H05 s1/s2 için **mekanizma metriğini** (p50 kayıp-şerit / sağlam-şerit duyarlılık kazancı, kart ölçütü ≥ 2; s0'da 0.79) de üretecek → n = 3 mekanizma okuması orada.

## 8. Sonraki tura öneri ve bütçe görüşü

- **Öneri:** H05 hattında yeni L4 koşumu **yok**. Tek kalan ölçüm yerel H11 dalga 3. Ardından `ozet --dalga 4` + H05 | H01 n = 3 etiketi bu dosyaya Ek olarak, taslak §5.5 ve başarısız denemeler satırı güncellenir.
  H06 / H08 / GF-blok için K.5 tablosundaki "ÖLDÜR (vi)" satırı geçerli (H06 BUDAMA'yla bırakıldı; geri dönüş koşulu §2 madde 2'ye bağlı, H05b onu etkilemez).
- **İsteğe bağlı (karar dışı, şef):** H15 kartının isteğe bağlı H05 | H01 satırı (gerçek kodek gizlemesi) n = 1 olarak ön-kayıtlı (`h15_h05_s0` koştu). s1/s2 ağırlıkları
  dalga 3 aşama 1'de yerele inince aynı satır yerel ≈ 2 × 6 dk ile n = 3'e tamamlanabilir; ön-kayıtta n = 1 yazdığı için **betimleyici, sonradan eklenen** diye beyan edilmeli.
- **Durma sayacı:** mPC +2.16 sıfır-imzalı paket payından geliyor; H05 n = 1 kararıyla aynı gerekçeyle "≥ +1.0" diye **sayılmaz**.
- **Bütçe:** H05b 2.0 L4-sa (plan 2.2). Bütçe sınırı kullanıcı kararıyla kalktı; en değerli kullanım K5 (test kilidi, OOD). H05 için ek seed ya da kol önerilmez.
- **Hata kütlesi hâlâ nerede:** gerçekçi dolguda paket açığı H01 → GF: gri −3.47, önceki satır ≈ 0 (taslak Tablo 7, tahlil-H11-d2). Blok-dropout bu açığa
  gerçekçi dolguda bir şey eklemiyor (n = 1; n = 3 dalga 3'te). Yeni kart önerilmiyor (BUDAMA: yeni kart yazılmaz).

## 9. Öğrenilen (başarısız denemeler tablosu, n = 3)

"Sıfır dolgulu bloklarla kısmi-kayıp artırımı, sıfır dolgulu paket kaybında üç tohumda da H01'e göre +8.2 / +10.0 / +10.0 puan kazandırdı (Δ̄ +9.4, p 0.004) ve önceden yazılmış
'görülmemiş kadar iyi' tavanını (+8.0) her tohumda aştı. Kazanç yalnız paket ailesinde (karartma −0.5, foto −0.1, temiz +0.3; hepsi gürültü içinde) ve düşük güvenli tespit artışıyla
(FPPI p50 ×1.9) geliyor. Tek tohumlu dolgu testi kazancın gri/önceki-satır gizlemede kaybolduğunu göstermişti (−1.2 / −0.6); üç tohumlu dolgu testi [H11 dalga 3: …]. Kart ÖLDÜR (vi)."

## 10. Arıza tablosu

Yeni arıza yok (k4-h05b 3/3 rc = 0, kapılar geçti). Önceki satırlara ek öneri yok.

## 11. Tekrar üretim

```
PYTHONUTF8=1 env/.venv/Scripts/python.exe -I -X utf8 scripts/analiz/h05b_metrik.py --ws .            # §1, §2 → sonuclar/analiz/tahlil_h05b_metrik.json
PYTHONUTF8=1 env/.venv/Scripts/python.exe -I -X utf8 scripts/analiz/tur_tahlil.py --ws . \
  --varyant 20261208-100019_yolov8_dual_md_dilim_s0,20261209-071317_yolov8_dual_md_dilim_s1,20261209-081111_yolov8_dual_md_dilim_s2 \
  --ebeveyn 20261207-044840_yolov8_dual_md_s0,20261207-054530_yolov8_dual_md_s1,20261207-064208_yolov8_dual_md_s2 \
  --bootstrap-analizler ddil,karartma,temiz,paket,mpc --cikti sonuclar/analiz/tahlil_h05b.json    # §1 preds, §3, §6
# leaderboard: tools/leaderboard.py --kok . --metrik {val_map50 | val_map50_ddil_ort | val_map50_paket_ort --baseline yolov8_dual_md}
```
`tur_tahlil.py`'ye geriye uyumlu `--bootstrap-analizler` argümanı eklendi (varsayılan eski davranış: ddil,karartma,temiz; RNG örnekleri aynı).

---

## Ek — Taslak H05 paragrafı önerisi (ham-taslak §5.5 "Kapsam" + başarısız denemeler satırı; karar şef/kullanıcı)

**Şimdi yazılabilecek hâl (dalga 3 öncesi; sayılar n = 3 sıfır, n = 1 dolgu):**

> **Örnek olay: sıfır dolguyla eğitmek, sıfır dolguyla ölçülen kazancı şişirir.** Kısmi kaybı eğitimde göstermek için modalite-dropout'un tam-kare sıfırlamasının yarısını
> rastgele kare blokların sıfırlanmasına ayırdık (blok-dropout; toplam bozma oranı ve temiz görüntüler aynı). Sıfır dolgulu paket kaybında bu model üç tohumun üçünde de
> dropout modelini geçti: +8.2, +10.0 ve +10.0 puan (ortalama +9.4, p = 0.004). Kazanç önceden yazdığımız "görülmemiş kadar iyi" eşiğini (+8) her tohumda aştı ve
> yalnız paket ailesinde kaldı: tam karartma (−0.5), fotometrik bozulmalar (−0.1) ve temiz doğruluk (+0.3) değişmedi; buna karşılık p50'de kare başına sahte tespit 1.5'ten 2.8'e çıktı.
> Bu desen, ağın kayıp şeritleri doldurmayı değil, siyah şeridi tanımayı öğrendiğini düşündürüyordu. Aynı kayıp gri ya da önceki satırla gizlendiğinde kazanç kayboldu
> (tek tohumda −1.2 ve −0.6) [n = 3: BEKLİYOR H11 dalga 3]. Kazancın büyüğü kayıp değil sağlam şeritlerdeydi: dropout modeli sıfır şerit görünce modalitenin sağlam kısmını da
> bastırıyor, blok-dropout bu kusuru geri alıyordu. Bu yüzden blok-dropout'u yöntem olarak önermiyoruz; örneği, sıfır dolgulu kayıp simülasyonunun yöntem karşılaştırmasını
> nasıl yanıltabileceğini göstermek için veriyoruz.

**Başarısız denemeler tablosu satırı (H05 + H05 s1/s2 satırları birleşir):**

| deneme | soru | durum | ne öğrendik | karar türü |
|---|---|---|---|---|
| **Blok-dropout** (sıfır dolgulu kısmi kayıp artırımı) | eğitimde kısmi kayıp görmek paket dayanıklılığını artırır mı? | s0 kapısında durdu (**ÖLDÜR**); s1/s2 tanı için tamamlandı (n = 3) | Sıfır dolguda +9.4 (3/3, her tohum tavanın üstünde); gerçekçi dolguda kazanç yok [n = 3 BEKLİYOR]; sıfır dolguda bile kazancın büyüğü sağlam şeritlerde (oran 0.79, önceden yazılan ≥ 2) | ön-kayıtlı s0 kapısı + ön-kayıtlı tavan |

**Dalga 3 ÇÖKTÜ (n = 3) çıkarsa** son iki cümle: "Aynı kayıp gri ya da önceki satırla gizlendiğinde kazanç üç tohumda da kayboldu (… / …; korunan oran … / …, önceden yazılan
ÇÖKTÜ eşiği < 0.3)." ve §5.5 Kapsam'daki "tek tohum" ifadesi kalkar; **"Dolgu biçimi sonucu çevirir" cümlesi H05 için n = 3'le kurulabilir** (H01|dual ve Kol A|Kol B'de yalnız büyüklük değişiyor —
bu ayrım korunur: çevirme yalnız eğitimde sıfır gören modelde). ONCELIK K.1'in ≥ 3 seed şartı o zaman sağlanır; Özet/Giriş'e girmesi için H13/H15 emsalindeki şart (3/3 aynı yön + blok-bootstrap GA'nın eşiği dışlaması) ayrıca okunur. Holm'a girmez (analiz bulgusu, H11).
**ARA çıkarsa:** "kısmen korunur" + R değerleri; "çevirir" cümlesi kurulmaz. **KORUNDU çıkarsa:** paragraf geri çekilir, §2 sağlaması yeniden açılır, şefe gider.
