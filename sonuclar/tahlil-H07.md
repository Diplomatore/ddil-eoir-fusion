# Tahlil — H07 (baskınlığın nedensel testi: yalnız RGB dalı COCO başlatmalı dual YOLOv8n; Kol N dropout'suz / Kol D p_d 0.30; tanı kolu RGB-only COCO)

*deney-tahlilci · 2026-12-09 · Mod 2 (K4c, keşif kartı; durma sayacına girmez, Holm ailesi {H05, H07, H14} üyesi) · yalnız CPU, test kümesine bakılmadı*

**Girdiler:** `hipotezler/H07.md` (ön-kayıt, mtime 2026-12-08 11:14:11 TR; sha256 `36f67e9c…`; kopya `sonuclar/analiz/H07.onkayit-kopya.md`, mtime korundu),
`kuyruk/k4-h07.beklenti.json` (13:03:42 TR), `kuyruk/k4-h07-devam1(.beklenti).json`, `hipotezler/ONCELIK.md` (Holm ailesi, K.1), `orkestrasyon_durumu.md` (05:58 kopma satırı, 09:35 H14 bloğu),
`taslak/eleştiri.docx` (§ "ön-eğitim asimetrisi").
**Ön-kayıt zamanı (M1):** kart 11:14 < yerel duman 12:56 < beklenti 13:03 < ilk Colab koşumu 20:56 UTC (23:56 TR). ✓
**Entegrasyon:** `k4-h07_sonuc.zip` Drive'a geç düştü. Önce Drive `runs/` altından defter hücre 6'nın seçim mantığıyla (config `kuyruk` ∈ {k4-h07, k4-h07-devam1}, `.pt` hariç) `sonuclar/_gelen/k4-h07/` altına kopyalandı. Zip gelince `sonuclar/k4-h07_sonuc.zip` (sha256 `6b58ad83…`) olarak arşivlendi: 345 dosyanın 345'i kopyayla **bayt-aynı**. 12 koşum `runs/` altına alındı (üzerine yazma yok). Kuyruk damgaları, kapı raporları ve `env/ortam-colab-k4-h07.json` da alındı. `kuyruk/k4-h07.*` yerel sürümle bayt-aynı.
**Yetim:** `20261209-024238_yolov8_dual_rgbcoco_md_s1` (oturum kopması, epoch 30/100, `.done` yok) yalnız `_gelen/` altında. `runs/` altına alınmadı, **hiçbir sayıya girmedi** (betik `assert` ile dışlıyor).

**Koşumlar (karar):**
- Kol N `yolov8_dual_rgbcoco`: `20261208-210145_s0`, `-215730_s1`, `-225228_s2`
- Kol D `yolov8_dual_rgbcoco_md`: `20261209-014541_s0` (k4-h07), `-043907_s1`, `-053808_s2` (k4-h07-devam1)
- Tanı kolu `yolov8_rgb_coco`: `20261208-234737_s0`, `20261209-002655_s1`, `-010612_s2`
- Sıfırdan hücre: taban `yolov8_dual` (`20261206-145017/170559/192142`), H01 `yolov8_dual_md` (`20261207-044840/054530/064208`). Tek-modalite: `yolov8_rgb`, `yolov8_ir` (K3). CFT satırları: tahlil-H04 koşumları.

**Üretilen:** `scripts/analiz/h07_baskinlik.py` → `sonuclar/analiz/h07_baskinlik.json` (+ `.log`). Kartın D, A, c, K, c_tavan tanımları, Welch t (scipy, `env/.venv`), blok-bootstrap (10 blok, 1.000 tekrar, rng 0, aynı blok örneği dört hücrenin bütün seed ve senaryolarına uygulanıyor, preds düzeyi), etiket kuralı birebir, tavan (a)–(e), paket kırılımı, karar dışı GF kontrolü.
Kapı raporları: `beklenti-k4-h07-asama4.md` (s0, n=1 → yalnız min_kosum UYARISI), `beklenti-k4-h07-devam1-asama4.md` (s1–s2, aynı uyarı), `beklenti-ozel-k4-h07-asama4.md` (n=3, **GEÇTİ**, 8/8 OK). Leaderboard yenilendi (`sonuclar/leaderboard.md/csv`, 225 koşum, baseline `yolov8_dual`).

---

## 0. Özet kutusu

| | |
|---|---|
| **Etiket (betik, kart kuralı)** | **DESTEKLENDİ (H_B), tam tersine dönme.** Ama Özet/Giriş eşiğini geçmiyor (Holm, §4). Makaleye **keşifsel** olarak girer |
| Manipülasyon (ΔD) | D: taban **+0.319** → Kol N **−0.215 ± 0.134** (s −0.154 / −0.369 / −0.123, 3/3 < 0). **ΔD = −0.535**, Welch p **0.016**, GA **[−0.73, −0.41]**. 9/9 bilgi veren blokta negatif |
| Birincil (ΔK) | K: sıfırdan **+0.317 ± 0.040** → RGB-COCO **−0.003 ± 0.164** (s −0.074 / **+0.184** / −0.120). **ΔK = −0.321**, Welch p **0.070**, max K_coco 0.184 < min K_sıfırdan 0.272 (sıralama koşulu ✓), GA **[−0.95, −0.03]** (üst sınır < 0 ✓). Eğim ΔK/ΔD = **0.60** (önsel 0.50, aralık 0.25–1.0) |
| Kart öngörüsüyle konum | ΔD aralıkta (−0.10…−0.80; merkez −0.35). ΔK, H_B aralığının üst ucunda (−0.09…−0.35). ΔA −6.87, aralıkta (−2…−12) |
| Tam dönmenin ek öngörüsü | sign(K̄_coco) < 0 **TUTMADI**: K̄ = −0.003, GA [−0.29, +0.22]. Asimetri ters dönmedi, **sıfırlandı** (c_RGBkar 0.626 ≈ c_IRkar 0.630) |
| c_tavan (kartın ayrım ölçüsü) | Açık, ayakta kalanın tek-modalite tavanına oranlanınca kayma **yok**: ΔK_tavan = **−0.051**, p 0.56. Ön-eğitim baskınlıkla birlikte RGB tavanını da yükseltti (tanı kolu +9.45). Baskınlık ile ayakta kalan dalın kalitesi bu müdahalede **ayrışmıyor** |
| Holm {H05, H07, H14} | H07 ham p 0.070 → düzeltilmiş 0.209 (m=3) / 0.139 (m=2, H14 sayılmazsa). **Her okumada > 0.05** → Özet/Giriş'te "bulduk" cümlesi yok |
| Tavan bayrakları (a)–(e) | **0** (betik + özel kapı) |
| Yorum/kapsam bayrakları | **6** (engelleyici değil, §3): Holm/p, c_tavan, K̄≈0, s1 aykırı + varyans, ΔK blok tutarlılığı zayıf, Kol D'de IR-tek yol bedeli |
| Ön-eğitim asimetrisi itirazı (0 L4) | RGB-eşli GF kontrolü: Kol D − GF(RGB-COCO ∪ IR) DDIL **−4.61** (3/3, p 0.004, 0/10 blok, GA [−9.18, −2.16]). Sıfırdan karşılaştırmada −3.46. **Açık kapanmadı, büyüdü** (§6) |
| Bütçe | ≈ 7.95 L4-sa (7.67 damgalı + yetim ≈ 0.26). Plan 7.9, tavan 8.5 ✓ |

---

## 1. Kapılar ve bütünlük

| denetim | sonuç |
|---|---|
| Manipülasyon kapısı (s0) | ΔD_s0 = −0.1537 − 0.285 = **−0.439** ≤ −0.05 → Kol D açıldı (`stdout.log` ön-kapı d0). n=3 kurtarma dalına gerek kalmadı |
| Patoloji kapısı | N_s0 temiz 39.03 ≥ 30.26 ✓. D_s0 temiz 36.67 ≥ 32.28 ✓. epoch_sure 30.2 / 30.9 sn ≤ 38.5 ✓ (d12 ön-kapısı s1/s2'de OK) |
| Yükleme | Altı dual koşumda `h07_yuklenen_tensor` 150, `bit_esit_kopya` true, pin sha256 `f59b3d83…` eşleşiyor. Küresel RNG değişmedi. `param_sayisi` 4.362.434 (değişmedi) |
| Dropout özdeşliği | Kol D `md_sayim.json` = H01 `md_sayim.json`, **3/3 seed bayt-aynı** (aynı maske dizisi). Değişen tek şey başlatma ✓ |
| Bit-bit aynı sonuç (plasebo) | Yok: Kol N ≠ taban, Kol D ≠ H01 (bütün senaryolarda) |
| Gecikme / süre | gecikme 11.1–12.5 ms (taban 11.9). Epoch süresi Kol N −0.58 sn (p 0.004, ihmal edilir) |
| preds ↔ metrics.json | Karartmada en çok 2.23 puan (Kol N s0 IR kar.), temizde ≤ 1.19. Bilinen güven ≥ 0.01 kesimi; düşük mAP'li senaryoda büyüyor. Nokta tahminleri metrics.json'dan. Preds tam-veri ΔK = **−0.322**, metrics −0.321, ΔD −0.552 / −0.535 → **etkisiz** |
| Tavan (a)–(e) | (a) temiz maks 39.34 < 43.7 · (b) Kol D karartma ort. tutma maks 0.837 < 0.92, tek tutma maks 0.890 < 1 · (c) paket tutma maks 0.752 < 0.95 · (d) RGB kar. maks 29.05 < 33.83, IR kar. 31.92 < tanı 35.33 + 2 · (e) c ∈ [0.55, 0.93], \|ΔK\| 0.32 < 1 → **0 bayrak** |

## 2. Ölçüm okuması (metrics.json, val 420, n = 3)

**Baskınlık tablosu** (ort; tutma = karartma / temiz; D, c, K kart tanımı; CFT satırı başka mimari, betimleyici):

| hücre | temiz | RGB kar. (IR kalır) | IR kar. (RGB kalır) | tutma RGBk / IRk | D | c_RGBk / c_IRk | K | c_tavan RGBk / IRk |
|---|---|---|---|---|---|---|---|---|
| taban (sıfırdan, dropout'suz) | 32.67 | 19.53 | 9.11 | 0.599 / 0.279 | **+0.319** | — | — | — |
| H01 (sıfırdan + dropout) | 35.03 | 31.06 | 22.38 | 0.888 / 0.639 | +0.248 | 0.881 / 0.563 | **+0.317** | 0.936 / 0.796 |
| Kol N (RGB-COCO, dropout'suz) | 38.22 | 12.89 | 21.00 | 0.335 / 0.550 | **−0.215** | — | — | — |
| Kol D (RGB-COCO + dropout) | 38.20 | 28.95 | 31.92 | 0.759 / 0.837 | −0.079 | 0.626 / 0.630 | **−0.003** | 0.846 / 0.757 |
| CFT Kol B → Kol A (ref.) | 39.34 → 40.45 | 9.97 → 25.71 | 29.63 → 36.03 | 0.253 / 0.752 | −0.499 | 0.536 / 0.645 | −0.109 | — |

Üç nokta, D sırasıyla: **D +0.32 / −0.22 / −0.50 → K +0.32 / 0.00 / −0.11** (tek sıra. CFT başka mimari, nedensel nokta yalnız ilk ikisi).

**Kart ölçüleri (Welch, n = 3 + 3; blok-bootstrap preds düzeyi):**

| ölçü | sıfırdan (s0/s1/s2) | RGB-COCO (s0/s1/s2) | Δ (COCO − sıfırdan) | Welch p | GA %95 | kart beklentisi |
|---|---|---|---|---|---|---|
| **D** (manipülasyon) | 0.285 / 0.346 / 0.327 | −0.154 / −0.369 / −0.123 | **−0.535** | 0.016 | [−0.733, −0.414] | −0.10…−0.80 ✓ |
| **K** (birincil) | 0.272 / 0.332 / 0.348 | −0.074 / +0.184 / −0.120 | **−0.321** | 0.070 | [−0.952, −0.026] | H_B −0.09…−0.35 ✓ (üst uç) |
| ↳ c_RGBkar (IR ayakta) | 0.833 / 0.884 / 0.925 | 0.579 / 0.738 / 0.562 | −0.254 | 0.029 | — | — |
| ↳ c_IRkar (RGB ayakta) | 0.561 / 0.552 / 0.577 | 0.652 / 0.554 / 0.682 | +0.066 | 0.22 | — | — |
| A (betimleyici) | 1.22 / 2.26 / 1.75 | −2.12 / −12.74 / −0.53 | −6.87 | 0.21 | [−16.32, −1.37] | −2…−12 ✓ |
| K_tavan (ikincil) | 0.081 / 0.118 / 0.221 | 0.050 / 0.219 / −0.002 | −0.051 | 0.56 | — | (ayrım ölçüsü) |
| D(dropout'lu kol) | 0.234 / 0.247 / 0.263 | −0.106 / −0.019 / −0.111 | −0.327 | 0.005 | — | — |

ΔK'nin kaynağı **c_RGBkar düşüşü**. IR ayakta kalınca dropout artık açığın %88'ini değil %63'ünü kapatıyor. RGB ayaktayken kapanma hafifçe arttı (+0.07, anlamsız). Dropout iki hücrede de \|D\|'yi küçültüyor (0.32 → 0.25; −0.22 → −0.08).

**Seed-eşli Δ'lar (metrics.json, eşli t, df = 2):**

| çift | temiz | RGB kar. | IR kar. | p30 | p50 | DDIL | mPC |
|---|---|---|---|---|---|---|---|
| Kol N − taban | **+5.56** (p .019) | −6.64 (.16; 3/3 < 0) | **+11.89** (.0001) | +2.99 | +4.33 | +3.14 (.11) | +3.77 (.059) |
| Kol D − H01 | +3.16 (.095) | **−2.11** (.003) | **+9.55** (.009) | +5.25 (.027) | +4.56 (.021) | **+4.31** (.001) | +3.21 (.007) |
| Kol D − Kol N (dropout, COCO hücresi) | −0.03 (.99) | +16.05 (.025) | +10.92 (.013) | +6.38 | +7.38 | **+10.19** (.007) | +5.28 (.008) |
| H01 − taban (dropout, sıfırdan) | +2.37 (.094) | +11.52 | +13.27 | +4.12 | +7.15 | **+9.02** (.003) | +5.84 |
| tanı − `yolov8_rgb` | **+9.45** (.011) | — | (= temiz) | +9.22 | +6.71 | +6.35 | +5.84 |

Kart beklentileri: Kol N − taban temiz +0.5…+6 ✓ (üst uç). Kol D − H01 temiz ✓, DDIL −2…+4 → **+4.31, üst sınırın 0.31 üstünde** (tavan değil, not). Tanı +2…+10 ✓ (üst uç).
Dropout'un temiz kazancı (sıfırdan +2.37) COCO hücresinde **kayboldu** (−0.03). DDIL kazancı ise büyüdü (+9.02 → +10.19).

**Paket kırılımı, düşen modaliteye göre** (preds, `bozulma.py` RNG'si; p50: RGB düştü 221 kare / IR düştü 199):

| hücre | p30 RGB↓ / IR↓ | p50 RGB↓ / IR↓ |
|---|---|---|
| taban | 21.50 / 15.53 | 13.45 / 13.91 |
| H01 | 25.45 / 20.04 | 20.38 / 20.98 |
| Kol N | 17.83 / 24.85 | **9.63 / 27.31** |
| Kol D | 26.93 / 28.49 | 20.52 / 30.57 |

Kol N'de paket kaybı da karartmayla aynı yönde: RGB dilimleri düşünce çöküyor (RGB-baskın). Sıfırdan dual p50'de iki yönde ≈ 14'te simetrikti. COCO hücresinde dropout'un p50 kazancı baskın kayıpta toplanıyor (RGB↓ +10.9, IR↓ +3.3). Sıfırdan hücrede simetrik (+6.9 / +7.1).

**Öğrenme hızı (betimleyici, `results.csv` iç doğrulama mAP50):** ep5 taban 15.3 → Kol N 19.6, ep20 27.4 → 32.1 (3/3 seed önde). "Önde başlama" mekanizmasıyla tutarlı. En iyi epoch farkı (metrics) −14, p 0.26 (ayrışmıyor).
**Modalite rekabeti izi:** Kol N'de IR-tek yol zayıfladı (RGB kar. 3/3 seed taban altında, −6.6). Dropout'la bile Kol D'de H01'in 2.1 puan altında (p 0.003). RGB ön-eğitimi IR dalının öğrenilmesini bastırıyor. Bu, Huang vd. 2022'nin modalite rekabeti öngörüsüyle aynı yönde (arXiv 2203.12221; kartın mekanizma satırı).

## 3. Kırmızı bayrak taraması

| # | bayrak | ölçüm | etkisi |
|---|---|---|---|
| — | Görülmemiş kadar iyi (tavan a–e) | 0 | — |
| — | Plasebo / bit-bit aynı | yok, maske özdeşliği ✓ | — |
| — | n < 3 | n = 3 her hücrede | — |
| 1 | **p yolu tutmadı, etiket sıralama koşulundan** | Welch p 0.070. Etiket "max K_coco < min K_sıfırdan" (ön-kayıtlı VEYA kolu) ve GA üst −0.026 ile geldi. GA sıfıra çok yakın | Etiket geçerli. Holm'dan geçmez (§4). "Keşifsel" |
| 2 | **c_tavan'da kayma yok** | ΔK_tavan −0.051, p 0.56 | Mekanizma cümlesi daraltılmalı: baskınlık ile ayakta kalan dalın ulaşılabilir düzeyi ayrışmadı (kartın kapsam sınırı satırı bunu öngörmüştü) |
| 3 | **Tam dönmenin ek öngörüsü tutmadı** | K̄_coco −0.003, GA [−0.29, +0.22] | "K tersine döndü" yazılmaz. "K sıfırlandı, iki kayıpta kapanma eşitlendi" yazılır |
| 4 | **Kol N s1 aykırı, varyans 4×** | s1 RGB kar. 7.92 (s0/s2 14.6/16.1), K_s1 +0.184, A_s1 −12.7. σ_K 0.164 vs 0.040 | Welch p'yi büyüten bu. 5 seed önerisi (§5) |
| 5 | **ΔK blok tutarlılığı zayıf** | Tek-blok K oranı kararsız: B06 3 kare, B07 12 kare, B01 gece bloğu (RGB kar. = temiz, payda 0 → tanımsız). ΔK 4/9 blokta negatif. ΔD 9/9 negatif | Ön-kayıtlı ölçü blok-bootstrap (GA 0'ı dışlıyor). Blok sayımı ΔK için bilgi vermiyor |
| 6 | **Ödünleşim: IR-tek yol bedeli** | Kol D − H01 RGB kar. −2.11 (p 0.003). Kol N − taban −6.64 | Makalede gizlenmez (M7). Ön-eğitimli hücreler ana tabloya zaten girmiyor |
| not | Kol D − H01 DDIL +4.31 > kart üst sınırı +4 | 0.31 aşım. Tavan değil, CFT Kol A DDIL'iyle (28.57) eşit düzey (28.48) | Bilgi |
| not | preds ↔ metrics farkı karartmada ≤ 2.23 | Bilinen kesim etkisi. ΔK/ΔD iki kaynakta aynı | Etkisiz |

Toplam: **0 engelleyici**, 6 yorum/kapsam bayrağı, 2 not. Beklentinin tersi yok (ΔD, ΔK, ΔA ön-kayıtlı yönde ve aralıkta). İNCELE gerekmiyor.

## 4. Karar ve Holm

**Etiket: DESTEKLENDİ (H_B) — tam tersine dönme** (D̄(Kol N) < 0, 3/3 seed < 0). Betik çıktısı: `anlamli_negatif = True` (ΔK −0.321 ≤ −0.10; p 0.070 ✗ ama max 0.184 < min 0.272 ✓; GA üst −0.026 < 0 ✓).
Kart: "Tam tersine dönmede H_B ayrıca sign(K̄(RGB-COCO)) < 0 öngörür, bu da raporlanır" → **raporlanıyor: tutmadı** (K̄ ≈ 0).
H_M (|ΔK| < 0.10) dışlandı: GA [−0.95, −0.03] −0.10'u içeriyor ama nokta −0.32 ve sıralama koşulu H_M ile uyuşmuyor. H_T (K ≈ 0 iki hücrede) sıfırdan hücrede +0.32 ile zaten zayıftı ve öyle kaldı. Ama COCO hücresinde K ≈ 0 çıktı, yani tavan payı açıklaması bu hücrede tutarlı.

**Holm (ONCELIK K.1 + EK H13/H14: aile {H05 paket, H07 ΔK, H14}, m = 3, H07 sonucu görülmeden sabitlendi):**

| üye | durum | p |
|---|---|---|
| H05 paket | ÖLDÜR (vi), n = 1, "ret yok" (tahlil-H11-d1). H05b s1/s2 L4'te bekliyor | — (ret yok) |
| H07 ΔK | DESTEKLENDİ | ham **0.0696** |
| H14 | AÇILMADI (aşama 0 kapısı, 09:35). Test yapılmadı | — (ret yok) |

Holm eşiği en küçük p için α/m: m = 3 → 0.0167 (düzeltilmiş p 0.209). m = 2 (H14 hiç koşulmadığı için aileden düşülürse; **sonradan karar, önermiyorum**) → 0.025 (0.139). H07'nin ham p'si 0.05'in üstünde, yani **ailenin bileşimi ve H05b'nin sonucu ne olursa olsun H07 Özet eşiğini geçemez.** ONCELIK: "Tutmayan sonuç kart etiketini kaybetmez. Gövdeye 'keşifsel' diye girer."
Şefe not: ΔD (manipülasyon kontrolü, p 0.016) aile üyesi değil. "RGB ön-eğitimi baskınlığı çevirdi" cümlesini Özet'e "bulduk" diye taşımak kural dışı olur (m = 3 Holm'la 0.049, sınırda). Özet'te en fazla betimleyici "3/3 tohumda" ifadesi.

**Kartın "Sonuç" bölümü için öneri** (kart üstü değiştirilmez, şef doldurur):
- Koşumlar: yukarıdaki 9 koşum (yetim `20261209-024238` hariç).
- Ölçülen: ΔD −0.535 (Welch p 0.016, GA [−0.73, −0.41]); ΔK −0.321 (Kol N/Kol D K −0.003 ± 0.164, sıfırdan +0.317 ± 0.040; Welch p 0.070; GA [−0.95, −0.03]); ΔA −6.87 (p 0.21, GA [−16.3, −1.4]); ΔK_tavan −0.05 (p 0.56).
- Karar: **DESTEKLENDİ, tam tersine dönme.** Baskınlık 3/3 seed'de RGB'ye döndü. Kapanma asimetrisi ön-kayıtlı eğimle (β ≈ 0.60) kaydı ama ters dönmedi, sıfırlandı. Holm'dan geçmez → keşifsel.
- Öğrenilen: "Dropout'un hangi kayıpta ne kadar onardığı sensörün türüyle değil, modelin hangi dala yaslandığıyla birlikte değişiyor. Ancak RGB ön-eğitimi aynı anda RGB dalının tek başına ulaşabileceği düzeyi de yükseltiyor; açığı tek-modalite tavanına oranlayınca kayma kayboluyor. Bu müdahale baskınlığı dal kalitesinden ayıramıyor."

## 5. Sonraki adım önerisi

1. **K5 (kartın ablasyon (3), önceden yazılı dal):** DESTEKLENDİ → dört hücre (taban, H01, Kol N, Kol D) test kümesinde bir kez değerlendirilir. ΔK'nin Welch p'si s1 aykırısıyla 0.07'de kaldı. Kartın önerdiği s3, s4 (4 hücre × 2 × 0.95 ≈ **7.6 L4-sa**) ΔK'yi n = 5'te kesinleştirir. Bu ek koşum Holm ailesinin p'sini val'de değiştirir. Bu yüzden şef "ek seed sonrası p" ile "ön-kayıtlı n = 3 p"yi ayrı raporlamalı (seçim yanlılığı yok, kart önceden yazmış).
2. **H07c (kartın ablasyon (1); açılma koşulu "DESTEKLENDİ ya da BELİRSİZ" sağlandı, otomatik değil, yeni kart):** IR dalı COCO başlatmalı (ilk konv kanal-toplama). Üçüncü D düzeyi ve doz–yanıt eğimi. **Uyarı:** bayrak 2 yüzünden H07c de baskınlığı dal kalitesinden ayıramaz. İki açıklamayı ayırmak için tek-modalite tavanını değiştirmeden baskınlığı kaydıran bir müdahale gerekir. Örnek: dalların öğrenme hızını gradyan modülasyonuyla dengelemek (OGM-GE, Peng vd. 2022, arXiv 2203.15332, kartın kaynak listesinde). Bu kart değil, hipotez-tasarımcısına girdi.
3. **Ön-eğitim asimetrisi itirazı (dış eleştiri):** §6.

## 6. Ön-eğitim asimetrisi itirazı: iki dal COCO kontrol kolu gerekir mi?

**Bedava kısmi cevap (bu tahlilde yapıldı, 0 L4, karar dışı):** GF'nin RGB dedektörünü de COCO'dan başlatılmış tanı koluyla değiştirdim: GF_coco = `yolov8_rgb_coco`_s ∪ `yolov8_ir`_s (∪+NMS 0.7, `gec_fuzyon.gf_nms`, preds düzeyi). Ön-eğitim iki tarafta eşleşiyor (RGB COCO, IR sıfırdan).

| karşılaştırma (DDIL, preds) | seed Δ | Δ̄ | eşli p | blok + | GA %95 |
|---|---|---|---|---|---|
| H01 − GF_sıfır (taslaktaki "3.5 puan altında") | −0.88 / −5.54 / −3.98 | −3.46 | 0.13 | 2/10 | [−9.17, −0.61] |
| **Kol D − GF_coco** (ön-eğitim eşli) | −4.05 / −4.89 / −4.88 | **−4.61** | **0.004** | **0/10** | **[−9.18, −2.16]** |
| GF_coco − GF_sıfır | +7.49 / +3.90 / +4.72 | +5.37 | 0.039 | 9/10 | [+3.46, +10.51] |
| Kol D − H01 | +4.32 / +4.55 / +3.82 | +4.23 | 0.003 | 7/10 | [+1.54, +9.31] |

Okuma: RGB ön-eğitimi geç füzyona **+5.4**, ortak eğitilen dropout'lu duala **+4.2** DDIL kazandırıyor. Açık **kapanmadı, 1.2 puan büyüdü** ve 3/3 seed ile 10/10 blokta tutarlı hale geldi. "Küçük ağ sıfırdan eğitildiği için geç füzyona yenildi" itirazı, ön-eğitimin bir dalda eşlendiği durumda **desteklenmiyor**. Olası neden §2'deki rekabet izi: ön-eğitimli RGB dalı ortak eğitimde IR dalını bastırıyor. Geç füzyonda iki dedektör bağımsız eğitildiği için bu bastırma yok.

**Öneri:**
- **Makale için yeterli olan:** bu RGB-eşli kontrol, GF paragrafına ve Sınırlılıklar'a bir cümle olarak girer. Kapsam: "IR dalı iki tarafta da sıfırdan". Kart dışı, karar dışı bir analiz olduğu açıkça yazılır.
- **İki dal COCO kolu gerekli değil ama hakem itirazını tamamen kapatmak için önerilir.** Artık açık kalan tek itiraz "IR dalı da ön-eğitimli olsa?". Bunu koşmak "iyileştirme" değil kontrol amaçlı olur. En ucuz biçim yeni bir ön-kayıtlı kart (H07c ile birleştirilebilir): (i) dual, iki dal COCO + dropout p_d 0.30, 3 seed (≈ 2.9 L4-sa), (ii) IR-only YOLOv8n COCO başlatmalı, 3 seed (≈ 1.9) → GF_ikiCOCO. Toplam **≈ 4.8 L4-sa** (+0.3 kurulum). Dropout'suz iki-dal kolu da eklenirse (+2.9) aynı kart H07c'nin doz–yanıt sorusuna dördüncü D düzeyini verir (≈ 7.7 L4-sa).
- **Önceden yazılabilecek tahmin** (bu tablodan): GF açığı kapanmaz (Kol D − GF_ikiCOCO ≤ −2). Kapanırsa (≥ 0) taslaktaki "küçük ağ GF'yi geçemiyor" cümlesi "sıfırdan eğitim koşuluyla sınırlı" diye daraltılır.
- **Karar kullanıcının:** dış ağırlık (AGPL-3.0, H07 onayıyla aynı lisans), ana tabloların "YOLOv8n ön-eğitimsiz" kararına dokunmuyor (ayrı tablo). Bütçe sınırı yok. Sıra önerisi: H05b → (karar olursa) iki dal COCO / H07c → K5.

## 7. Bütçe görüşü

H07 ≈ **7.95 L4-sa**: Kol N 2.76, tanı 1.97, Kol D 2.88, duman 0.07, yetim s1 ≈ 0.26. Plan 7.9, tavan 8.5 ✓. Durma sayacına girmez (keşif kartı). L4 sırası (orkestrasyon 09:35): H05b → K5. Kalan bütçenin en değerli kullanımı: K5'in kendisi. Sonra, kullanıcı isterse §6 iki-dal kolu (4.8) ya da 5 seed (7.6). İkisinden biri seçilecekse, makaleye etkisi daha büyük olan **iki-dal COCO GF kontrolü**. Gerekçe: dış eleştirinin açık itirazını kapatıyor. ΔK'nin 5 seed'i ise Holm sonucunu yine değiştirmeyebilir. n = 5'te Welch p'nin < 0.0167'ye inmesi için s1 tipi aykırının tekrarlanmaması gerekir.

---

## Ek — Taslak için önerilen paragraf (`taslak/ham-taslak.md` §6.2 "**Sonuç:** [BEKLİYOR: H07]" yerine; taslak düzenlenmedi)

**Sonuç.** Müdahale baskınlığı çevirdi. Yalnız RGB dalı COCO ağırlıklarıyla başlatılan modelde baskınlık endeksi üç tohumun üçünde de negatife döndü (D: +0.32 → −0.22; fark −0.53, %95 blok-bootstrap aralığı [−0.73, −0.41]). Model artık RGB'ye yaslanıyor. Yalnız RGB kalınca temiz doğruluğun %55'ini, yalnız IR kalınca %34'ünü koruyor; sıfırdan modelde oranlar tersti (%28 ve %60). Dropout'un kapanma asimetrisi de aynı yönde kaydı (K: +0.32 → 0.00; fark −0.32). Eğim (≈ 0.60), önceden yazılan baskınlık hipotezinin öngörüsüne (≈ 0.50) yakın. Yeni hücrenin üç tohumunun hiçbiri sıfırdan hücrenin aralığına girmiyor ve blok-bootstrap aralığı sıfırı dışlıyor ([−0.95, −0.03]). Ön-kayıtlı etiket bu yüzden DESTEKLENDİ. Üç kayıt düşüyoruz. (i) İki örneklem testi p = 0.07 veriyor ve portföy düzeyindeki Holm düzeltmesinden geçmiyor, bulgu keşifseldir. (ii) Asimetri tersine dönmedi, sıfırlandı: baskınlık RGB'ye geçince dropout iki modalitenin kaybında açığın aynı payını (≈ %63) kapatıyor. (iii) Ön-eğitim baskınlıkla birlikte RGB dalının tek başına ulaşabileceği düzeyi de yükseltti (RGB-only dedektörde +9.5 mAP50). Açığı ayakta kalan modalitenin kendi tek-modalite dedektörüne oranlayınca asimetrideki kayma kayboluyor (fark −0.05, p = 0.56). Dolayısıyla verimiz "dropout'un neyi ne kadar onardığını sensörün türü değil, modelin hangi dala dayandığı ve o dalın ne kadar iyi öğrenildiği belirliyor" cümlesini destekliyor. Bu iki etkeni birbirinden ayıramıyor. CFT gözlemiyle birlikte üç nokta tek sıraya diziliyor (D +0.32 / −0.22 / −0.50 için K +0.32 / 0.00 / −0.11), ama CFT başka bir mimari. Müdahalenin bir yan etkisi de gizlenmemeli. Ön-eğitimli RGB dalı, ortak eğitimde IR dalının öğrenilmesini bastırdı. RGB kaybolup yalnız IR kaldığında dropout'suz model 6.6 puan, dropout'lu model 2.1 puan sıfırdan karşılığının altında kaldı. Bu, modalite rekabeti öngörüsüyle aynı yönde [huang_2022_competition].

*(Tablo 10'a önerilen üçüncü sütun: "YOLOv8n (yalnız RGB dalı COCO)": baskın modalite RGB (0.34 / 0.55) · D −0.215 · K −0.003 · c 0.63 / 0.63.)*
*(§5 GF paragrafına önerilen cümle: "Ön-eğitim bir dalda eşlendiğinde de (RGB dedektörü ve RGB dalı COCO'dan, IR iki tarafta sıfırdan) dropout'lu dual geç füzyonun 4.6 puan altında kaldı (DDIL; 3/3 tohum, 10/10 blok). Ön-eğitimin kazancı geç füzyona daha çok taşınıyor (+5.4'e karşı +4.2).")*
*(Giriş satır 47 ve Sonuç satır 407'deki [BEKLİYOR: H07] için: "baskınlığı tek değişkenle çevirmek dropout'un kapanma asimetrisini de kaydırdı, ama bu kayma dalın öğrenilmiş kalitesinden ayrılamadı (keşifsel)".)*
