# Tahlil — H15 (gerçek H.264 kodek: dilim kaybı + FFmpeg hata gizlemesi; kuyruk k4-h15-v2, 33/33)

*deney-tahlilci · 2026-12-09 14:0x · Mod 2 (tur tahlili, analiz/protokol-geçerlilik kartı; durma sayacına ve Holm ailesine girmez) · yalnız CPU (GPU k4-h11-h05t'de)*

**Girdiler:** `hipotezler/H15.md` (ön-kayıt + Sonuç altındaki sapma notu), `kuyruk/k4-h15-v2.beklenti.json` (v2; `_degisiklik_gunlugu` 09:51), `sonuclar/beklenti-k4-h15-v2-asama{1,2}.md`
(ikisi de GEÇTİ), `orkestrasyon_durumu.md` ((c)/(e) İNCELE şef kapanışı, model görülmeden), `varyantlar/h15_kodek/README.md`, `env/ffmpeg.md`,
`sonuclar/analiz/h15_goruntu_{yolo,cft}.json`, `sonuclar/tahlil-H11-d2.md`, `tahlil-H11-d4.md`, `tahlil-H13.md`, `tahlil-H14-a0.md` (§5 okuma kuralı).
**Bu tahlilde üretilen (CPU):** `sonuclar/analiz/h15_kodek.json` (`h15_kodek.py ozet --bootstrap 2000 --rng 0`, 13:5x, `CUDA_VISIBLE_DEVICES=""`), `sonuclar/analiz/h15_merdiven.csv`
(merdiven figürü verisi). Karar dışı ek hesaplar: aşama-3 kurallarının 33 koşumda bağımsız taraması, H01 − GF homojen (preds) hattı, seed-t GA'ları (betik scratchpad'de, sayılar aşağıda).

**Araç:** FFmpeg 9.1 (gyan.dev essentials, ffmpeg.exe sha256 `ed8f66cb…`), libx264 core 165 r3223, `-ec guess_mvs+deblock`, `-threads 1`. Lisans GPL-3.0+ (yerel araç, dağıtım yok).
**Koşumlar (yerel GTX 1650, val 420, `bozulma_seed` 0, 33/33 `.done`, rc 0):** kapı `20261209-095418_h15_dogrula_yolo`, `-095418_h15_hazirla_cft`, `-095824_h15_oztest_cft` ·
H01 `-100109 / -102912 / -104656` · dual `-100910 / -103914 / -105459` · sıfır-ref `-101821 (h01)`, `-101859 (dual)` · RGB `-110234 / -110827 / -111426` · IR `-112024 / -112557 / -113149` ·
kâhin K0 `-101935 / -113804 / -114458`, Kp `-115148 / -115816 / -120444` · Kol A `-121105 / -122056 / -123051` · Kol B `-124041 / -125026 / -130014` · H05 s0 `-130955` · CFT taban `-131541 / -132611 / -133658`.
**Ön-kayıt zaman denetimi:** H15.md mtime 08:57:04 < v2 beklentisi 09:51 < ilk model değerlendirmesi (`h15_h01_s0`, 10:01) ✓. (c)/(e) v2 değişikliği model sonucu yokken yapıldı (runs/ altında h15 model koşumu yoktu) ✓.

---

## 1. Bağımsız doğrulama

- **Aşama 3 kapı raporu yazılmamış** (`sonuclar/beklenti-k4-h15-v2-asama3.md` yok; aşama 1/2 raporları var). Aşama-3 kurallarını (`h15_esleme_ihlal`, `h15_tp_tutarsiz`, `h13_f_ihlal`,
  `h13_maske_hash_esit`, `h13_esleme_ihlal`, `h15_C` ∈ [−3, +1], `h15_f_tutma_maks` ≤ 0.95, `h15_f_temiz_fark_maks` ≤ −1, `h15_f_p50_maks` ≤ 31) 33 koşumun `metrics.json`'ında
  kendim taradım: **0 ihlal**, 33/33 `.done`. Kâhin koşumlarının 6/6'sında `h13_maske_hash_esit` = 1. Log'larda yalnız timm FutureWarning var. Şef kuyruk.py'nin son aşama raporunu neden yazmadığına bakmalı (süreç notu, sonucu etkilemez).
- **Özet betiği:** `eksik` = [], `kirmizi_bayrak` = [], tavan (a)–(g) boş. Kart-AYNEN (c) ± 4 (YOLO 2.736 / CFT 2.616 kare-senaryo) ve (e) 0.30 (U p30 0.312, Z 0.389/0.363) yalnız `bilgi_kart_aynen` alanında. Bunlar şef kararıyla v2'ye geçti (deblok kaskadı, düz bölge).
- **Çapraz tutarlılık:** H01 temiz (3 seed) 35.03 = H13. H01 sıfır paket 21.63 = H13 noop. dual sıfır 15.99 = H14-a0 tablosu (15.98). Δ̄_0(H01|dual) +5.645 = H11 d2. Δ̄_0(KolA|KolB) +4.728 = H11 d4.
  Δ̄_K0(0) 5.613 = H13. H11 referans koşumları özetin seçtiği en son yerel ref'ler (dual s0 `20261208-231211`, beklenti çıpasıyla aynı).
- **Tavan (a):** sıfır p50 yeniden değerlendirmesi H01 21.321 / dual 13.167, H11 ref'inden fark **0.0** (bit-eşit).
- **Bootstrap nokta ↔ COCO:** Δ_U 2.31 / 2.43, R_U 0.421 / 0.431. Fark preds hattının güven kesiminden geliyor (H11'deki < 0.01 farktan büyük ama yön ve sınıf aynı).

## 2. Ölçüm okuması — model düzeyi (paket = ort(p30, p50) mAP50, n = 3 seed ortalaması)

D_f = paket_f − paket_0 (sıfır). C = temiz_kT − temiz. Bantlar kartın "Beklenen etki" satırından (kural değil).

| model | C | D_G | D_S | **D_U** | D_Udb0 | D_Z | D_kS | D_U bandı | seed D_U |
|---|---|---|---|---|---|---|---|---|---|
| dual (taban) | +0.03 | +4.36 | +8.46 | **+10.82** | +10.40 | +12.66 | +0.05 | +2…+9 → **üstünde** | 10.28 / 10.53 / 11.65 |
| H01 (dropout) | −0.25 | +2.15 | +5.76 | **+7.61** | +7.44 | +9.05 | −0.15 | +0.5…+6 → **üstünde** | 7.19 / 8.85 / 6.78 |
| RGB-only | −0.30 | +2.87 | +3.91 | **+5.41** | — | +7.83 | −0.09 | +1…+5 → üstünde | 6.20 / 4.05 / 5.97 |
| IR-only | −0.66 | +0.94 | +3.08 | **+5.08** | — | +7.29 | −0.32 | −0.5…+4 → üstünde | 4.48 / 5.27 / 5.49 |
| Kol A (CFT + dropout) | −0.24 | +1.97 | +3.79 | **+6.10** | — | +7.97 | −0.19 | 0…+4.5 → üstünde | 6.54 / 6.37 / 5.39 |
| Kol B (CFT ft) | −0.74 | +4.21 | +6.25 | **+8.91** | — | +10.80 | −0.34 | +1.5…+7.5 → üstünde | 11.00 / 9.02 / 6.70 |
| CFT taban (isteğe bağlı) | −0.81 | +4.68 | +6.73 | **+8.68** | — | +10.88 | −0.10 | (bant yok) | 9.21 / 9.66 / 7.16 |
| H05 s0 (n = 1) | +0.13 | −7.15 | −3.74 | **−2.40** | — | −0.71 | −0.32 | — | — |

- **Sıkıştırma:** C bütün modellerde bant içinde (−2.0…+0.3). Seed en kötüsü CFT s2 −1.44. Tavan (d) ±3/+1 uzak. Kodek-içi sıfır (kS) sıfır dolguyla aynı (|D_kS| ≤ 0.34): sıkıştırma pratikte etkisiz, kodek senaryolarındaki fark **gizlemeden** geliyor.
- **Sıra her modelde aynı: 0 < G < S < U < Z** (H05 hariç). Kodek uzamsal gizlemesi önceki-satır dolgusundan bile yumuşak. Kartın mekanizma satırı "gri ile satır arasında, satıra yakın" diyordu, tutmadı (§9, I-1).
- **Tavan (g)** (D̄_U > D̄_S + 3.0, dolgu görmemiş): dual +2.36 (pay 0.64), Kol B +2.66 (**pay 0.34**), CFT +1.95, IR +2.00, RGB +1.50 → tetiklenmedi. Seed düzeyinde Kol B s0 +3.16 eşiği geçiyor. Kural seed ortalamasıyla yazılı, bayrak değil, yalnız not. Eşik ne gevşetilir ne sıkılaştırılır.
- **SIFIR EN SERT GENELLEŞTİ (alt not): tetiklendi.** 18 zorunlu model-seed'in **18/18**'inde D_U > 0 (CFT taban ile 21/21). Tek istisna sıfırla eğitilmiş H05 (D_U −2.40).

## 3. Etiketler (kart "Karar kuralı", eşikler AYNEN; betik çıktısı, elle doğrulandı)

### 3a. H01 | dual, Kol U (birincil): **ARA** · yakınlık **GERÇEKÇİ-BENZERİ**

| seed | Δ_0 | Δ_G | Δ_S | **Δ_U** | Δ_Udb0 | Δ_Z | Δ_kS | R_U (seed) |
|---|---|---|---|---|---|---|---|---|
| s0 | +5.61 | +4.04 | +2.22 | **+2.52** | +2.85 | +2.23 | +5.45 | 0.449 |
| s1 | +4.57 | +3.20 | +3.96 | **+2.89** | +3.26 | +2.33 | +4.54 | 0.632 |
| s2 | +6.76 | +3.06 | +2.66 | **+1.88** | +1.94 | +1.54 | +6.36 | 0.278 |
| **ort.** | **+5.645** | +3.432 | +2.945 | **+2.432** | +2.683 | +2.033 | +5.450 | — |
| R = Δ̄_f / Δ̄_0 | 1 | 0.608 | 0.522 | **0.431** | 0.475 | 0.360 | 0.965 | — |

- **Etiket:** BAĞIMSIZ değil (R_U 0.431 < 0.6; Δ̄_U 2.43 ≥ 2.15 ve 3/3 > 0 sağlanıyor). ÇEVİRİR değil. ÇÖKTÜ değil (0.431 ≥ 0.3) → **ARA**.
- **Yakınlık:** R_GS = ort(0.608, 0.522) = 0.565 → eşikler 0.282 / 0.782 → R_U 0.431 → **GERÇEKÇİ-BENZERİ**. Hiçbir oran eşiğe < 0.05 yakın değil.
- **Alt notlar:** SIKIŞTIRMA KARIŞIKLIĞI **yok** (|Δ̄_kS − Δ̄_0| = 0.195 ≤ 1.0, R_iç = 0.446 aynı sınıfta). ZAMANSAL FARKLI **yok** (Z de GERÇEKÇİ-BENZERİ).
- **Blok-bootstrap (karar dışı, 10 sahne bloğu, 2.000, rng 0):** Δ_U GA95 **[+1.29, +4.93]**, R_U **[0.260, 0.680]**, P(GERÇEKÇİ-BENZERİ) **0.945**, P(SIFIR-BENZERİ) 0.012, P(GERÇEKÇİDEN-SERT) 0.044. P(R_U ≥ 0.6) 0.058.
  Δ_kS [4.25, 7.98], R_kS [0.915, 1.002].
- **Seed-t (karar dışı):** Δ̄_U %95 GA [1.16, 3.70] (p 0.014). Δ̄_0 − Δ̄_U = +3.22, 3/3 pozitif, GA [−0.77, 7.20], p 0.074.
- **Özet şartı (kart satır 37):**
  - "Dropout'un paket kazancı gerçek kodekte de pozitif": 3/3 + bootstrap GA 0'ı dışlıyor → **Özet'e girebilir.**
  - "Sıfır dolgu kazancı abartıyor" (R_U < SIFIR-BENZERİ eşiği 0.782): 3/3 seed R_U < 0.782 + GA üst 0.680 < 0.782 → **Özet'e girebilir.**
  - "Kodek ≈ sentetik gerçekçi dolgular" (GERÇEKÇİ-BENZERİ sınıfı): GA alt ucu 0.260 alt eşiğin (0.282) **altında**. s2 tek başına 0.278 (GERÇEKÇİDEN-SERT tarafı) → **keşifsel, gövdede.**
  - Δ̄_U ≥ MDE 2.15: nokta tahmin geçiyor, iki GA da 2.15'i içeriyor → "MDE'nin üstünde" denmez.

### 3b. Kol A | Kol B (ikincil, CFT): **ARA** · **GERÇEKÇİ-BENZERİ**
Δ̄_0 +4.73 → Δ̄_G +2.49, Δ̄_S +2.26, **Δ̄_U +1.92** (seed 0.73 / 2.46 / 2.58, 3/3 > 0), Δ̄_Z +1.90, Δ̄_kS +4.88. R_U **0.407** (eşikler 0.251 / 0.751), R_Z 0.401, R_iç 0.394. Alt not yok.
Δ̄_U MDE'nin altında (1.92 < 2.15) ve s0 küçük (+0.73). İki mimaride aynı desen: R_U 0.43 / 0.41. Bu çift için bootstrap yok (kart yalnız birincil).

### 3c. Kol Z (ikincil, Z-a = FFmpeg varsayılanı, zamansal pay 0.573): **ARA · GERÇEKÇİ-BENZERİ** (iki çift)
H01|dual Δ̄_Z +2.03 (3/3 > 0; 2.23 / 2.33 / 1.54), R_Z 0.360, GA [0.137, 0.576], P(GERÇEKÇİ-BENZERİ) 0.77 / P(GERÇEKÇİDEN-SERT) 0.23. Kart gereği Özet'e girmez.

## 4. Kâhin (H13 kancası, kodek çıktısında): K0 ve Kp **DOLGUYA BAĞLI** (U ve Z)

| kol | Δ̄(0) | Δ̄(G) | Δ̄(S) | **Δ̄(U)** | Δ̄(Z) | Δ̄(kS) | R^U | R^Z | etiket | yakınlık |
|---|---|---|---|---|---|---|---|---|---|---|
| K0 | +5.61 | +3.82 | +2.19 | **+0.42** (0.97 / 0.46 / −0.19) | **−0.65** (0.23 / −0.74 / −1.45) | +5.64 | **0.074** | −0.117 | DOLGUYA BAĞLI | GERÇEKÇİDEN-SERT |
| Kp | +4.01 | +3.03 | +1.51 | +0.57 (0.87 / 0.54 / 0.30) | +0.36 | +3.91 | 0.142 | 0.089 | DOLGUYA BAĞLI | GERÇEKÇİDEN-SERT |

- **Alıcı-türetimli maske ↔ H13 hash eşitliği:** 6/6 kâhin koşumunda `h13_maske_hash_esit` = 1. Aşama 1'de alınan bit akışından türetilen kayıp haritası (gelen dilimlerin
  `first_mb_in_slice` tümleyeni) = düşürülen liste (tavan (b) 0, YOLO + CFT). Yani H13'ün maskesi alıcıda bit akışından **birebir** üretilebiliyor; meşruiyet ayağı teknik olarak gösterildi.
  Ama bu maskenin K0 kancasıyla değeri gerçek gizlemede ≈ 0.
- **Kodek-içi sıfır kontrolü:** Δ̄_K0(kS) +5.64 ≈ Δ̄_K0(0) +5.61 → kanca kodek borusunda doğru çalışıyor. U'daki düşüş arıza değil, gizlemenin etkisi.
- **H13 cebiri tuttu** (Δ = Δ_0 + E − D): U: 5.61 + 2.41 − 7.61 = 0.41 ✓. Z: 5.61 + 2.79 − 9.05 = −0.65 ✓. Kâhinin uç noktası (E) yükseliyor ama H01'in kendi toparlanması (D) daha hızlı.
- **Bootstrap:** Δ_K0(U) GA **[−0.84, +2.06]**, R_KM^U GA [−0.10, 0.35], P(GERÇEKÇİDEN-SERT) 0.94. Seed-t GA [−1.03, +1.86].
  DOLGUYA BAĞLI sınıfının eşiği (0.3) GA'nın içinde kalıyor → sınıf **keşifsel**. "MDE büyüklüğünde kazanç yok" ise iki GA'yla da sağlam.
- Kart bandı Δ̄_K0(U) +1.0…+5.0 idi, ölçülen +0.42 **altında**. R_KM^U bandı 0.25…0.9, ölçülen 0.074 altında. Mekanizma ölçülü (cebir + D_U(H01) bant üstü), İNCELE gerekmez.

### H14b koşulu (tahlil-H14-a0 §5 okuma kuralı; yalnız rapor, karar kullanıcıda)
- **Δ̄_K0(U) = +0.42 < 2.15 → koşul SAĞLANMADI.** Bootstrap GA üst ucu 2.06, seed-t üst ucu 1.86, ikisi de 2.15'i dışlıyor.
  Okuma kuralına göre "gizlemeye bağlılık" bulgusu gerçek kodekte de geçerli ve **H14b önerilmez**.
- **Z satırı:** Δ̄_K0(Z) = −0.65 < 2.15 → H14-a0'daki sentetik T sonucu (−0.51) gerçek kod çözücünün zamansal gizlemesinde **tekrarlandı**. T'nin "komşu temiz" vekil sınırlılığı daralır.

## 5. CFT ve H05 satırları

**CFT taban (isteğe bağlı, betimleyici, n = 3):** temiz 41.71, kT 40.89 (C −0.81). Paket sıfır 21.57 → gri 26.25 → satır 28.30 → **U 30.25** → Z 32.45 → kS 21.47.
D_U +8.68 (3/3), D_U − D_S +1.95. Kol B'ninkiyle aynı desen (D_U +8.91). Tavan (g) tetiklenmedi. K5'te CFT taban kodekte yok (k5-finalistler.md satır 58, süre gerekçesi), val satırı yalnız tanı.

**H05 | H01 (isteğe bağlı, n = 1, tanısal): sıfır imzası kodekte de çöküyor.**

| dolgu | 0 (sıfır) | kS (kodek-içi sıfır) | G | S | **U** | Z |
|---|---|---|---|---|---|---|
| Δ(H05 − H01) | **+8.16** | **+7.96** | −1.22 | −0.57 | **−1.43** | −1.08 |
| H05 paket | 30.46 | 30.14 | 23.30 | 26.72 | 28.06 | 29.75 |

- H05'in üstünlüğü yalnız kayıp satırlar **tam sıfır** olduğunda var. Sıkıştırılmış akışta sıfır yazılsa bile duruyor (kS +7.96). Gerçek kod çözücü gizlemesinde (U, Z) H01'in **gerisinde**. Betik etiketi ÇÖKTÜ, n = 1 olduğu için yalnız tanısal.
- İmzanın davranış izi kS'de sürüyor: H05 kS p50'de 39.7 k tespit, temizde 28.9 k, H01 kS'de 26.2 k. H05b'deki FPPI artışıyla tutarlı. U'da H05 24.9 k tespitle normale dönüyor.
- H05 ölümü (H11 d1, H05b (vi)) gerçek kodekte de geçerli. Kart "H05b s1/s2 gelirse" diye önceden yazmıştı, H05b ağırlıkları artık var → §11 öneri 1.

## 6. Geç füzyon (GF ∪+NMS / WBF; H01 seed'leriyle eşli RGB/IR tek-modalite preds'leri)

| dolgu | GF ∪+NMS paket | GF WBF | D(GF∪NMS) | **H01 − GF∪NMS (homojen preds)** | H01 − GF WBF (homojen) |
|---|---|---|---|---|---|
| sıfır | 25.82 ± 2.84 | 25.88 | — | **−4.90** (−1.15 / −8.06 / −5.49; 0/3 > 0) | −4.96 |
| kS | 25.50 | 25.80 | −0.32 | −4.71 (0/3) | −5.01 |
| **U** | 27.52 ± 1.24 | 28.18 | +1.71 (bant −1…+3 içinde) | **+1.11** (2.69 / 1.11 / −0.47; 2/3; p 0.35) | +0.45 |
| Z | 28.40 ± 1.05 | 29.39 | +2.58 | **+1.77** (3.04 / 1.87 / 0.39; 3/3; p 0.15) | +0.78 |

- **Hat notu:** özet JSON'daki `delta_h01_eksi_gf_nms` H01'i metrics hattından alıyor (karışık hat: sıfır −4.19, U +1.71, Z +2.28). Yukarıdaki homojen değerler preds hattından.
  Sıfır satırı H14-a0'nın homojen değeriyle (−4.90) birebir aynı.
- **Okuma:** H01'in GF'ye göre paket açığı (sıfır −4.90) gerçek kodekte **kapanıyor ve işaret değiştiriyor** (U +1.11, Z +1.77). Sentetik merdivendeki desenin aynısı (gri −4.24, satır −0.61, T +2.55).
  Anlamlılık yok (n = 3). Kapsam notu olarak yazılmalı (I-5).

## 7. Merdiven figürü verisi (`sonuclar/analiz/h15_merdiven.csv`)

x = D_f(H01) (H01'in dolgu f altındaki kendi toparlanması), y = Δ̄_K0(f) (kâhin K0 kazancı). Ek sütunlar: D_f(dual), R_f(H01|dual), E, basamak, MAE.

| dolgu (tür) | x = D_f(H01) | **y = Δ̄_K0** (s0 / s1 / s2) | Δ̄_Kp | D_f(dual) | R_f(H01\|dual) | basamak | MAE (özgüne) |
|---|---|---|---|---|---|---|---|
| sıfır (sentetik, çıpa) | 0.00 | **+5.61** (6.05 / 6.12 / 4.67) | +4.01 | 0.00 | 1.000 | 103.3 | 103.5 |
| kS (kodek-içi sıfır, kontrol) | −0.15 | +5.64 (5.99 / 5.99 / 4.94) | +3.91 | +0.05 | 0.965 | 103.4 | 103.5 |
| gri (sentetik) | +2.15 | **+3.82** (4.12 / 4.45 / 2.90) | +3.03 | +4.36 | 0.608 | 48.6 | 48.7 |
| önceki satır (sentetik) | +5.76 | **+2.19** (3.10 / 2.04 / 1.44) | +1.51 | +8.46 | 0.522 | 7.9 | 13.0 |
| **U** (FFmpeg uzamsal) | **+7.61** | **+0.42** (0.97 / 0.46 / −0.19) | +0.57 | +10.82 | 0.431 | 3.3 | 10.1 |
| Z (FFmpeg zamansal, Z-a) | +9.05 | **−0.65** (0.23 / −0.74 / −1.45) | +0.36 | +12.66 | 0.360 | 3.8 | 8.6 |
| T (zamansal kopya, sentetik) | +9.76 | **−0.51** (0.19 / −0.34 / −1.37) | — | koşulmadı | — | — | — |
| (Udb0, deblok kapalı; kâhin yok) | +7.44 | — | — | +10.40 | 0.475 | 8.2 | 10.8 |

- Altı nokta (0, G, S, U, Z, T) **tek doğru üzerinde**: Pearson r = −0.993, Spearman −0.94 (yalnız Z↔T yer değiştiriyor). Eğim −0.64 mAP / puan toparlanma, sıfır kesişimi D ≈ 8.5.
  Kodek noktaları sentetik merdivenin **uzantısında**, sapma yok. Betimleyici, sonradan çizilmiş. Noktalar aynı H01 tabanını paylaştığı için bağımsız değil, p-değeri yazılmaz.
- İkinci panel önerisi: x = D_f(dual), y = R_f(H01|dual). Dropout kazancının korunma oranı da aynı sırayla düşüyor (1 → 0.61 → 0.52 → 0.43 → 0.36, Spearman −1.0).
- Figürde kS noktası "kodek borusu sıfırı yeniden üretiyor" kontrolü olarak ayrı işaretle gösterilmeli. T, sentetik olduğu için içi boş işaretle.

## 8. Görüntü düzeyi ve mekanizma

- **Gerçek oranlar:** MB kayıp 0.299 / 0.500. Bayt kayıp **0.302 / 0.499** (bant 0.22–0.40 / 0.40–0.60 içinde). Dilim başına RTP paketi RGB 1.76–1.80 (en çok 4), IR 1.14–1.15 (en çok 2), bant 1–3.
  Aynı dilim kaybını veren i.i.d. paket kayıp olasılığı q: p30 RGB 0.19 / IR 0.27, p50 RGB 0.35 / IR 0.47.
  Makaleye: "p30/p50 dilim kaybı, MTU 1.400 B'de yaklaşık %19–27 / %35–47 bağımsız paket kaybına karşılık gelir".
- **Gizleme:** 840/840 kayıplı karede stderr gizleme satırı. DC = AC = MV = kayıp MB sayısı (ort. 478). Kare tipi I. Kol U yalnız uzamsal.
- **PSNR_Y kodek-temiz:** RGB 44.6 dB (bant 36–44, **üstünde**), IR 46.0 dB (bant sınırında). Etkin I-kare QP ≈ 20 (x264 CQP ip_ratio; komut AYNEN). Sıkıştırma kartın varsaydığından hafif (I-6).
- **Mekanizma, basamak mı içerik mi?** Kartın mekanizması kenar basamağıydı (sıfır 103 > gri 49 > satır 7.9). U'nun basamağı 3.3, doğal kenarın (4.1–4.3) bile altında. Deblok sınırı yumuşatıyor.
  Ancak deblok kapalı ablasyon (Udb0) basamağı satır düzeyine çıkarıyor (8.2, satır 7.9), 8×8 blokların hepsi düz (doku yok), yine de D(dual) +10.40 ile satırdan (+8.46) belirgin iyi.
  Altı dolguda (0, G, S, Udb0, U, Z) **kayıp satırların özgüne MAE'si D(dual) sırasını birebir veriyor (Spearman −1.0)**, basamak −0.89.
  Okuma: sıfır/gri ile ötekiler arasındaki büyük farkı basamak (dağılım-dışı kenar) açıklıyor. Gerçekçi gizlemeler arasındaki sırayı ise kayıp şeride konan alçak frekans içeriğin doğruluğu açıklıyor.
  FFmpeg'in alt ve üst sağlam dilimlerden yaptığı blok-DC enterpolasyonu, yalnız üst satırı kopyalayan dolgudan daha doğru (MAE 10.1–10.8, satırda 13.0). Deblok payı küçük: dual +0.42, H01 +0.17, R_U 0.475 → 0.431.
  Bu sonradan yapılmış bir okuma (karar dışı). Teşhis figürünün metnine yalnız "sıralama" cümlesi girer (I-2).
- **Sızıntı dışlama (D_U > D_S neden arıza değil):** (i) U'nun kayıp satırlarda özgüne MAE'si 10.1, kodek-temizin 1.29 → özgün içerik taşınmıyor.
  (ii) (e) v2: dokulu bölgede |fark| ≤ 1 payı U 0.173 ≈ S 0.155. Önceki-satır dolgusu tanım gereği sızdıramaz ve aynı düzeyde.
  (iii) Bit akışında kayıp dilimler yok (alınan harita = düşürülen liste). (iv) Udb0 tamamen düz DC bloklarla bile aynı kazancı veriyor, doku sızıntısı olamaz.
  (v) kS ≈ sıfır → kodek borusu kayıp kümesini doğru uyguluyor.
- **Kol Z yan etkisi:** FPPI U'dan yüksek (dual p50 2.96 / 2.16, H01 2.82 / 2.10; kart öngörüsü P ≈ 0.6 tuttu). Kayıp şeritte YP iki katına yakın (dual p50 595 / 288): hayalet nesneler. mAP buna rağmen U'dan yüksek.
- **Spearman ρ(basamak, D(dual))**, beş kart dolgusu (0, G, S, U, Z): **−0.90** ≤ −0.7 ✓ (kart öngörüsü tuttu). U ↔ Z basamak sırası ters (3.3 / 3.8).

## 9. Bant karşılaştırması (ön-kayıtlı "Beklenen etki"; kural değil)

| ölçü | bant | ölçülen | |
|---|---|---|---|
| C(M) | −2.0…+0.3 | −0.81…+0.13 | içinde |
| bayt kayıp p30 / p50 | 0.22–0.40 / 0.40–0.60 | 0.302 / 0.499 | içinde |
| D_U: dual / H01 / RGB / IR / Kol B / Kol A | 2–9 / 0.5–6 / 1–5 / −0.5–4 / 1.5–7.5 / 0–4.5 | 10.82 / 7.61 / 5.41 / 5.08 / 8.91 / 6.10 | **hepsi üstünde** |
| D_U(GF) | −1…+3 | +1.71 | içinde |
| D_U > 0 sayısı | ≥ 15/18 | 18/18 | içinde |
| Δ̄_U(H01\|dual) / R_U | 1.4–5.4 / 0.25–0.95 | 2.43 / 0.431 | içinde (merkezin altında) |
| Δ̄_kS / R_iç | Δ̄_0 ± 1.0 (merkez −0.2) / 0.3–1.0 | Δ̄_0 − 0.195 / 0.446 | içinde (merkezde) |
| R_U(KolA\|KolB) | 0.2–0.9 | 0.407 | içinde |
| D_Z(dual) / R_Z | 3–12 / 0.0–0.9 | 12.66 / 0.360 | D_Z **üstünde**, R içinde |
| Δ̄_K0(U) / R_KM^U / Δ̄_Kp(U) | 1.0–5.0 / 0.25–0.9 / 0.5–4.0 | 0.42 / 0.074 / 0.57 | K0 ikisi **altında**, Kp alt sınırda |
| basamak U / Z | 6–25 / 5–20 | 3.3 / 3.8 | **altında** |
| Spearman(basamak, D(dual)) | ≤ −0.7 | −0.90 | tuttu |
| önsel sınıf / etiket | P(GERÇEKÇİ-BENZERİ) 0.65, P(ARA) 0.55 | GERÇEKÇİ-BENZERİ, ARA | modal sonuç |

Bant dışı değerlerin hepsi tek yönü gösteriyor: FFmpeg gizlemesi kartın varsaydığından **daha iyi** (basamak doğalın altında, MAE satırdan düşük). Bütün türetilmiş sapmalar (D_U ↑, Δ_K0 ↓) H13 cebiriyle bu tek nedene bağlanıyor.
Patoloji tavanları (g dahil) tetiklenmedi. "Literatürde görülmemiş kadar iyi" durumu yok. Δ_U ve R_U bant içinde, merkezin altında.

## 10. Kırmızı bayrak taraması (S / D / I)

**S (sayı sağlam mı): temiz.**
- Aşama 1/2 GEÇTİ. Aşama 3 kuralları bağımsız taramada 33 koşumda 0 ihlal. Tavan (a) fark 0.0, (b)/(c) v2/(e) v2 0, (d) yok, (f) en yüksek tutma 0.89 (Kp s0) < 0.95, K0 p50 en yüksek 30.00 < 31.0, (g) yok.
- Çapraz değerler H11/H13/H14-a0 ile 3. ondalığa kadar tutarlı (§1).
- Tek bozulma çekilişi (`bozulma_seed` 0) ve tek kodlama (QP 23 sabit): şerit ve içerik varyansı örneklenmedi (H11/H13 tasarımı). Bootstrap seed gürültüsünü ölçmüyor.
- Süreç notu: aşama-3 kapı raporu dosyası yok (§1). Bağımsız taramayla kapandı. Şef kuyruk.py çıktısına bakmalı.

**D (değişiklik devreye girdi mi): temiz.**
- Kodek senaryoları sıfırdan 7–11 puan farklı. kS sıfırı yeniden üretiyor (|D_kS| ≤ 0.34). Udb0 ≠ U (basamak 8.2 / 3.3). Kol Z ≠ U (zamansal pay 0.573).
- K0 ≠ noop her seed'de (Δ_K0(kS) +5.64 → kanca etkin). Maske hash 6/6. `h13_f_ihlal` 0.

**I (yorum, karar değiştirmez, metni değiştirir): 7 yorum bayrağı.**
- **I-1 (kartın mekanizma cümlesi tutmadı):** U, gri ile satır arasında değil, **satırın da ötesinde** (her modelde D_U > D_S, +1.5…+2.7). Kartın önceden yazdığı cümledeki "gri/önceki-satır korumasına (%52–61) yakın" ifadesi
  ölçülen %43 ile kurulursa abartılı olur. "Sentetik gerçekçi dolgular kazancı biraz yüksek gösteriyor ama sıfırdan çok daha iyi vekil" diye yazılmalı (sınıf hâlâ GERÇEKÇİ-BENZERİ).
- **I-2 (teşhis figürü metni):** kenar basamağı sıfır/gri ↔ gerçekçi ayrımını açıklıyor, gerçekçi dolgular arası sırayı açıklamıyor (Udb0: satırla aynı basamak, +1.9 daha iyi). MAE sırası birebir.
  Dış eleştirinin "sıfır-dolgu kenar basamağı ana teşhis figürü" önerisi korunur. Altyazıya "gerçekçi gizlemeler arasında sırayı içerik doğruluğu belirliyor (MAE)" eklenir (karar dışı, betimleyici).
- **I-3 (yakınlık sınıfı keşifsel):** GERÇEKÇİ-BENZERİ'nin alt eşiği (0.282) bootstrap GA'nın içinde (0.260). s2'nin R_U'su 0.278. Özet'e yalnız "sıfır dolgu abartıyor" ve "kazanç pozitif kalıyor" girer.
- **I-4 (H13 meşruiyet cümlesi kurulamaz):** kartın "Kâhin DOLGUDAN BAĞIMSIZ / ARA" satırındaki "iletim yan bilgisinin değeri gerçek gizlemede de korunuyor" cümlesi **kurulmaz**.
  Kurulacak olan "DOLGUYA BAĞLI" satırı: gerçek kod çözücü gizlemesinde K0 kancası kazandırmıyor (+0.42; sıfırda +5.61). Taslaktaki H13 bulgusu "bilgisiz dolguda (sıfır/gri)" diye daraltılmalı.
  Haritanın alıcıda bit akışından birebir türetilebildiği (hash eşitliği) ayrıca yazılabilir. Bu bir meşruiyet olgusu, kazanç iddiası değil.
- **I-5 (GF kapsamı):** H01 − GF homojen: sıfır −4.90 → U +1.11 (2/3) → Z +1.77 (3/3). Taslak katkı (ii) "küçük ağda eğitimsiz geç füzyonun altında kalıyor" cümlesinin paket ayağı sıfır dolguya özgü.
  Gerçek kodekte görülmüyor. H14-a0 I-2'nin gerçek kodek teyidi (anlamlılık yok).
- **I-6 (sıkıştırma kapsamı):** etkin QP ≈ 20, PSNR 44.6 / 46.0 dB → "QP 23" hafif sıkıştırma. DDIL bant darlığındaki QP 28–35 ekseni sınanmadı (kart kapsam dışı (iv)). Sınırlılığa bir yarım cümle.
- **I-7 (beklenti bantlarının toplu sapması):** D_U altı modelde de bant üstü, basamak ve kâhin bant altı. Hepsi tek ölçülmüş nedene (gizlemenin MAE'si) bağlanıyor ve tavanlar temiz.
  Bu yüzden İNCELE değil. Ama "bantlar H11'den türetilmişti, gerçek kodek sentetik dolguların hepsinden yumuşak" cümlesi gövdeye girmeli (ön-kayıt şeffaflığı).

**Bayrak sayısı:** engelleyici 0 · yorum bayrağı 7 (I-1…I-7).

## 11. Karar, sonraki adım, bütçe

**Karar (analiz kartı; durma sayacı ve Holm dışı): TUT, bulgu geçerli.**
- Birincil: H01|dual **ARA**, yakınlık **GERÇEKÇİ-BENZERİ** (R_U 0.431, Δ̄_U +2.43, 3/3).
- İkincil: KolA|KolB ARA / GERÇEKÇİ-BENZERİ (0.407). Kol Z ARA / GERÇEKÇİ-BENZERİ. SIFIR EN SERT GENELLEŞTİ (18/18).
- Kâhin K0/Kp **DOLGUYA BAĞLI**. H14b koşulu **sağlanmadı**. H05|H01 sıfır imzası kodekte de çöküyor (n = 1).
- **Öğrenilen:** gerçek H.264 dilim kaybı + FFmpeg gizlemesi, H11'in protokol bulgusunu **sertleştiriyor**. Sıfır dolgu kayıp etkisini ve dropout kazancını abartıyor (kazancın %43'ü kalıyor).
  Kayıp konumu yan bilgisinin K0 kancasıyla değeri gerçek gizlemede kayboluyor. Merdivenin tek değişkeni, gizlemenin kayıp şeride koyduğu içeriğin doğruluğu.

**Sonraki adım önerileri (karar şef/kullanıcı):**
1. **H05 s1/s2 kodek satırları** (kartta önceden yazılı isteğe bağlı satır: "+ H05b s1/s2 gelirse"). Yerel ≈ 10 dk. k4-h11-h05t bitince, K5 testinden önce, aynı `h15_kodek.py degerlendir` ile.
   H05|H01 kodek satırını n = 3'e çıkarır. Karar etkisi yok (H05 öldü), makaledeki "sıfır imzası" cümlesini n = 1'den kurtarır.
2. **dual × T s0–s2** (H14-a0 §7 önerisi, ≈ 10 dk, betimleyici): merdiven figürünün ikinci panelindeki tek boş hücre (R_T).
3. **K5 testi:** H15 satırları `k5-m3fd-test` kuyruğunda var (24 satır, önbellek + 7 senaryo). Testte (c)/(e) **v2** ölçütü ve Kol Z = Z-a kullanılmalı (val kararı).
   8 adet 740×400 kare 640×346'ya iniyor (son dilim 10 satır), bu yüzden v2 (c) denetiminin yarım dilimde yanlış alarm vermediği duman aşamasında görülmeli (H13 v1 yarım şerit emsali).
4. Ek kart **önerilmez**. H14b koşulu tutmadı. QP ekseni ve MTU dilimleri kapsam dışı kalır (sınırlılık).

**Bütçe görüşü:** H15 0 L4 harcadı (yerel ≈ 3.7 sa). Kalan iş K5. Öneri 1 ve 2 toplam ≈ 20 dk yerel GPU. Sıra k4-h11-h05t → (1, 2) → K5 testi. L4 etkilenmez.

## 12. Taslak paragrafı önerisi (Bulgular §5.x "Gerçek kod çözücü"; Sınırlılıklar; abartısız)

**Bulgular:**
> Sentetik dolguların gerçek bir kod çözücüyü ne kadar temsil ettiğini sınamak için aynı kayıp dilim kümesini gerçek bir H.264 akışına uyguladık. Görüntüler libx264 ile tüm-intra
> kodlandı (her dilim bir makroblok satırı, QP 23). Kayıp dilimlerin NAL birimleri akıştan silindi ve akış FFmpeg 9.1'in varsayılan hata gizlemesiyle çözüldü. Bu ayarda kodek
> borusu sıfır dolguyu birebir yeniden üretiyor (kodek içinde sıfır yazıldığında modellerin paket skoru sıfır dolgudakinden en çok 0.34 puan farklı). Sıkıştırmanın tek başına
> etkisi ihmal edilebilir düzeyde (−0.8 ile +0.1 mAP50). Kod çözücünün uzamsal gizlemesi kayıp satırları komşu sağlam dilimlerden enterpole ediyor. Bu gizleme altında, eğitimde
> kısmi sıfır bloğu görmemiş bütün modellerin paket skoru sıfır dolgudakinden yüksek (18/18 model-seed; model ortalamalarında +5 ile +11 mAP50). Fark gri ve önceki-satır dolgusundakinden de büyük. Modalite-dropout'un
> taban modele paket kazancı gerçek kod çözücüde +2.4 mAP50 (n = 3, üç seed'de de pozitif, %95 GA [+1.3, +4.9]). Sıfır dolguda bu kazanç +5.6 idi. Kazancın yalnız %43'ü
> korunuyor (%95 GA %26–68). Gri ve önceki-satır dolgusunda korunan pay %52–61, CFT tabanlı çiftte %41. Sıfır dolgu kısmi kaybın etkisini ve dropout'un kazancını abartıyor.
> Sentetik gerçekçi dolgular bu abartının çoğunu gideriyor ama kazancı gerçek gizlemedekinden biraz yüksek gösteriyor.
> Kayıp konumunu füzyon noktasına bildiren kâhin kancasının kazancı da aynı sırayı izliyor: sıfırda +5.6, gride +3.8, önceki satırda +2.2, kod çözücü gizlemesinde +0.4
> (%95 GA [−0.8, +2.1]), zamansal gizlemede −0.7. Kayıp haritası alıcıda gelen dilim başlıklarından birebir çıkarılabiliyor. Ama bu haritanın bu kullanım biçimiyle değeri,
> gizleme kayıp şeride kullanılabilir içerik koydukça kayboluyor.

**Sınırlılıklar (tek cümle eki):**
> Gerçek kodek denetimi tek bir kod çözücüyle (FFmpeg, varsayılan gizleme), tüm-intra kodlamayla, makroblok satırı boyutunda dilimlerle ve hafif sıkıştırmayla (QP 23, PSNR ≈ 45 dB) yapıldı.
> Daha yüksek sıkıştırma, P-kareli kodlama ve MTU boyutlu dilimler sınanmadı.

**Kurulmayacak cümleler:** "kodek gizlemesi gri/satır dolgusuna eşdeğer" (U ikisinden de yumuşak, sınıf keşifsel). "kayıp konumu bilgisi gerçek kodekte işe yaramaz" (yalnız K0/Kp ölçüldü).
"geç füzyon gerçek kodekte geride kalıyor" (n = 3, anlamsız). "dropout kazancı MDE'nin üstünde" (GA 2.15'i içeriyor).
