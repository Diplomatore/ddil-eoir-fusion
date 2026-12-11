# Tur Tahlili — K4 · Kart H09b (tam karartmada kapı ne yapıyor; kâhin-0 kazancı H02'ye özgü mü?) · s0, n = 1, tanısal

*deney-tahlilci · 2026-12-08 · Mod 2 (K4c), analiz kartı (yeniden eğitim yok, 0 L4, durma sayacına ve Holm ailesine girmez). Split: sahne/val (420 kare).
**Test kümesine bakılmadı.** Koşum başlatılmadı. Okunan/üretilen: `metrics.json`, `h09b_ayar.json`, `degerlendirme/eval_ozet.json`, preds; betik özeti
`results/analysis/h09b_decomposition.json`; karar dışı blok-bootstrap `results/analysis/h09b_blok_bootstrap.json`.*

Girdiler: `hypotheses/H09b.md` (ön-kayıt; mtime **13:44:28** < birim testi 13:51:15 < ilk kuyruk koşumu 13:55:13 → M1 ✔; mtime korunan kopya
`results/analysis/H09b.onkayit-kopya.md`, sha256 `0b30eb1f…` = kartın Sonuç doldurulmadan önceki hâli), `queues/k4-h09b.beklenti.json` (koşumlardan önce),
`results/beklenti-k4-h09b-asama2.md` (**GEÇTİ**), `results/tahlil-H09.md`, `results/tahlil-H02.md`, ONCELIK EK E.1–E.2.
Kuyruk durumu `kosum.py --kok . durum` ile doğrulandı: k4-h09b **5/5 BİTTİ rc = 0** (`runs/kuyruklar/k4-h09b.KUYRUK.done`, 371.7 s, durdurulan aşama yok).
Aşama 3 son aşama olduğu için kapı raporu yok. Kuralları §3'te elle denetledim.

| koşul | koşum | not |
|---|---|---|
| aşama 1 (kuyruk dışı) | `20261208-135115_h09b_birim_s0` | birim testi GEÇTİ (C5/C6 sabitlenmeyen bit-eşit, sabitlenen sapma 2.3e-8; H01 noop bit-eşit GPU+CPU; K0 yalnız düşen dilim × maskeli hücre; kanal 64/128/256 = H02) |
| duman (karara girmez) | `20261208-135142_h09b_duman_yerel_C5_s0`, `20261208-135157_h09b_duman_yerel_K0_s0` | `data/m3fd_duman/val` |
| **C0** kontrol (a) | `20261208-135513_h09b_C0_s0` | H09 C0 ile fark 0.0 (üç senaryo) |
| **H01-noop** kontrol (b) | `20261208-135648_h09b_h01_noop_s0` | H09 H01 ref ile fark 0.0 (p30, p50), değişen hücre 0 |
| **C5** ölü ← w̄_temiz | `20261208-135754_h09b_C5_s0` | birincil (i) |
| **C6** ayakta ← w̄_temiz | `20261208-135902_h09b_C6_s0` | birincil (i) |
| **H01-K0** kâhin-0, kapısız | `20261208-140003_h09b_h01_K0_s0` | birincil (ii) |
| sabit referanslar (yeniden koşulmadı) | H09 C0 `20261208-131227`, C1 `20261208-131946`, C4 `20261208-132853`, H01 ref `20261208-133011` | |

Ağırlıklar: H02 s0 `runs/20261208-051836_yolov8_dual_kapi_s0/egitim/weights/best.pt`; H01 s0 `runs/20261207-044840_yolov8_dual_md_s0/egitim/weights/best.pt` (sha256 `0da73c93…`).

## 0. Özet kutusu

| | |
|---|---|
| **Etiket (i), kart kuralı, betik** | **AY — n = 1, tanısal**. P_ayakta **1.18** (≥ 0.6), P_ölü **0.13** (< 0.4) |
| **Etiket (ii), kart kuralı, betik** | **GENEL — n = 1, tanısal**. O_H01 **+6.61** (≥ +5.0); S = O_H02 − O_H01 = **+0.67** |
| Ana okuma (i) | Tam IR karartmada C1'in −4.59'luk kaybının tamamı (fazlasıyla) **ayakta kalan RGB'nin ağırlığını temiz ortalamasına indirmekten** geliyor (C6 −5.41). Ölü IR'yi bastırmamak neredeyse zararsız (C5 −0.62). C6, C1'in sınıf desenini birebir üretiyor (People 13.8 vs 14.4, Car 53.50 vs 53.51) |
| Ana okuma (ii) | Kayıp yeri bilinip düşen modalite yerelde sıfırlanınca **kapısız H01 de aynı kazancı alıyor** (p50 +6.61 vs H02 +7.27; p30 +5.49 vs +5.41). Kâhin-0 kazancı kapılı eğitime özgü değil. Aynı kâhin altında H01 H02'den **+4.14 iyi** (27.93 vs 23.78) |
| Kırmızı bayrak | **0** (tavan a–f yok, plasebo yok). Uyarı: n = 1 |
| Beklenti sapması | (i)'de **0** (tüm bantların içinde; I bandın 0.06 içinde). (ii)'de **4**: O_H01 bandın 1.61, p50(K0) bandın 1.63, p30 O_H01 bandın 1.49 üstünde; kazancın yoğunlaştığı alt küme tahminin **tersi** (IR-düştü, RGB-düştü değil). Hepsi önceden yazılmış GENEL dalının içinde ve ölçümle tutarlı → İNCELE gerekmiyor (§2, §4c) |
| Önemli yan bulgu | Bu protokolde kayıp şeritler girdiden **kesin** tanınabiliyor (temiz 420 val karesinin hiçbirinde tamamen 0 olan 16-satır şerit yok, iki modalitede de). "Kâhin-0" burada eğitimsiz bir kurala dönüşebilir. Bu hem fırsat hem geçerlilik tehdidi (§4d, §5) |
| Bütçe | 0 L4. Yerel 371.7 s (kuyruk) + birim/duman ≈ 40 s |

## 1. Ölçüm okuması (val, n = 1, seed 0; `metrics.json`)

### 1a. Soru (i): tam karartma

| koşul | ölü w (P3/P4/P5) | ayakta w (P3/P4/P5) | IR kar. | People / Car | FPPI | duyarlılık@0.25 | tespit sayısı |
|---|---|---|---|---|---|---|---|
| C0 öğrenilmiş | IR 0.89 / 0.44 / 0.44 | RGB 1.08 / 1.11 / 1.01 | **21.01** | 29.9 / 66.7 | 1.98 | 0.360 | 54.261 |
| C5 ölü ← w̄_temiz | IR **0.90 / 0.91 / 0.79** | RGB 1.08 / 1.11 / 1.01 (C0 ile bit-eşit) | **20.39** | 30.8 / 66.2 | 2.25 | 0.371 | 62.359 |
| C6 ayakta ← w̄_temiz | IR 0.89 / 0.44 / 0.44 (C0 ile bit-eşit) | RGB **0.79 / 0.72 / 0.62** | **15.60** | 13.8 / 53.5 | **0.24** | **0.177** | **15.796** |
| H09 C1 (ikisi de w̄_temiz) | IR 0.90 / 0.91 / 0.79 | RGB 0.79 / 0.72 / 0.63 | 16.42 | 14.4 / 53.5 | 0.29 | 0.185 | 21.021 |

| ölçü | tanım | ölçülen | ön-kayıtlı bant | |
|---|---|---|---|---|
| Δ_ölü | IRkar(C5) − IRkar(C0) | **−0.62** | −2.0 … +0.5 (merkez −0.6) | ✔ |
| Δ_ayakta | IRkar(C6) − IRkar(C0) | **−5.41** | −6.0 … −2.5 | ✔ |
| IRkar(C5) / IRkar(C6) | | 20.39 / 15.60 | 19.0–21.5 / 15.0–18.5 | ✔ / ✔ |
| P_ölü | Δ_ölü / Δ_C1 (−4.59) | **0.135** | −0.1 … 0.45 | ✔ |
| P_ayakta | Δ_ayakta / Δ_C1 | **1.178** | 0.55 … 1.3 | ✔ |
| I (betimleyici) | Δ_C1 − Δ_ölü − Δ_ayakta | **+1.44** | −1.5 … +1.5 | ✔ (kenara 0.06) |
| Δ_ölü^RGB | RGBkar(C5) − RGBkar(C0) | **+0.31** | −1.0 … +0.5 | ✔ |
| Δ_ayakta^RGB | RGBkar(C6) − RGBkar(C0) | **−1.20** | −2.0 … 0 | ✔ |

RGB karartmada (ikincil, oran hesaplanmaz) aynı desen küçük ölçekte: ayakta IR'yi w̄_temiz'e indirmek −1.20 (Δ_C1^RGB −0.93'ten büyük),
ölü RGB'yi bastırmamak +0.31 (hafif **iyileşme**). FPPI C6 1.73 (C0 3.64), C5 4.06.

### 1b. Soru (ii): kâhin-0, kapısız H01

| koşul | p30 | **p50** | p50 RGB-düştü / IR-düştü | p50 People / Car | FPPI p50 | duyarlılık@0.25 p50 | tespit (p50) |
|---|---|---|---|---|---|---|---|
| H01-noop | 23.28 | **21.32** | 21.92 / 22.08 | 39.3 / 52.7 | 1.11 | 0.341 | 23.438 |
| **H01-K0** | 28.77 | **27.93** | 26.62 / **31.19** | 46.7 / 64.0 | 1.37 | 0.425 | 24.709 |
| H09 C0 (H02) | 19.86 | 16.51 | 17.47 / 15.95 | 24.6 / 45.4 | 0.61 | 0.216 | 12.162 |
| H09 C4 (H02 + kâhin-0) | 25.27 | 23.78 | 25.81 / 21.68 | 32.1 / 59.2 | 0.72 | 0.306 | 16.814 |

| ölçü | tanım | ölçülen | ön-kayıtlı bant | |
|---|---|---|---|---|
| **O_H01** | p50(K0) − p50(noop) | **+6.61** | −4 … +5 (merkez +1.0) | ✘ (1.61 üstünde) |
| p50(H01-K0) | | 27.93 | 17.3 … 26.3 | ✘ (1.63 üstünde) |
| O_H02 (H09, sabit) | p50(C4) − p50(C0) | +7.27 | — | |
| **S** | O_H02 − O_H01 | **+0.67** | ÖZGÜ için ≥ +5.27 | |
| O_H01 p30 / O_H02 p30 | | **+5.49 / +5.41** | O_H01 −3 … +4 | ✘ (1.49 üstünde) |
| O_H01 düşen kırılımı | RGB-düştü / IR-düştü | +4.71 / **+9.11** | "en çok RGB-düştü" | ✘ **ters** |
| K0 − C4 (aynı kâhin) | p50 / p30 | **+4.14 / +3.50** | — | |
| Tutma p50 | 27.93 / 35.29 | 0.79 | tavan 0.95 | ✔ |

Değişen hücre oranı (p50, P3/P4/P5): K0 0.4463 / 0.4463 / 0.6789 = H09 C4 ile **birebir** (tavan f). p30: 0.267 / 0.267 / 0.450.

### 1c. Kare/blok örneklemi (karar dışı; `scripts/analysis/h09b_blok_bootstrap.py`, 10 sahne bloğu, 2.000 iadeli örnek, preds düzeyi)

Preds düzeyi mAP, `metrics.json`'dan 0.4–1.3 farklı (saklanan tespitlerle pycocotools; önceki tahlillerdeki "preds düzeyi" ile aynı yol). Yalnız işaret ve
belirsizlik için. **Seed gürültüsünü ölçmez.**

| ölçü | nokta (preds) | %95 GA | blok + / − | etiket koşulunun tuttuğu örnek oranı |
|---|---|---|---|---|
| Δ_ayakta − Δ_ölü (IR kar.) | −5.94 | [−8.93, −1.47] | 2 / 7 | AY koşulu (P_ayakta ≥ 0.6 ve P_ölü < 0.4): **0.92** |
| Δ_ölü (IR kar.) | −0.56 | [−3.21, +0.72] | 2 / 7 | |
| Δ_ayakta (IR kar.) | −6.50 | [−11.11, −1.78] | 1 / 8 | |
| O_H01 p50 | +6.58 | [+2.63, +14.30] | 9 / 1 | O_H01 ≥ 5.0: **0.74**; ≤ 2.0 (ÖZGÜ): **0.013** |
| S p50 | +0.69 | [−3.31, +2.59] | 4 / 6 | |
| K0 − C4 p50 | +4.41 | [+0.03, +10.03] | 8 / 2 | |

Okuma: (i) AY'nin yönü kare örneklemine dayanıklı. Δ_ölü sıfırdan ayrılmıyor. (ii) ÖZGÜ kare örneklemiyle de dışlanıyor (%1.3). GENEL ile KISMİ arasındaki
sınır daha az kesin (%74 GENEL). S sıfırdan ayrılmıyor: kâhin-0 kazancında H02'ye özgü bir pay görülmüyor.

## 2. Kırmızı bayrak taraması

| denetim | ölçülen | sonuç |
|---|---|---|
| Tavan (a): C0 yeniden ↔ H09 C0 (rgb/ir karartma, p50) | 0.0 / 0.0 / 0.0 (bit-aynı) | ✔ (aşama 2 GEÇTİ) |
| Tavan (b): H01-noop ↔ H09 H01 ref (p30, p50) | 0.0 / 0.0; değişen hücre 0 | ✔ |
| Tavan (c): p50(K0) > 31.0 ya da tutma > 0.95 | 27.93; 0.79 | ✔ |
| Tavan (d): C5/C6 karartma > C0 + 3.0 | C5 +0.31 (RGB), −0.62 (IR); C6 −1.20, −5.41 | ✔ |
| Tavan (e): sabitleme denetimi | sapma maks 2.3e-8 (≤ 1e-6); sabitlenmeyen bit-eşit = 1 (metrics: C5 ayakta RGB 1.07748 = C0, C6 ölü IR 0.89071 = C0); sabitlenen değişen hücre oranı 1.0 | ✔ |
| Tavan (f): K0 maske = H09 C4 ± 0.001 | 0.446326 / 0.446326 / 0.678911 (fark 0) | ✔ |
| Plasebo | C5 ≠ C6 (20.39 / 15.60); K0 ≠ noop (+6.61); kanca katmanı 3 | ✔ |
| n | n = 1 | **uyarı** (kart n = 1'de "tanısal" etiketini önceden tanımlıyor) |
| "Görülmemiş kadar iyi" (K0) | tavan (c) altında. Alt küme notu: IR-düştü 31.19, aynı karelerde RGB-only uzman 30.2 (hata-analizi §4; 3 seed, K3 tabanı). Fark +1.0 < H06 tavan (b)'nin 1.5 puanlık payı. K0'da RGB tam + IR'nin %50'si sağlam, tek-modalite uzmanını hafif geçmesi beklenir | bayrak değil |
| Beklentinin tersi (ii) | önceden yazılmış GENEL dalı (P 0.20) + kartın karşı gerekçesi ("kâhin-0 bozuk şerit özniteliklerini siliyor"). Sağlam iki sınıf (People +7.4, Car +11.3), iki alt küme (+4.7, +9.1), tespit sayısı makul (+5 %), FPPI 1.11 → 1.37. Sızıntı ya da maske hatası işareti yok | İNCELE değil (açıklanabilir sapma) |

**Kırmızı bayrak: 0.**

## 3. Aşama 3 kuralları (`k4-h09b.beklenti.json`; son aşama, elle)

| kural | bulgu | |
|---|---|---|
| sonlu | tüm değerler sonlu | ✔ |
| kollar_farkli | C5 20.387 / C6 15.597 / K0 27.927 | ✔ |
| min_kosum 3 | 3 | ✔ |
| yon_vs C6 < C5 (bilgi) | 15.60 < 20.39 | ✔ |
| aralik K0 ∈ [0, 31.0] | 27.93 | ✔ |
| ikincil tutma p50 ≤ 0.95 | 0.791 | ✔ |
| ikincil ref_fark ≤ +3.0 (C5, C6; RGB ve IR) | +0.31, −0.62, −1.20, −5.41 | ✔ |
| ikincil sabit_sapma_maks ≤ 1e-6 | 2.3e-8 (C5, C6) | ✔ |
| ikincil sabitlenmeyen_bit_esit = 1 | 1 / 1 | ✔ |
| ikincil sabitlenen_degisen_orani_min ≥ 0.5 | 1.0 / 1.0 | ✔ |
| ikincil K0 değişen hücre oranı (k21/k22/k23) | 0.44633 / 0.44633 / 0.67891 | ✔ |
| ikincil kanca_katman_sayisi = 3 | 3 / 3 / 3 | ✔ |

## 4. Teşhis — sonuç ne diyor?

**(a) Soru (i): AY (n = 1, tanısal).** Tam IR karartmada, öğrenilmiş kapının işe yarayan eylemi ayakta kalan RGB'yi temiz düzeyinin (≈ 0.71) üstünde,
≈ 1.0–1.1'de tutmak. Yalnız bunu geri almak (C6) IR karartmayı −5.41 düşürüyor. Bu, iki ağırlığı birden temiz ortalamasına çeken C1'in (−4.59) **tamamından
fazla**. Yalnız ölü IR'nin bastırılmasını geri almak (C5; P4/P5'te ölü IR ≈ 2 kat büyük geçiyor) −0.62 veriyor. Kare örnekleminde bu fark sıfırdan
ayrılmıyor. Aşağı akış, bastırılmamış ölü IR özniteliğine büyük ölçüde dayanıklı. Bu, H09 kartının KY mekanizmasını ("aşağı akış ölü modaliteyi kapıya
devretti") tam karartma için **zayıflatıyor**. tahlil-H09 §4b'deki sonradan okuma tek değişkenli testle doğrulandı.

Mekanizma (ölçülen, nedensel değil): C6'nın kaybı **güven çöküşü**. Duyarlılık@0.25 0.360 → 0.177, tespit sayısı 54.3 k → 15.8 k, FPPI 1.98 → 0.24.
Kayıp People'da yoğun (29.9 → 13.8). Sınıf deseni C1 ile birebir (People 13.8 / 14.4, Car 53.50 / 53.51). Algılama başlığının güveni ayakta kalanın
öznitelik genliğiyle ölçekleniyor. Ağırlık düşünce skorlar eşiğin altına iniyor. I = +1.44 (alt-toplamsal) aynı okumayla tutarlı: ayakta kalan zaten
düşükken ölü IR'yi büyük geçirmek (C1, C6'ya göre) toplam genliği biraz geri veriyor ve kaybı 0.82 azaltıyor.

**Kapsam sınırı.** (1) Bu bir **gereklilik** sonucu: yükseltilmiş genliği geri almak zarar veriyor. Yükseltmenin tek başına **yeterli** olduğu sınanmadı
(kart: "C1 + ayakta ← w̄_kar_kalan" kapsam dışı, ayrı kart H09c). (2) Yalnız tam karartma, tek kapı tasarımı, H02 s0. (3) Dilim kaybında (p30/p50)
aynı eylemin yerel ölçekte işlediği sınanmadı. H02'nin p50'de ayakta kalanı yükseltmediği (P3 w_RGB 0.74, w_IR 0.81) zaten biliniyor.

**(b) Soru (ii): GENEL (n = 1, tanısal).** Kâhin-0'ın kazancı kapılı eğitime özgü değil: kapısız H01 aynı hücrelerde sıfırlanınca p50'de +6.61 (H02 +7.27),
p30'da +5.49 (H02 +5.41) alıyor. S = +0.67 kare örnekleminde sıfırdan ayrılmıyor. Kartın ÖZGÜ gerekçesi ("H01 kesin sıfır özniteliği eğitimde görmedi,
kullanamaz") yanlış çıktı. Ağ, eğitimde hiç görmediği kesin sıfır özniteliği bozuk şerit özniteliğinden çok daha iyi işliyor. Kartın karşı gerekçesi
(kâhin-0 bozuk şerit özniteliklerini, kenar artefaktları dahil, siliyor) ölçümle uyumlu. Kazanç asıl yerel **bozuk-öznitelik zararının kaldırılmasından**
geliyor, kapının öğrettiği bir yetenekten değil.

**(c) H02 aynı kâhin altında da H01'in gerisinde.** K0 − C4 = +4.14 (p50), +3.50 (p30); blok 8/10, GA [+0.03, +10.03]. H02 kâhin altında da az tespit
üretiyor (p50 tespit 16.8 k vs H01-K0 24.7 k; duyarlılık 0.306 vs 0.425). Bu, tahlil-H09'un ana okumasını ("p50 açığının ≈ %70–78'i kapıyla birlikte
eğitilmiş ağırlıklarda") bağımsız bir yoldan destekliyor: konum bilgisi iki ağa da verilince açık kapanmıyor.

**(d) Beklenti sapmaları (ii) ve bir geçerlilik notu.** O_H01 bantları ÖZGÜ önseline (0.55) göre çizilmişti. Ölçüm GENEL dalının içinde, bandın ≈ 1.6
üstünde. Alt küme yönü ters: H01'in kazancı IR-düştü karelerde (+9.11), H02'ninki RGB-düştü karelerde (+8.34). Olası açıklama (sınanmadı): H01 IR'ye
baskın (hata-analizi §4 asimetrisi), bu yüzden bozuk IR şeritleri en çok onu bozuyor. H02'nin kapısı p50'de RGB'yi zaten IR'den fazla kısıyor
(P3–P5 w_RGB 0.74/0.63/0.57, w_IR 0.81/0.80/0.76). Etiketi değiştirmez.
**Geçerlilik notu (karar dışı, yeni ölçüm):** `bozulma.py` kayıp şeritleri tam 0 ile dolduruyor (`_serit_kaybi`, satır 157). Temiz 420 val karesinin
hiçbirinde, iki modalitede de, tamamen 0 olan 16-satır şerit yok (yerel sayım `scripts/analysis/sifir_serit_say.py`; sonuç 0/0). Yani bu protokolde "kâhin" maske girdiden
**kesin** türetilebilir ve H01 + sıfır-şerit kuralı, eğitimsiz, p50'yi ≈ 27.9'a çıkarabilir (H01 21.3; GF ∪+NMS p50 s0 23.8, üç seed ort. 26.6,
`gec_fuzyon_tabani.json`). Bu sonuç sıfır dolgusuna bağlı. Gerçek kod çözücüler kayıp makroblokları genellikle gri, önceki satır kopyası ya da önceki kareyle
gizler. Sıfır-dolgu tanımasını kullanan her yöntem bir hakemin "protokol sömürüsü" itirazına açık. Kâhin satırları makalede **üst sınır** olarak kalmalı.

## 5. Sonraki adım önerisi

1. **Kesin etiket: H02b (s1, s2) sonrası aynı kuyruk** (`ozet --seedler 0,1,2`). AY'nin 3/3 koşulu (Δ_ayakta < Δ_ölü) ve ÖZGÜ dışlamasının 3/3 eşlemesi
   o zaman devreye girer. H01 s1/s2 best.pt'leri yerelde varsa O_H01'in seed dağılımı da (karar dışı). Yerel ≈ 2 × 6 dk, 0 L4.
2. **Yeni kart önerisi (hipotez-tasarımcısına; otomatik değil):** "**H01 + girdi-türevli kayıp maskesi × 0** (eğitimsiz)". Bu protokolde neredeyse bedava
   bir kol ve H05/H06'nın öğrenilmiş yerel sinyalinin geçmesi gereken **kapısız taban** olur. Aynı kartta zorunlu duyarlılık: kayıp şerit dolgusu 0 yerine
   gri (127) ve önceki-satır kopyası. Bu ek değerlendirme senaryosu demek, yani **protokol eki → kullanıcı onayı gerekir**. Sıfır-dolgu dışında kural
   işlemiyorsa yöntem değil, protokol artefaktı olarak raporlanır.
3. AY'nin yeterlilik sorusu (H09c: C1 + ayakta ← w̄_kar_kalan) düşük öncelik. Makalenin tezine katkısı küçük. H06'nın tam-karartma yorumu için gerekirse.
4. H09b bir tur kartı değil. TUT/ÖLDÜR yok. Durma sayacına girmez.

## 6. H06 yorumu için (H06'nın beklentisini, eşiklerini, kararını değiştirmez; ONCELIK E.2 okuma kuralları)

ONCELIK E.2'nin iki okuma kuralı bu etiketlerle şöyle işler (ikisi de n = 1 tanısal, H02b sonrası kesinleşir). **(1) AY:** H06 kapı haritasında
"ayakta-yükseltme oranı" (E.2 madde 1a/1b) tam karartma için birincil **yorum** ölçüsü olarak öne alınır, kartın mekanizma oranı (ölü modalitenin
bastırılması) ise tam karartmada işe yarayan eylemi ölçmüyor diye okunur. Ama AY yalnız tam karartmada sınandı. H06'nın asıl sorusu olan dilim kaybında
ayakta kalanın yerel yükseltilmesinin işe yaradığı bilinmiyor. H06 tahlilinde (1a) betimleyici kalır, nedensel dil kullanılmaz. **(2) GENEL:** H06 ablasyon
(2)'nin yanındaki kâhin-0 satırı yalnız **üst sınır** olarak yazılır, "kapılı eğitim aşağı akışa yerel sıfırı öğretti" kanıtı sayılmaz. H06 ile H02'nin
kâhin-0 değerleri kapılı eğitimin etkisi diye karşılaştırılmaz. Doğru kıyas çıpası kapısız tavan **H01 + kâhin-0 = 27.93** (s0; H01 s1/s2 için aynı
kanca). H06'nın öğrenilmiş kapısı bu tavanın ne kadarını kapatıyor, H06'nın yerel sinyal değerinin ölçüsü budur. Ek olarak K0 − C4 = +4.14, kapının
eğitime katılmasının konum bilgisinden bağımsız bir bedeli olduğunu gösteriyor. Bu, H06'nın **SİNYALDEN BAĞIMSIZ ZARAR** dalını mekanizma olarak
**açık tutar**, ama etiket yine yalnız H06'nın I_kapı tanımıyla verilir. Bunların hepsi sonradan eklenen, karar dışı okumalardır ve tahlilde öyle beyan edilir.

## 7. Öğrenilen (başarısız denemeler tablosu, H02 satırına ek)

"Tam modalite kaybında H02'nin kapısının işe yarayan eylemi ölü modaliteyi bastırmak değil, ayakta kalanın genliğini temiz düzeyinin üstünde tutmak
(tanısal, n = 1, ön-kayıtlı etiket AY). Yalnız ayakta kalanın ağırlığı temiz ortalamasına çekilince IR karartma −5.4 düşüyor (güven çöküşü: tespit
sayısı ≈ %29'una iniyor). Yalnız ölününki çekilince −0.6. Aşağı akış bastırılmamış ölü özniteliğe dayanıklı. Kayıp yeri bilinip düşen modalite yerelde
sıfırlanınca kapısız H01 de H02 kadar kazanıyor (p50 +6.6 vs +7.3; ön-kayıtlı etiket GENEL). H02'nin kâhin kazancı kapılı eğitime özgü bir yetenek
göstermiyor. Aynı kâhin altında H01 H02'den +4.1 iyi kalıyor: H02'nin açığı konum bilgisinden bağımsız."

## 8. Arıza tablosu önerisi

Yok. Aşama 2 GEÇTİ, aşama 3 kuralları ve tavan (a)–(f) tuttu. (ii)'deki beklenti sapmaları önceden yazılmış GENEL dalının içinde ve ölçümle açıklandı.
Geçersiz koşum yok. Günlüğe yalnız tur satırı eklendi.

## 9. Tekrar üretim

```
PY=env/.venv/Scripts/python.exe   # PYTHONIOENCODING=utf-8
$PY ../../tools/kosum.py --kok . durum                 # k4-h09b 5/5 BİTTİ rc=0
$PY scripts/analysis/h09b_decomposition.py ozet --seedler 0                                # → results/analysis/h09b_decomposition.json (etiketler, tavanlar)
$PY -I -X utf8 scripts/analysis/h09b_blok_bootstrap.py --ws . --cikti results/analysis/h09b_blok_bootstrap.json   # karar dışı, rng 0, 2000 örnek
# eval ayrıntısı (duyarlılık@0.25, tespit sayısı): runs/<koşum>/degerlendirme/eval_ozet.json
$PY -I scripts/analysis/sifir_serit_say.py .                                         # temiz val, 16-satır ızgarasında tamamen 0 şerit: 0/420 kare (RGB ve IR)
```
