# Tur Tahlili — K4 · Kartlar H09 + H09b · n = 3 KESİN etiketler (s0 + s1 + s2)

*deney-tahlilci · 2026-12-09 · Mod 2 (K4c), iki analiz kartı (yeniden eğitim yok, 0 L4, durma sayacına ve Holm ailesine girmez). Split: sahne/val (420 kare).
**Test kümesine bakılmadı.** Koşum başlatılmadı, GPU kullanılmadı (özetler CPU'da, yalnız `metrics.json` / `h09b_ayar.json` okundu).*

Girdiler: `hypotheses/H09.md`, `hypotheses/H09b.md` (Karar kuralı n = 3 dalları; ön-kayıt kopyaları `results/analysis/H09{,b}.onkayit-kopya.md`),
`queues/k4-h09-n3.beklenti.json` (mtime 2026-12-08 23:17:03 < ilk n = 3 koşumu 23:54:11 → M1 ✔; `on_not_tahlilci` R_p50 payda uyarısı dahil),
`results/beklenti-k4-h09-n3-asama1.md` (**GEÇTİ**), `-asama2.md` (**GEÇTİ**), `results/tahlil-H09.md`, `tahlil-H09b.md` (s0), `tahlil-H02b.md`.
Kuyruk: `runs/kuyruklar/k4-h09-n3.KUYRUK.done` **28/28 rc = 0**, 2.821.8 s, durdurulan aşama yok. Aşama 3 son aşama, kuralları §2'de elle denetlendi.
Özet betikleri (s0 dosyalarının üzerine yazılmadı):

```
PY=env/.venv/Scripts/python.exe   # PYTHONUTF8=1 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=""
$PY scripts/analysis/h09_gate_intervention.py ozet --seedler 0,1,2 --cikti results/analysis/h09_kapi_mudahale_n3.json
$PY scripts/analysis/h09b_decomposition.py  ozet --seedler 0,1,2 --cikti results/analysis/h09b_ayristirma_n3.json
```

Ağırlıklar: H02 s0/s1/s2 `runs/20261208-051836 / 20261208-121144 / 20261208-131106_yolov8_dual_kapi_s{0,1,2}`, H01 s0/s1/s2 `runs/20261207-044840 / 054530 / 064208_yolov8_dual_md_s{0,1,2}`.
s1/s2 koşumları: H09 C0 `20261208-235646` / `20261209-000611`, C1 `001509` / `002818`, C2 `001741` / `003156`, C3 `002033` / `003448`, C4 `002208` / `003613`,
H01 ref `20261208-235927` / `20261209-000856`; H09b C0 `000307` / `001132`, noop `000459` / `001313`, C5 `002357` / `003735`, C6 `002526` / `003846`, K0 `002645` / `003951`.
s0 koşumları değişmedi (tahlil-H09, tahlil-H09b).

## 0. Özet kutusu

| | |
|---|---|
| **H09 etiketi (betik, kart kuralı)** | **HİÇBİRİ — n = 3** (KY değil, AZ değil). Kâhin: **KAPI YOLU KAPASİTELİ — n = 3** (kural tuttu, 0.23 farkla; yorum sınırı §3b) |
| H09 gerekçe | G_kar **2.27** < 3.0 (s0'daki 2.76'dan **uzaklaştı**; 3/3 seed > 0) ve R_p50 **0.010** < 0.5 (ön-kayıtlı ortalamaların oranı: pay +0.012 / payda +1.221). AZ'nin 3/3 koşulu (p50 C1 > C0) 1/3 → AZ hiçbir R tanımında mümkün değil |
| **H09b etiketi (i)** | **AY — n = 3**. P_ayakta **1.07** (≥ 0.6), P_ölü **0.05** (< 0.4), 3/3 seed'de Δ_ayakta < Δ_ölü |
| **H09b etiketi (ii)** | **GENEL — n = 3**. O_H01 **+6.17** (≥ +5.0; seed 6.61 / 6.50 / 5.40), S **−0.25** (GA95 [−2.57, +2.07]). ÖZGÜ dışlandı |
| Ana okuma | (1) Tam karartmada kapının işe yarayan eylemi ayakta kalanı yükseltmek: üç tohumda tekrarlandı. (2) Kâhin-0 kazancı kapılı eğitime özgü değil: tekrarlandı. (3) H09'un sorusunun öncülü ("H02 paketi −4.8 düşürdü") **yalnız s0'da var**: H01 − H02 p50 +4.81 / −0.90 / −0.24. Kapıyı sabitlemek p50'yi ortalamada değiştirmiyor (+0.01 ± 0.94) |
| s0 okumasından düşen | "Aynı kâhin altında H01, H02'den +4.1 iyi" (tahlil-H09b §4c) **tekrarlanmadı**: K0 − C4 +4.14 / −0.69 / +0.96, ort. +1.47, GA95 [−4.64, +7.58]. "Açığın ≈ %70–78'i kapıyla eğitilmiş ağırlıklarda" (tahlil-H09 §4a) yalnız s0 için anlamlı (öteki seed'lerde açık yok) |
| Kırmızı bayrak | **0** (H09 tavan a–d, H09b tavan a–f yok; plasebo yok) |
| R_p50 payda | Ön-kayıtta yazıldığı gibi uygulandı (payda +1.22 > 0 → tanımlı). Duyarlılık: oranların ortalaması 1.15 (s2 oranı 2.85, payda −0.24) olsaydı etiket "ETİKETSİZ" olurdu; **hiçbir tanımda KY ya da AZ çıkmıyor** (§3a) |
| Bütçe | 0 L4. Yerel kuyruk 47 dk (GTX 1650, şef). Özet CPU < 10 s |

## 1. Ölçüm okuması (val, n = 3; yerel GTX 1650)

### 1a. H09 — seed başına (p50 ve karartmalar)

| seed | C0 p50 | C1 | C2 | C3 | C4 | H01 | IR kar. C0 → C1 (H01) | RGB kar. C0 → C1 | C0 temiz |
|---|---|---|---|---|---|---|---|---|---|
| s0 | 16.51 | 17.59 | 17.91 | 17.83 | 23.78 | 21.32 | 21.01 → 16.42 (22.49) | 31.99 → 31.06 | 35.01 |
| s1 | 20.86 | 20.51 | 20.04 | 23.03 | 27.15 | 19.95 | 25.86 → 20.81 (22.07) | 31.87 → 31.92 | 36.90 |
| s2 | 20.61 | 19.91 | 20.31 | 21.48 | 24.81 | 20.36 | 21.98 → 18.91 (22.58) | 28.96 → 28.94 | 34.90 |
| **ort.** | **19.33** | 19.34 | 19.42 | **20.78** | 25.25 | **20.55** | | | |

### 1b. H09 — kart ölçüleri (betik, `h09_kapi_mudahale_n3.json`; GA95 t, df 2, karar dışı)

| ölçü | s0 / s1 / s2 | ort ± std | GA95 | eşik (Karar kuralı) | |
|---|---|---|---|---|---|
| **G_kar** | 2.76 / 2.50 / 1.55 | **2.27 ± 0.64** | [0.68, 3.85] | KY: ≥ 3.0 | ✘ |
| ↳ 3/3 G_kar > 0 | ✔ ✔ ✔ | | | KY (n = 3) | ✔ |
| **R_p50 pay** (C1 − C0) | +1.08 / −0.35 / −0.69 | +0.012 ± 0.94 | [−2.31, +2.34] | | |
| **R_p50 payda** (H01 − C0) | +4.81 / −0.90 / −0.24 | +1.22 ± 3.13 | | | |
| **R_p50** (ortalamaların oranı) | (0.22 / 0.38 / 2.85) | **0.010** | | KY: < 0.5 · AZ: ≥ 0.5 | < 0.5 |
| **E_IR** | −6.07 / −1.26 / −3.66 | **−3.66 ± 2.41** | [−9.64, +2.32] | KY: ≤ −3.0 | ✔ |
| AZ 3/3: p50(C1) > p50(C0) | ✔ ✘ ✘ | | | AZ (n = 3) | ✘ |
| **O** (C3 − C0) | 1.32 / 2.17 / 0.87 | **+1.45 ± 0.66** | [−0.19, +3.10] | YETERSİZ: < 1.0 | değil |
| p50(C3) − p50(H01) | −3.49 / +3.08 / +1.11 | **+0.23** ± 3.37 | [−8.14, +8.60] | KAPASİTELİ: ort. C3 ≥ ort. H01 | ✔ (0.23) |
| C2 temiz − C0 (ikincil) | −1.89 / −1.32 / −1.55 | −1.59 ± 0.29 | [−2.30, −0.88] | s0 bandı −0.5…−3 | içinde 3/3 |
| G_kar(C2) (ikincil) | 0.59 / 1.45 / 0.01 | 0.68 ± 0.73 | | "C2 karartma C1'den kötü" | ✘ **ters 3/3** |
| C4 − C0 (ikincil) | 7.27 / 6.29 / 4.20 | +5.92 ± 1.57 | [2.02, 9.82] | s0 bandı −2…+6 | ort. içinde |
| C4 − H01 (ikincil) | 2.46 / 7.19 / 4.44 | +4.70 ± 2.38 | [−1.20, +10.60] | | |

Etiket hesabı (betik): KY = G ≥ 3.0 ∧ R < 0.5 ∧ E ≤ −3.0 ∧ 3/3 G > 0 → G'de düşüyor. AZ = R ≥ 0.5 ∧ 3/3 C1 > C0 → ikisinde de düşüyor.
HİÇBİRİ = G < 3.0 ∧ R < 0.5 → **tutuyor**. Kâhin: ort. C3 20.78 ≥ ort. H01 20.55 → KAPASİTELİ; O 1.45 ≥ 1.0 → YETERSİZ değil.

### 1c. H09b — seed başına

| seed | IR kar. C0 | C5 (ölü ← w̄) | C6 (ayakta ← w̄) | Δ_C1 | Δ_ölü | Δ_ayakta | P_ölü | P_ayakta | I | p50 H01 noop → K0 | O_H01 | O_H02 | S | K0 − C4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | 21.01 | 20.39 | 15.60 | −4.59 | −0.62 | −5.41 | 0.135 | 1.178 | +1.44 | 21.32 → 27.93 | +6.61 | +7.27 | +0.67 | +4.14 |
| s1 | 25.86 | 25.85 | 20.53 | −5.05 | −0.01 | −5.34 | 0.001 | 1.057 | +0.30 | 19.95 → 26.46 | +6.50 | +6.29 | −0.21 | −0.69 |
| s2 | 21.98 | 22.02 | 19.08 | −3.07 | +0.05 | −2.90 | −0.015 | 0.947 | −0.21 | 20.36 → 25.77 | +5.40 | +4.20 | −1.20 | +0.96 |
| **n = 3** | | | | **−4.23** | **−0.19** | **−4.55** | **0.046** | **1.074** | +0.51 | 20.55 → 26.72 | **+6.17** | +5.92 | **−0.25** | +1.47 |

Etiket oranı ortalamaların oranıyla (kart): P = ort. Δ / ort. Δ_C1, her seed'in Δ_C1'i kendi H09 C1 − C0'ı.

### 1d. H09b — kart ölçüleri (GA95 t, df 2, karar dışı)

| ölçü | ort ± std | GA95 | eşik | |
|---|---|---|---|---|
| Δ_ayakta − Δ_ölü | −4.36 ± 1.25 | [−7.46, −1.25] (p 0.026) | AY 3/3: Δ_ayakta < Δ_ölü | ✔ 3/3 |
| Δ_ölü | −0.19 ± 0.37 | [−1.11, +0.72] | — | sıfırdan ayrılmıyor |
| Δ_ayakta | −4.55 ± 1.43 | [−8.09, −1.00] | — | |
| **P_ayakta / P_ölü** | 1.074 / 0.046 | | AY: ≥ 0.6 / < 0.4 | ✔ / ✔ |
| **O_H01** | +6.17 ± 0.67 | [+4.51, +7.83] | GENEL: ≥ +5.0 | ✔ (seed min 5.40) |
| **S** | −0.25 ± 0.93 | [−2.57, +2.07] | ÖZGÜ: O_H01 ≤ 2.0 | ✘ |
| p30 O_H01 / O_H02 | +5.06 / +4.15 | | (ikincil) | |
| RGB kar. Δ_ölü / Δ_ayakta / Δ_C1 | −0.00 / −0.52 / −0.30 | | (ikincil, oran yok) | aynı yön, küçük |

Sınırda değer (eşiğe < 0.1): yok (betik `notlar` boş).

## 2. Kırmızı bayrak ve geçerlilik taraması

| denetim | ölçülen | |
|---|---|---|
| H09 tavan (a): C0 ↔ Colab ≤ 0.05 (temiz, p50; aşama 2 ayrıca p30/karartmalar) | maks \|fark\| 0.0196 (s1 temiz); p50 ≤ 0.0067 | ✔ (aşama 2 GEÇTİ) |
| H09 tavan (b): C3 p50 > 31.0 ya da tutma > 0.95 | maks 23.03; tutma ≤ 0.63 (s1 23.03 / 36.90) | ✔ |
| H09 tavan (c): C1 senaryoda > C0 + 3 ve temiz > C0 + 1 | C1 temiz −0.33 / −0.90 / −0.53 | ✔ |
| H09 tavan (d): w̄ örneğinde val/test kimliği | `h09_wbar.json` üç anahtarda kesişim 0 | ✔ |
| H09b tavan (a): C0 kontrol ↔ H09 C0 ≤ 0.01 (aynı cihaz) | 0.0 / 0.0 / 0.0 (üç seed, üç senaryo, bit-aynı) | ✔ |
| H09b tavan (b): noop ↔ H09 H01 ref ≤ 0.01 | 0.0 (üç seed, p30, p50); değişen hücre 0 | ✔ |
| H09b tavan (c): K0 p50 > 31.0 ya da tutma > 0.95 | maks 27.93; tutma 0.79 / 0.73 / 0.77 | ✔ |
| H09b tavan (d): C5/C6 karartma > C0 + 3 | maks +0.38 | ✔ |
| H09b tavan (e): sabitleme | sapma maks 2.9e-8; sabitlenmeyen bit-eşit 3/3; sabitlenen değişen oran 1.0 | ✔ |
| H09b tavan (f) + C3/C4 maske: değişen hücre oranı p50 | 0.446326 / 0.446326 / 0.678911 her seed, her koşul (K0, C3, C4) = s0 | ✔ |
| C0 kapı haritası ↔ Colab (k21 p50 oranı ± 0.01) | s1 0.94991 (Colab 0.94992), s2 0.87825 (0.87823) | ✔ |
| Plasebo (C1/C2 p50 C0 ile bit-aynı değil) | C1 − C0: +1.08 / −0.35 / −0.69; C2: +1.40 / −0.82 / −0.30 | ✔ |
| Kanca katmanı | H09 kapılı koşumlar 3, H01 ref 0 (kancasız), H09b 3 | ✔ |
| Aşama 3 kuralları (elle; son aşama) | sonlu; min_kosum 14; p50 ≤ 31.0; tutma ≤ 0.95; ref_fark ≤ +3.0; sapma ≤ 1e-6; bit-eşit 1; değişen oran ≥ 0.5; hücre oranları ± 0.001; kanca 3 | ✔ hepsi |
| "Görülmemiş kadar iyi" | En yüksek kâhin p50 27.93 (K0 s0) < 31.0 tavanı; ayakta kalanın tek modeli aynı karelerde 29–30 (hata-analizi §4) | bayrak değil |
| Beklentinin tersi | C2 karartma C1'den iyi (3/3, s0'daki ters yönün tekrarı); O_H01 s0 bandının (−4…+5) +1.17 üstü. İkisi de s0 tahlillerinde açıklandı ve önceden yazılmış dallar içinde (H09b GENEL). s1/s2 için ayrı bant yok (on_not) | İNCELE değil |

**Kırmızı bayrak: 0.** Geçersiz koşum: yok.

## 3. Teşhis — sonuç ne diyor?

**(a) H09: HİÇBİRİ (n = 3). KY s0'dakinden de uzak; asıl bulgu öncülün tekrarlanmaması.** KY'nin üç koşulundan ikisi tutuyor (R_p50 < 0.5, E_IR −3.66 ≤ −3.0)
ve 3/3 seed'de G_kar > 0. Ama ortalama G_kar 2.27, eşiğin 0.73 altında. s0 tahlilinin "n = 3 ortalaması etiketi KY'ye çevirebilir" uyarısı gerçekleşmedi, değer
eşikten uzaklaştı (2.76 → 2.27). Kapı tam karartmada aşağı akış için yine de anlamlı: kapı sabitlenince karartma ortalaması 3/3 seed'de düşüyor (GA95 [0.68, 3.85]),
IR karartma −4.59 / −5.05 / −3.07. Ama ön-kayıtlı "kısa yol" büyüklüğüne ulaşmıyor.

**R_p50 paydası (ön-kayıtlı uyarı, olduğu gibi uygulandı).** Payda H01 − H02 p50: +4.81 / −0.90 / −0.24. s1 ve s2'de H02 p50'de H01'in **üstünde**. Yani kartın
açıklamaya çalıştığı "paket −4.8" açığı yalnız s0'da var (H02 n = 3: Δ̄ p50 −1.21, p 0.57; tahlil-H02b). Ortalamaların oranı +0.012 / +1.221 = 0.010.
Pay (C1 − C0) üç seed'de işaret değiştiriyor (+1.08 / −0.35 / −0.69). Kapının girdi-bağımlılığını kaldırmak p50'yi tutarlı biçimde ne iyileştiriyor ne bozuyor.
**Duyarlılık (karar dışı):** oranların ortalaması 1.15 olurdu (s2'nin 2.85'i −0.24'lük paydadan; anlamsız). O tanımla G < 3 ve R ≥ 0.5 olur, AZ'nin 3/3 koşulu
(1/3) tutmaz, etiket "ETİKETSİZ" çıkar. Etiket ön-kayıtlı tanıma (ortalamaların oranı; betik 11:32 ve beklenti on_not 23:17, ikisi de koşumlardan önce) göre
HİÇBİRİ. **Hiçbir R tanımında KY ya da AZ çıkmıyor.** Makaleye taşınacak cümle etiketin adından çok bu: kapıyı çıkarım anında sabitlemek dilim kaybındaki
başarımı tutarlı biçimde değiştirmiyor.

**(b) Kâhin: KAPI YOLU KAPASİTELİ (kural tuttu), ama yorum dar.** Ortalama C3 20.78 ≥ ortalama H01 20.55 (fark +0.23; seed std 3.37). Kartın kâhin kuralında
3/3 koşulu yok, etiket kuraldan geliyor ve değiştirilmiyor. Okuma sınırları: (1) s1/s2'de C0 zaten H01'in üstünde ya da yanında (+0.90 / +0.24), C3'ün H01'i geçmesi
oradan geliyor. (2) Gerçek açığın olduğu tek seed'de (s0) C3 H01'in 3.49 altında kalıyor. (3) O = +1.45, s2'de 0.87 (< 1.0). (4) H09b (ii) GENEL: kâhin kazancı
kapısız H01'de de aynı büyüklükte. Bu yüzden kartın KAPASİTELİ cümlesinin ikinci yarısı ("sorun kapasite değil, yerel ayrımı öğreten sinyalin yokluğu") ancak
"kâhin üst sınırdır, kapıya özgü bir kapasite gösterilmedi" kapsamıyla yazılabilir. Önerim: makalede yalnız kâhin değerleri ve H01 kıyası, etiket adı olmadan.

**(c) H09b (i): AY (n = 3).** Ayakta kalanı temiz ortalamasına çekmek IR karartmayı −4.55 düşürüyor (3/3, GA95 [−8.09, −1.00]). Ölüyü bastırmamak −0.19 (GA sıfırı içeriyor;
s1/s2'de −0.01 / +0.05, pratikte sıfır). P_ayakta 1.07: C1'in kaybının tamamı ayakta kalan kolundan. Etkileşim I +0.51 (s0 +1.44 → s1/s2 ≈ 0). s0'daki "alt-toplamsal"
okuma zayıfladı, toplamsallık daha iyi bir özet. Güven çöküşü deseni tekrarlandı: C6 IR karartma FPPI 0.24 / 0.30 / 0.27 (C0 1.98 / 2.99 / 2.09), People AP
29.9 → 13.8, 36.6 → 13.7, 30.8 → 14.3; Car daha az (66.7 → 53.5, 66.5 → 58.4, 67.9 → 61.7). RGB karartmada aynı yön küçük ölçekte (Δ_ayakta −0.52, Δ_ölü −0.00;
oran kartta zaten hesaplanmıyor). Kapsam s0'daki gibi: gereklilik sınandı, yeterlilik (H09c) sınanmadı, yalnız tam karartma, tek kapı tasarımı.

**(d) H09b (ii): GENEL (n = 3).** Kapısız H01 kâhin-0 ile p50'de +6.17 kazanıyor (her seed ≥ 5.40), H02 +5.92. Özgüllük S −0.25, GA95 [−2.57, +2.07]. ÖZGÜ (O_H01 ≤ 2.0)
her seed'de açık ara dışlanıyor. p30'da da aynı (H01 +5.06, H02 +4.15). s0'daki alt küme yönü (H01 kazancı IR-düştü karelerde, +9.11 vs +4.71) tekrarlanmadı:
s1 +6.03 / +6.69, s2 +4.88 / +4.45. Yani s0'nun "tahminin tersi" sapması seed'e özgüydü.
**Tekrarlanmayan s0 okuması:** "aynı kâhin altında H01, H02'den +4.1 iyi, H02'nin açığı konum bilgisinden bağımsız" (tahlil-H09b §4c, §7). n = 3: K0 − C4
+4.14 / −0.69 / +0.96, ort. +1.47, GA sıfırı geniş biçimde içeriyor. Bu cümle s0'a özgü ve makaleye girmemeli. Aynı şekilde tahlil-H09 §4a'daki "açığın
≈ %70–78'i kapıyla birlikte eğitilmiş ağırlıklarda" yalnız s0'da tanımlı (öteki seed'lerde açık yok).

**(e) Geçerlilik notu (tahlil-H09b §4d) değişmedi.** Kayıp şeritler sıfır dolgulu ve temiz val'de tam-sıfır şerit yok. Kâhin maske bu protokolde girdiden kesin
türetilebilir. K0/C4 satırları makalede üst sınır olarak kalmalı (H11 dolgu duyarlılığı bu konuyu ayrıca ölçüyor).

## 4. Sonraki adım önerisi

1. H09 ve H09b kapanır. Kart değişikliği yok, H09c (AY yeterliliği) düşük öncelik olarak kalır (tezin taşıyıcı kolu değil).
2. **Taslak:** §5.4 "Neden" paragrafındaki s0 sayıları (−5.41 / −0.62, +6.61 / +7.27, "%22–29") n = 3 değerleriyle ya da "ilk tohumda" nitelemesiyle güncellenmeli.
   Öneri aşağıda "Taslak için". `[^h09]` ve `[^h09b]` dipnotları bu dosyaya (§1, §3) işaret etmeli.
3. **H06 yorumu (ONCELIK E.2, karar dışı):** AY ve GENEL artık n = 3. Kâhin-0 kıyas çıpası H01 + K0 n = 3 ortalaması **26.72** (s0 27.93 yerine). H06 ile H02'nin kâhin-0
   farkı kapılı eğitimin etkisi diye okunmaz. "K0 − C4 > 0 → kapının konumdan bağımsız bedeli" okuması n = 3'te desteklenmiyor, H06'nın SİNYALDEN BAĞIMSIZ ZARAR
   dalının gerekçesinden çıkarılmalı (dal yine H06'nın kendi I_kapı tanımıyla açık).
4. Başarısız denemeler tablosundaki H02 satırı: "paket −4.8" yalnız s0. n = 3'te H02 etkisiz (tahlil-H02b), ters değil. H09 satırı bu çerçeveyle yazılır (§5).

## 5. Öğrenilen (başarısız denemeler tablosu, H02/H09 satırı; s0 metninin yerine)

"Çıkarım anında kapının girdi-bağımlılığını kaldırmak dilim kaybındaki başarımı tutarlı biçimde değiştirmiyor (p50 Δ +0.01 ± 0.94, n = 3; ön-kayıtlı
etiket HİÇBİRİ). Tam karartmada ise kapı işe yarıyor. Kapı sabitlenince karartma ortalaması 3/3 seed'de düşüyor (G_kar 2.27), ama ön-kayıtlı 'kısa yol' eşiğinin
(3.0) altında. Tam karartmadaki işe yarayan eylem ölüyü bastırmak değil, ayakta kalanın genliğini yükseltmek: geri alınınca IR karartma −4.55, ölüyü
bastırmamak −0.19 (AY, n = 3). Kayıp yeri bilinip düşen modalite yerelde sıfırlanınca kapısız H01 +6.17, H02 +5.92 kazanıyor (GENEL, n = 3). Kâhin kazancı
kapılı eğitime özgü değil, üst sınırdır. s0'daki 'paket −4.8 açığı' ve 'aynı kâhinle H01 +4.1 iyi' okumaları diğer iki seed'de tekrarlanmadı."

## 6. Arıza tablosu önerisi

Yok. Aşama 1 ve 2 GEÇTİ, aşama 3 kuralları ve tüm tavanlar tuttu, geçersiz koşum yok. Günlüğe tur satırı eklendi.

## Taslak için

`taslak/ham-taslak.md` §5.4 "Neden" paragrafının sonundaki **"n = 3 tekrarı [BEKLİYOR: H09-n3]."** yerine:

> Üç tohumda iki tanı okuması da tekrarlandı: ayakta kalanın ağırlığı temiz ortalamasına çekilince IR karartma ortalama −4.55 düşüyor, ölününki çekilince −0.19 (ilki üç tohumda da büyük). Kâhin konum bilgisi kapısız H01'e +6.17, H02'ye +5.92 kazandırıyor (fark −0.25, %95 GA [−2.57, +2.07]).[^h09n3] Buna karşılık ilk tohumdaki paket açığı öteki iki tohumda yok (H01 − H02 p50: +4.81, −0.90, −0.24). Kapıyı çıkarım anında sabitlemek p50'yi ortalamada değiştirmiyor (+0.01), dolayısıyla "kapı kısa yol öğrendi" açıklaması desteklenmedi.[^h09n3]

Dipnot önerisi: `[^h09n3]: results/tahlil-H09-n3.md §1, §3 (n = 3; etiketler H09 HİÇBİRİ, H09b AY / GENEL).`
Aynı paragrafta tutarlılık için (şefin kararı): "(tek tohum, tanısal)" → "(önce tek tohumda, sonra üç tohumda)". "−5.41 … −0.62" ve "p50 +6.61; H02 +7.27" s0 değerleri; yukarıdaki cümle n = 3 değerlerini verdiği için ya bırakılıp "ilk tohumda" eklenir ya da çıkarılır. "%22–29" cümlesine "ilk tohumda" nitelemesi eklenmeli (öteki tohumlarda açık yok).
