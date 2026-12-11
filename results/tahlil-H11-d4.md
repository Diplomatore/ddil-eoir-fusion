# Tahlil — H11 dalga 4 (dolgu duyarlılığı, CFT: taban, H04 Kol A `cft_ft20_md`, Kol B `cft_ft20`; s0–s2)

*deney-tahlilci · 2026-12-09 · Mod 2 (tur tahlili, analiz kartı) · yalnız CPU*

**Girdiler:** `hypotheses/H11.md` (kart üstü, ön-kayıt kopyası `results/analysis/H11.onkayit-kopya.md`), `results/tahlil-H11-d2.md` (yöntem ve emsal), `hypotheses/BUDAMA.md` §2,
`results/beklenti-k4-h11-d4-v2-asama2.md` (01:21 DURDU), `WORKLOG.md` (01:21 satırı), `results/analysis/h11_padding.json` (şef, `ozet --dalga 4`, 02:20:10).
**Bu tahlilde üretilen (karar dışı, CPU):** `results/analysis/h11_d4_teshis.json` (`scripts/analysis/h11_d4_teshis.py`: tavan (a) preds testi 18 hücre, CPU↔GTX↔L4 cihaz testi,
CFT ölçeğinde bayt/sızıntı/basamak, CFT aktivasyonu), `results/analysis/h11_cift_bootstrap_kolA_kolB.json` (`scripts/analysis/h11_cift_bootstrap.py kolA kolB`).

**Koşumlar (yerel GTX 1650, val 420, `bozulma_seed` 0, hepsi rc 0):** sıfır referansları k4-h11-d4-v2 aşama 2 (`20261209-0052…0118_h11_{cft,kolA,kolB}_ref_s*`, 9), ek dolgular
k4-h11-d4-v3 aşama 3 (`20261209-0121…0211_h11_{cft,kolA,kolB}_s*`, 9/9). Ağırlıklar: CFT taban `best.pt` (k3-cft-v2), Kol A / Kol B `last.pt` (H04 karar ağırlığı); ref ↔ ek koşum
ağırlık yolu 9/9 aynı (`eval_ozet.json`). İlk d4 kuyruğu (23:09, uv Python) değerlendirme üretmeden öldürüldü, hiçbir sayı ondan alınmadı.

**Brifing düzeltmesi:** CFT girdisi COCO ortalama/sapma normalizasyonu **almıyor**. `CftUyarlayici.girdi` YOLO kolu gibi yalnız `/255` yapıyor (`scripts/rakip_degerlendir.py`).
Mimari farkları şunlar: COCO ön-eğitimli yolov5l omurgası (iki akış), akışlar arası **küresel** öz-dikkat füzyonu (GPT, P3/P4/P5'te), Focus ilk katmanı, INTER_AREA küçültme (h 480, 23 karede 448).

---

## 1. Ölçüm okuması (paket_f = ort(p30_f, p50_f), mAP50; D_f = paket_f − paket_0; n = seed)

| model | n | temiz | paket_0 | D_G ort ± sd [min, max] | D_S ort ± sd [min, max] | FPPI p50 0 / G / S |
|---|---|---|---|---|---|---|
| CFT taban (sıfır görmedi) | 3 | 41.70 | 21.57 | **+4.68 ± 1.39** [+3.18, +5.93] | **+6.73 ± 1.53** [+5.21, +8.27] | 2.95 / 2.83 / 2.63 |
| Kol B `cft_ft20` (sıfır görmedi) | 3 | 39.34 | 21.59 | **+4.21 ± 1.40** [+2.99, +5.74] | **+6.25 ± 1.63** [+4.59, +7.84] | 2.71 / 2.69 / 2.43 |
| Kol A `cft_ft20_md` (tam-kare sıfır dropout) | 3 | 40.45 | 26.32 | +1.97 ± 0.83 [+1.15, +2.80] | +3.79 ± 0.37 [+3.56, +4.21] | 2.30 / 2.39 / 2.13 |
| *karşılaştırma (d2): YOLO taban dual* | 3 | 32.67 | 15.98 | +4.36 ± 0.98 | +8.46 ± 0.79 | 1.35 / 1.60 / 1.79 |
| *karşılaştırma (d2): H01* | 3 | 35.03 | 21.63 | +2.15 ± 0.32 | +5.76 ± 1.17 | 1.46 / 1.35 / 1.63 |

- **9/9 CFT model-seed'inde D_G > 0 ve D_S > 0, sıra her birinde sıfır < gri < önceki satır.** d2 ile birlikte: GF hariç **23 model-seed'in 22'si** (tek istisna H05, n = 1).
- Sıfırı (tam kare) eğitimde gören kol dolguya daha az duyarlı, iki mimaride aynı oranda: D_f(dropout'lu) / D_f(dropout'suz) gri **0.47** (CFT, Kol A / Kol B) ve 0.49 (YOLO, H01 / dual), önceki satır 0.61 ve 0.68.
- CFT'de önceki-satır dolgusu FPPI'yi **düşürüyor** (2.95 → 2.63). YOLO dual'de artırıyordu (1.35 → 1.79). Kartın "önceki-satırda FPPI artışı" beklentisi CFT'de tutmadı (betimleyici, bant yok).
- Kart bantları CFT tabanı ve Kol B için tanımlı değil ("taban dual, RGB-only, IR-only: D_G −3…+3, D_S −4…+3"). Aynı öncülle okunursa ikisi de üstünde. Öncül d2'de zaten yanlışlanmıştı.

## 2. Kırmızı bayrak taraması

| tavan | bulgu | durum |
|---|---|---|
| (a) sıfır ref ↔ kendi `metrics.json` ≤ 0.01 | 18 hücrenin **10'unda** aşım, en büyük kolA s1 p50 +0.134, cft s2 p50 +0.101, kolA s0 p30 +0.100 (YOLO'da ≤ 0.050) | **Tetiklendi → teşhisle KAPANDI** (§2a) |
| (b) bayt-aynılık | `h11_bayt_s0` fark 0, `--oztest` geçti (bozulma.py değişmedi). CFT ölçeğinde bağımsız denetim §3 T1 | temiz |
| (c) eşleme | 9 model × 1.680 kare, `esleme_ihlal` 0, `tp_tutarsiz` 0 | temiz |
| (d) tutma > 0.95 ya da p50 > temiz + 1 | en yüksek p50 tutması 0.71 (kolA s2 satır 29.15 / 41.05) | temiz |
| (e) D_f(H05) − D_f(H01) > +2 | H05 çifti d4'te yok | uygulanmaz |
| (f) D_f(dual) > +5 | **Betik (f)'yi yalnız YOLO `dual_s*` için hesaplıyor.** `h11_padding.json`'daki (f) satırları d2'den taşınan 4 dual hücresi, CFT hücresi yok. Kartın metni "dual", gerekçesi "eğitimde dolgu görmemiş model". Gerekçeyle (muhafazakâr) okununca CFT taban s0 G +5.93 / S +6.71, s1 S +8.27, s2 S +5.21 ve Kol B s0 G +5.74 / S +7.84, s1 S +6.34 → **7 hücre** | **Tetiklendi sayıldı → teşhisle KAPANDI** (§3) |

### 2a. Tavan (a) teşhisi (d2 preds testi, 18 hücrenin hepsi; eşik altı 8 hücre kontrol)

| ölçüt (Colab L4 ↔ yerel GTX 1650, aynı ağırlık, aynı senaryo) | 10 ihlalli hücre | 8 kontrol hücresi (\|fark\| ≤ 0.01) |
|---|---|---|
| kutu > 0.1 sayı farkı | 0–5 | 0–3 |
| kutu > 0.25 sayı farkı | 1–3 | 0–4 |
| > 0.25 kutuların birebir (yuvarlanmış konum) ortak oranı | %93.7–95.4 | %93.3–95.9 |
| ortak kutuda ortalama skor farkı | 0.00014–0.00021 | 0.00015–0.00022 |
| ortak kutuda maks. skor farkı | 0.0053–0.0159 | 0.0047–0.0148 |

İhlalli hücreler kontrol hücreleriyle **aynı profilde**. mAP farkının büyüklüğü ortalama skor farkıyla ilişkili değil: en büyük iki ihlal (cft s2, kolA s1) 0.00021 / 0.00019, kontrol kolB s2 0.00022.
Skor farkları YOLO'dakinin (maks. ≤ 0.0016) ≈ 5–10 katı. 206 M parametre ve küresel dikkat, eşik-yakını kutu sıralamasını daha çok oynatıyor.
**Cihaz testi (yeni, ölçülebilir):** üç ihlalli hücrede (cft s2 p50, kolA s1 p50, kolB s2 p50) ilk 20 val karesi CPU-FP32'de yeniden çıkarıldı.
**CPU ↔ GTX 1650: 3/3 hücrede bit-eşit** (4 ondalıkta skor farkı 0, > 0.25 kutular %100 ortak). CPU ↔ L4: maks. skor farkı 0.0018–0.0061, > 0.25 ortaklık %89–100.
Yerel referans tam FP32 hesabı yeniden üretiyor. Sapan taraf L4. Olası neden (doğrulanmadı): PyTorch'un Ampere/Ada GPU'larda cuDNN konvolüsyonlarında varsayılan TF32 kullanması. GTX 1650'de (Turing) TF32 yok.
**Etkisi:** özet R/D'yi yerel sıfır referansından hesaplıyor (d2'de kodla doğrulandı). Colab değerleri kullanılsaydı Δ̄_0(Kol A | Kol B) ±0.036 kayardı, R_G 0.522–0.530, R_S 0.474–0.482 olurdu. Etiket eşiklerine uzaklık ≥ 0.07. **Eşik 0.01 gevşetilmedi.**
*Not:* d2 tahlilinin önerisi (preds prosedürünü koşumdan önce beklentiye yazmak) d4 beklentisine işlenmemiş. Kuyruk üçüncü kez aynı nedenle durdu. Sonraki dalgalarda cihaz testi de beklentiye yazılmalı.

## 3. Tavan (f) teşhisi (CFT): uygulama hatası mı, gerçek etki mi?

| test | ölçüm (CFT girdi ölçeği; aktivasyon 60 val karesi, p50, s0) | sonuç |
|---|---|---|
| **T1 bağımsız bayt denetimi** (CFT `boyutla`: INTER_AREA, `int()`; h 480 × 397, 448 × 23) | 420 × {p30, p50} × {sıfır, gri, satır}: şerit dışı fark 0, öteki modalite farkı 0, sıfır ≠ 0 kare 0, gri ≠ 128 kare 0, satır kaynağı uyuşmazlığı 0 | dolgu yalnız kayıp şeritte |
| **T2 sızıntı** | satır dolgusunda kayıp satırın özgün içeriğine birebir eşit satır oranı **0.000** (p30, p50) | özgün içerik yok |
| **T3′ yerleşik plasebo** (tek-modalite CFT yok; yerine: **düşmeyen** akışın füzyon-öncesi P3 çıktısı üç dolguda) | maks. \|fark\| **0.0** (CFT taban, Kol A, Kol B; 60 × 2 karşılaştırma) | dolgu yalnız düşen akışa giriyor. Sağlam modalitedeki değişim füzyondan sonra başlıyor |
| **T4 ek senaryo devrede** | gri ≠ satır her hücrede. Aynı kodla Kol A'nın D_f'si Kol B'nin yarısı | ek senaryo temiz görüntü değil |
| **T5 sınır basamağı** (girdi, düşen modalite) | ortalama \|satır farkı\|: **sıfır 102.8–104.0**, gri 48.5–48.6, satır 7.4–8.2, doğal ardışık 3.8–4.0 | sıfır doğal kenarın ≈ **26 katı** (YOLO ölçeğinde ≈ 25). Sıra D_f sırasıyla aynı |
| **T6 ilk-katman dağılım-dışılığı** (Focus çıktısı, kayıp şerit, temize göre ort. \|z\|) | CFT taban temiz 0.63 · **sıfır 1.58** · gri 0.44 · satır 0.60. Kol B 0.61 / **1.50** / 0.43 / 0.57. Kol A 0.61 / **1.53** / 0.42 / 0.58 | Üç modelde de yalnız sıfır dağılım dışı (\|z\| ≈ 2.5 × temiz; YOLO dual'de ≈ 2 ×). Gri düşük aktivasyonlu düz bölge, satır temiz düzeyinde. İnce ayar (Kol A dahil) ilk katmanı değiştirmemiş |
| **T7 sağlam satırlara bulaşma** (‖F_f − F_temiz‖ / ‖F_temiz‖, sağlam satırlar) | CFT taban füzyon P3 / P5: **sıfır 0.41 / 0.67**, gri 0.39 / 0.47, satır 0.15 / 0.28. Neck P3 / P5: **0.91 / 0.89**, 0.78 / 0.68, 0.41 / 0.41. Kol B füzyon P5 0.70 / 0.51 / 0.29, neck P3 0.89 / 0.79 / 0.43, neck P5 0.85 / 0.69 / 0.43. Kol A füzyon P5 0.66 / 0.52 / 0.33, neck P3 **0.80** / 0.79 / 0.42, neck P5 **0.78** / 0.70 / 0.39 | Füzyon P5 ve neck'te üç modelde de sıra sıfır > gri > satır (D_f sırasıyla aynı). Füzyon P3'te sıfır ≈ gri (0.38–0.44). Ayrışma derin katmanlarda. Kol A'da sıfır bulaşması Kol B'den küçük (neck 0.80 / 0.78 ↔ 0.89 / 0.85; YOLO'da H01 0.82 ↔ dual 0.91). Sıra H05'teki gibi tersine dönmüyor. Kol A sıfırı tam kare gördü, şerit olarak görmedi. *Gizlenmeyen istisna:* IR akışının füzyon-öncesi P3'ünde sağlam satırları en çok gri bozuyor (1.32–1.48 ↔ sıfır 1.04–1.17) |
| **T8 nerede kazanılıyor** (p50, iki düşen modalite birlikte, seed ort., `h11_padding.json` betim) | CFT taban kayıp-şerit duyarlılığı sıfır 0.254 → satır 0.334 (+0.080), sağlam 0.459 → 0.538 (+0.079). Kol B +0.088 / +0.094. YOLO dual (aynı tanım) +0.092 / **+0.205** | CFT'de kazanç kayıp ve sağlam şeritlere **eşit** bölünüyor. YOLO'da sağlam şerit iki kat ağır basıyordu. Sızıntı kayıp şeridi düzeltirdi, sağlamı değil |

**Karar: KIRMIZI BAYRAK (f) (CFT okuması) KAPANDI. Teşhisle kapandı, eşik +5 gevşetilmedi.**
Uygulama hatası yolları (şerit dışı/öteki modalite yazımı, özgün içerik sızıntısı, ek senaryonun devreye girmemesi, ref/ek ağırlık karışması) T1–T4 ve ağırlık yolu denetimiyle dışlandı.
Büyük D_f'nin nedeni YOLO'daki ile aynı: sıfır şerit, sıfırı görmemiş ilk katmanda dağılım dışı (T6), sınırlarda ≈ 26 kat basamak (T5), bozulma sağlam bölgelere taşınıyor (T7).
Fark taşıma yolunda. YOLO dual dört kanallı erken füzyon, sıfır şerit ilk konvolüsyonda iki modaliteye birden giriyor. CFT'de düşmeyen modalitenin akışı füzyona kadar bit-aynı (T3′). Bozulma önce düşen akışın kendi sağlam satırlarına (alıcı alan), sonra füzyon katmanlarından itibaren ortak özniteliklere geçiyor. Bunun GPT'nin küresel dikkatinden mi, füzyon sonrası konvolüsyonlardan mı geldiği ayrıca ölçülmedi.
Kalan sınır: T6–T7 60 karede, s0'da ölçüldü. Karar dışı, mekanizma kanıtı.

## 4. Etiket: Kol A | Kol B (ikincil, n = 3, seed-eşli; kart "Karar kuralı" AYNEN, betik `etiket_kart`)

(a) ve (f) teşhisle kapandığı için `h11_padding.json`'daki "KIRMIZI BAYRAK — etiket yok" yazısı yerine kart etiketi geçerli (d1/d2 emsali).

| seed | Δ_0 | Δ_G | Δ_S | R_G | R_S |
|---|---|---|---|---|---|
| 0 | +5.19 | +1.41 | +0.94 | 0.271 | 0.182 |
| 1 | +5.11 | +4.01 | +2.98 | 0.785 | 0.583 |
| 2 | +3.88 | +2.05 | +2.86 | 0.527 | 0.736 |
| **seed-eşli ort.** | **+4.73** | **+2.49** | **+2.26** | **R̄_G 0.526** | **R̄_S 0.478** |

- KORUNDU (iki dolguda R ≥ 0.6 ve Δ ≥ 2.15 ve 3/3 seed Δ > 0): R koşulu **hayır** (0.526, 0.478). Δ koşulu sınırda sağlanıyor (2.49, 2.26). 3/3 seed pozitif (en küçük s0 satır +0.94).
- ÇÖKTÜ (iki dolguda R < 0.3): **hayır.** → **ARA.** Alt not yok. Eşiğe < 0.05 yakın değer yok (0.6'ya 0.074 / 0.122, 0.3'e 0.226 / 0.178).
- **Seed heterojenliği (not):** s0'da iki dolguda da seed-düzeyi R < 0.3 (0.27 / 0.18). Kural seed-eşli ortalamaların oranıyla tanımlı, etiket bundan etkilenmez. n = 3'te seed başına okumaya güvenilmez.
- Bant R_f 0.3…1.1 → **içinde** (iki dolgu).
- **Karar dışı blok-bootstrap** (10 sahne bloğu, 2.000, rng 0, aynı blok örneği üç seed'e, preds düzeyi): nokta Δ_0 +4.68 · Δ_G +2.36 · Δ_S +2.30 · R_G 0.505 · R_S 0.491.
  GA95: Δ_0 [+2.16, +7.60] · Δ_G [+0.92, +4.11] · Δ_S [+0.64, +6.05] · R_G [0.20, 0.88] · R_S [0.18, 1.14]. **Etiket olasılığı: ARA 0.82 · KORUNDU 0.15 · ÇÖKTÜ 0.04.**
  P(R_G ≥ 0.6) 0.25, P(R_S ≥ 0.6) 0.30, P(R_S < 0.3) 0.19. ARA sahne örneklemesine sağlam. GA'lar H01 | dual'den geniş (CFT'nin seed ve sahne varyansı daha büyük).
- Kart dalı (H01 | dual satırı Kol A | Kol B'ye de uygulanır): paket satırına dipnot. ÇÖKTÜ olmadığı için H04'ün DDIL genellik iddiası paket ayağını korur. Paket Δ'sı gerçekçi dolgularla da raporlanır: +2.5 / +2.3 (sıfırda +4.7).

### Mekanizma: Kol A'nın üstünlüğü hangi şeritte kalıyor? (p50, A − B duyarlılık farkı, seed ort.; d2 §5 ile aynı tanım)

| dolgu | CFT kayıp | CFT sağlam | YOLO (H01 − dual) kayıp | YOLO sağlam |
|---|---|---|---|---|
| sıfır | +0.107 | +0.043 | +0.111 | +0.108 |
| gri | +0.060 | +0.025 | +0.060 | +0.021 |
| satır | +0.033 | +0.009 | +0.036 | +0.013 |

**Kayıp-şerit üstünlüğü iki mimaride sayısal olarak neredeyse aynı** (0.11 → 0.06 → 0.035). Sağlam-şerit üstünlüğü gerçekçi dolguda ikisinde de ≈ 0'a iniyor.
Fark sıfır dolguda: YOLO'da dropout sıfırın sağlam bölgelere bulaşmasına karşı büyük bir bağışıklık da veriyor (+0.108). CFT'de bu pay küçük (+0.043).
Okuma (karar dışı): dolgudan bağımsız, gerçekçi gizlemede kalan kazanç kayıp şeritte öteki modaliteye yaslanma ve iki mimaride aynı büyüklükte. Sıfıra özgü pay mimariye bağlı.

## 5. İki mimari birlikte: "kazancın ~yarısı gerçekçi dolguda korunur"

| çift (n = 3) | Δ_0 | Δ_G | Δ_S | R_G | R_S | seed Δ_f > 0 | etiket | P(ARA) bootstrap |
|---|---|---|---|---|---|---|---|---|
| H01 \| dual (YOLOv8n) | +5.65 | +3.43 | +2.94 | 0.608 | 0.522 | 6/6 | ARA | 0.88 |
| Kol A \| Kol B (CFT) | +4.73 | +2.49 | +2.26 | 0.526 | 0.478 | 6/6 | ARA | 0.82 |

- **Cümle n = 3'te iki mimaride duruyor:** modalite-dropout'un sıfır dolgulu paket kazancının **%48–61'i** gerçekçi gizlemede korunuyor (dört R'nin aralığı, ortalaması 0.53). 12/12 seed-dolgu hücresinde kazanç pozitif. Sıralama hiçbir hücrede dönmüyor.
- "Yarısı" ifadesi dört R'nin hepsini kapsıyor ama sahne-bootstrap GA'ları geniş (R 0.15–1.14). Yazımda "yaklaşık yarısı (%48–61, üç tohum, iki mimari)" biçimi, aralıkla birlikte.
- **Dolgu görmemiş tabanlar için D_f:** YOLO dual +4.36 / +8.46, CFT taban +4.68 / +6.73, Kol B +4.21 / +6.25. Sıfır dolgu, sıfır görmemiş füzyon modelinin paket skorunu iki mimaride de ortalama **4–8 mAP50** düşük gösteriyor (üç taban × üç seed, 9/9 pozitif; seed aralığı +3.0 … +9.3).
- GF karşılaştırması (betimleyici, mimari/kapasite asimetrisi: GF uzmanları YOLOv8n): CFT taban − GF sıfır −4.25 → gri −1.00 → satır **+0.91**. Kol B −4.23 → −1.45 → +0.45. Kol A +0.50 → +1.04 → +2.71.
  "Sıfır dolgu GF'yi kayırır" deseni CFT'de de var. Dropout'suz CFT, GF'nin gerisinden önceki-satırda öne geçiyor.

## 6. BUDAMA §2 geri dönüş koşulu (H05 s1/s2): KESİN DURUM — **TETİKLENDİ** (şefin okuması doğru)

- Koşulun metni: "H11 d2/d4, 'dolgu biçimi sonucu çeviriyor' cümlesini **3 seed'li** bir çiftte vermezse H05 s1/s2 yeniden açılmalı. Örnek: H01 | dual ya da Kol A | Kol B için iki dolguda R_f < 0.6, ya da H01'in sıfır ↔ gerçekçi farkı 3 seed'de işaret tutarsız."
- **Ana hüküm:** d2 ve d4'teki iki n = 3 çiftin ikisinde de çevirme yok (Δ_f 12/12 hücrede sıfırdaki işaretle aynı). Koşul metnindeki başka bir n = 3 çift yok (H06 | H05 koşulmadı, DAMSDet ekleri koşulun metninde değil). → **sağlandı.**
- **Örnek ölçüt 1** ("iki dolguda R_f < 0.6"): H01 | dual'de sağlanmıyordu (R_G 0.608). **Kol A | Kol B'de birebir sağlanıyor** (0.526, 0.478, Colab ref'iyle de < 0.6). d2 tahlilindeki "örnek ölçüt sağlanmıyor" ifadesi yalnız d2 ayağı için doğruydu.
- Örnek ölçüt 2 (H01 işaret tutarsızlığı): sağlanmıyor (d2).
- **Sonuç: tetiklendi, hem ana hükümle hem örnek ölçütle.** BUDAMA'ya göre koşul kendiliğinden işlemez. Önceden yazılmış dal: H05 s1/s2 (≈ 1.9 L4-sa, H07'den sonra). Şef uygular, kullanıcıya bildirir.
- **Düzeltme / ek (şefin okumasına):** H05 s1/s2 tek başına yetmez. İddiayı yalnız **H11 dalga 3** (H05 s1/s2 sıfır ref + ek dolgu, yerel ≈ 15 dk) kapatır, kart etiketi H05 | H01 n = 3 ancak o zaman çıkar. H02 s1/s2 ağırlıkları zaten yerelde (k4-h02b). Dalga 3'e eklenirse H02 | H01 betimleyici satırı da n = 3 olur (≈ +15 dk, 0 L4).
  Beklenti: s0 bootstrap'ı P(R_G < 0.3) 0.998, P(R_S < 0.3) 0.980 veriyor. s1/s2'nin ÇÖKTÜ'yü tekrarlaması olası ama önceden bilinmiyor. Sonuç ne çıkarsa çıksın taslakta H05 cümlesi ona göre yazılır.

## 7. Sonraki adımlar ve bütçe görüşü
- **H05 s1/s2 + H11 dalga 3 (H05 s1/s2, H02 s1/s2):** §6. Beklentiye koşumdan önce yazılmalı: tavan (a) preds + cihaz testi prosedürü, tavan (f) okuması (kart "dual", gerekçe "dolgu görmemiş", hangi modellerin kapsandığı açıkça).
- **Betik notu (öneri, kural değişikliği değil):** `h11_padding.py` tavan (f)'yi model adı `dual` ile sınırlıyor. CFT tabanı ve Kol B kapsam dışı kalıyor. Kart metnine sadık. Ama tahlilde muhafazakâr okuma gerekiyor. Rapor alanına "(f)-gerekçe: dolgu görmemiş tüm modeller" betimleyici listesi eklenebilir.
- **K5:** finalist H01 ya da Kol A ise test paket satırı üç dolguyla. Dipnot: "sıfır dolgu en sert, gerçekçi dolguda tüm skorlar yükselir (iki mimari)".
- Analiz kartı, 0 L4. Durma sayacına ve Holm ailesine girmez.

## 8. Öğrenilen (başarısız denemeler / bulgular tablosu)
"Sıfır dolgulu paket kaybı, sıfırı eğitimde görmemiş füzyon modellerinin skorunu iki mimaride de ortalama 4–8 mAP50 düşük gösteriyor (YOLOv8n ve CFT, üçer tohum, 9/9 pozitif). Neden aynı: sıfır şeridin dağılım-dışı kenarı sağlam bölgelere taşınıyor. CFT'de sağlam modaliteye geçiş füzyon katmanında başlıyor.
Modalite-dropout'un paket kazancının %48–61'i gerçekçi gizlemede korunuyor (iki çift, ARA). Hiçbir tohumda sıralama dönmüyor. Kalan kazanç kayıp şeritte öteki modaliteye yaslanma ve iki mimaride aynı büyüklükte."

## 9. Arıza tablosu (günlüğe eklendi)
1. 01:21 k4-h11-d4-v2 tavan (a) 10/18 hücre (≤ 0.134). Preds testi kontrol hücreleriyle aynı profil. Cihaz testi: CPU-FP32 = GTX 1650 bit-eşit, sapan L4. Geçersiz koşum yok.
2. Tavan (f) (gerekçeyle okununca) 7 CFT/Kol B hücresi. T1–T8: uygulama hatası yok, gerçek etki. Geçersiz koşum yok.

## 10. Tekrar üretim
```
PY=env/.venv/Scripts/python.exe   # PYTHONUTF8=1 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=""
$PY scripts/analysis/h11_padding.py ozet --dalga 4                                          # → results/analysis/h11_padding.json
$PY -W ignore scripts/analysis/h11_d4_teshis.py . results/analysis/h11_d4_teshis.json 60 20   # (a) preds + cihaz, T1/T2/T5, T3′/T6/T7 (~25 dk CPU)
$PY scripts/analysis/h11_cift_bootstrap.py . kolA kolB 0,1,2 results/analysis/h11_cift_bootstrap_kolA_kolB.json
```

---

## Taslak için (öneri; `taslak/ham-taslak.md`'ye DOKUNULMADI)

**1. §5.5 satır 278, `[BEKLİYOR: H11-d4]` yerine:**
> CFT'de (Kol A | Kol B, üç tohum) desen aynı: dropout kazancı sıfır dolguda +4.73, gri +2.49, önceki satırda +2.26 (koruma %53 / %48; ön-kayıtlı etiket ARA; altı tohum-dolgu hücresinin hepsinde pozitif).[^h11d4] İki mimaride de modalite-dropout'un paket kazancının yaklaşık yarısı (%48–61) gerçekçi gizlemede korunuyor ve sıralama hiçbir tohumda dönmüyor.

**2. Tablo 6'ya üç satır** (taban dual satırının altına):
> | CFT taban (sıfır görmedi) | 3 | 21.57 | +4.68 ± 1.39 | +6.73 ± 1.53 |
> | CFT Kol B (ince ayar, dropout yok) | 3 | 21.59 | +4.21 ± 1.40 | +6.25 ± 1.63 |
> | CFT Kol A (ince ayar + dropout) | 3 | 26.32 | +1.97 ± 0.83 | +3.79 ± 0.37 |

ve Tablo 6'nın altındaki paragrafın ilk cümlesi yerine: "Ölçülen 23 model-tohum çiftinin (GF hariç) 22'sinde, iki mimaride, gerçekçi dolgu skoru yükseltiyor ve sıra sıfır < gri < önceki satır."
Teşhis cümlesine ek: "Aynı teşhis CFT'de de uygulama hatası bulmadı. Sıfır şerit ilk katmanda dağılım dışı (|z| 1.58, temiz 0.63). CFT'de sağlam modalitenin akışı füzyona kadar bit-aynı kalıyor, bozulma füzyon katmanlarından itibaren ortak özniteliklere geçiyor."[^h11d4]

**3. Tablo 7'ye iki satır:**
> | Kol A − Kol B (CFT) | +4.73 | +2.49 | +2.26 |
> | ↳ koruma oranı R | — | 0.526 | 0.478 |

Tablo 7 altındaki paragrafa ek: "Gerçekçi dolguda kalan kayıp-şerit üstünlüğü iki mimaride neredeyse aynı (duyarlılık farkı gri +0.060 / +0.060, önceki satır +0.036 / +0.033). Sıfıra özgü pay mimariye bağlı."

**4. Satır 383 (başarısız/koşulmayan denemeler tablosu, H05 s1/s2 satırı), `[BEKLİYOR: H11-d4]` yerine:**
> BUDAMA'nın geri dönüş koşulu tetiklendi: H11'in iki üç tohumlu çiftinde de (YOLOv8n ve CFT) sıralama dönmedi, CFT çiftinde iki dolguda da R < 0.6. H05 s1/s2 [şef/kullanıcı kararıyla açıldı → sonuç BEKLİYOR: H11-d3]

**5. Dipnot önerisi:** `[^h11d4]: results/tahlil-H11-d4.md; results/analysis/h11_padding.json (dalga 4), h11_d4_teshis.json, h11_cift_bootstrap_kolA_kolB.json.`
**6. Özet/Giriş için (≥ 3 tohum, iki mimari; ONCELIK K.1'e uygun):** "Sıfır dolgulu paket kaybı simülasyonu, iki farklı füzyon mimarisinde kayıp etkisini ortalama 4–8 mAP50 abartıyor. Modalite-dropout'un kısmi kayıptaki kazancının ise yalnız yaklaşık yarısı gerçekçi gizlemede kalıyor."
