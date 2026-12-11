# Tur Tahlili — K4 · Kart H04 (CFT'ye modalite-dropout ince ayarı, genellik testi; Kol A `cft_ft20_md` / Kol B `cft_ft20`)

*deney-tahlilci · 2026-12-08 · Mod 2 (K4c). Split: sahne/val (420 kare, 10 blok). **Test kümesine bakılmadı.** Koşum başlatılmadı.
Yerelde yalnız CPU analizi yapıldı (metrics.json + preds düzeyi). GPU değerlendirmesi yapılmadı.*

Girdiler: `hypotheses/H04.md` (ön-kayıt), `queues/k4-h04.beklenti.json` (MDE_DDIL^CFT = 1.30), `results/beklenti-k4-h04-asama{1,2,3}.md` ve
`results/beklenti-ozel-k4-h04-asama{1,2,3}.md` (hepsi GEÇTİ), `results/gec_fuzyon_tabani.json`, `hypotheses/ONCELIK.md` §2/§7, `results/tahlil-tur1.md` (H01).
Koşumlar (karar): Kol A = `20261207-220321_cft_ft20_md_s0`, `20261208-000219_cft_ft20_md_s1`, `20261208-020110_cft_ft20_md_s2`;
Kol B (karar ebeveyni) = `20261207-230312_cft_ft20_s0`, `20261208-010208_cft_ft20_s1`, `20261208-030047_cft_ft20_s2`;
CFT taban (tanı referansı, k3-cft-v2) = `20261207-081613_cft_s0`, `20261207-124014_cft_s1`, `20261207-170535_cft_s2`.
Duman koşumları (`20261207-215854_cft_ft20_md_duman_s0`, `20261207-220130_cft_ft20_duman_s0`) karara girmez.
Entegrasyon: `k4-h04_sonuc.zip` ve `k3-cft-v2_sonuc.zip` `results/colab/` altına açıldı. 9 koşum klasörü ve kuyruk damgaları `runs/` altına kopyalandı
(önceden yoktular, üzerine yazma olmadı). Kapı raporları `results/` altına kopyalandı.

## 0. Özet kutusu

| | |
|---|---|
| **Karar (öneri)** | **TUT.** Kartın TUT koşullarının yedisi de sağlandı, öldürme kurallarının (i)–(iv) hiçbiri tetiklenmedi, tavan (a)–(f) aşılmadı |
| Ana metrik | `val_map50_ddil_ort` Kol A 28.57 ± 0.98 (n=3) ← Kol B 20.69 ± 1.03. **Δ̄(A−B) = +7.88**, seed Δ = +6.69 / +8.99 / +7.97, eşli t p = **0.0071**. MDE_DDIL^CFT = 1.30 (Δ̄ = 6.1 × MDE) |
| Blok | **10/10** blokta seed-ortalamalı Δ_blok(DDIL) > 0 (en küçük B10 +0.9). Blok-bootstrap (1.000, rng 0) %95 GA **[+5.90, +13.86]** |
| Korkuluklar | mPC **+4.45** (p 0.024), temiz **+1.11** (p 0.51; Kol A − CFT taban −1.26, p 0.31), karartma +11.07, paket +4.69 |
| GF etiketi | **GF-EŞİT**: δ(DDIL, preds) = Kol A − GF(∪+NMS) = **+0.97** (seed +2.33 / −0.53 / +1.09; blok 7/10; GA [−3.31, +5.71]). Kapasite çok farklı (CFT 206 M COCO ön-eğitimli, GF iki YOLOv8n 6.0 M sıfırdan), §4 |
| c_kar | **0.567** (s0 0.435 / s1 0.647 / s2 0.611), H01 0.676. Kartın aralığında (0.25…0.70). DDIL etkisi H01'in %87'si |
| Mekanizma | CFT RGB'ye yaslanıyor (RGB karartma tutma 0.23), YOLOv8n IR'ye. Dropout kazancı iki mimaride de **baskın modalitenin kaybında** en büyük (CFT RGB karartma +15.7, tutma 0.25 → 0.64) |
| İnce ayar tanısı | Kol B − CFT taban: DDIL −0.64 (p 0.47), temiz **−2.37** (s1 −4.68; %79'u Truck). Geçerlilik (≥ −3.0) sağlandı. H04b gerekmez |
| Kırmızı bayrak | 4 bayrak açıldı, **TUT'u engelleyen 0**: (1) temiz Δ̄(A−B) beklenti üstü ve tek-seed (e) okumasında s1 +3.17 > 3 (kontrol kolunun düşüşünden), (2) Kol B − taban temiz beklenti dışı (\|Δ̄\| 2.37 > 2) ve preds düzeyinde ince ayarın küçük ama tutarlı DDIL bedeli (8/10 blok negatif), (3) repo-fitness seçim endişesi gerçekleşti, best.pt ikincil satırı eksik (D5), (4) GF karşılaştırmasında kapasite/ön-eğitim farkı |

## 1. Ölçüm okuması (metrics.json, seed-eşli, n = 3; şefin elle hesabı doğrulandı)

Δ̄ = (1/3) Σ_s [X(A_s) − X(B_s)]. p = eşli t-testi (scipy 1.17 `ttest_rel`, df = 2, `env/.venv`). "Beklenti" kartın ön-kayıtlı aralığıdır.
Kaynak: `results/analysis/tahlil_h04_metrik.json` (`scripts/analysis/h04_metrik.py`).

| metrik | Kol A ort ± std | Kol B ort ± std | Δ̄(A−B) | seed Δ (s0/s1/s2) | p | kart beklentisi | konum |
|---|---|---|---|---|---|---|---|
| **DDIL ort.** (ana) | **28.57 ± 0.98** | 20.69 ± 1.03 | **+7.88** | +6.69 / +8.99 / +7.97 | **0.0071** | +2.5…+8 (merkez +5; tavan d +15) | aralığın üst ucunda, içinde |
| karartma ort. | 30.87 ± 1.04 | 19.80 ± 1.55 | **+11.07** | +8.22 / +12.92 / +12.06 | 0.017 | +4…+12 (merkez +7; tavan f +20) | içinde, üst uca yakın |
| ↳ RGB karartma (yalnız IR kalır) | 25.71 ± 0.90 | 9.97 ± 1.26 | +15.74 | +13.30 / +17.00 / +16.92 | 0.0059 | Δ > 0 | ✔ (büyük olan bu) |
| ↳ IR karartma (yalnız RGB kalır) | 36.03 ± 1.19 | 29.63 ± 1.89 | +6.40 | +3.14 / +8.85 / +7.21 | 0.064 | Δ > 0 | ✔ (3/3 seed > 0) |
| paket ort. | 26.27 ± 1.06 | 21.58 ± 1.77 | +4.69 | +5.15 / +5.06 / +3.87 | 0.0077 | +1…+5 | içinde |
| paket p30 / p50 | 28.91 / 23.63 | 24.80 / 18.36 | +4.11 / +5.27 | — | 0.0043 / 0.016 | — | p50 tutma en çok 0.614 (tavan c 0.95) |
| foto ort. | 21.11 ± 0.72 | 20.09 ± 0.74 | +1.01 | +0.03 / +2.52 / +0.48 | 0.32 | 0…+2.5 | içinde, anlamsız |
| ↳ gürültü / bulanıklık | 2.05 / 9.09 | 1.98 / 9.63 | +0.08 / −0.54 | — | 0.91 / 0.57 | — | iki modaliteyi birden bozanlar: etki yok (H01 ile aynı desen) |
| ↳ sis / IR kontrast | 35.38 / 37.90 | 33.40 / 35.37 | +1.98 / +2.53 | — | 0.079 / 0.16 | — | tek modaliteyi bozanlar: küçük pozitif |
| **mPC** (korkuluk) | 24.84 ± 0.52 | 20.39 ± 0.79 | **+4.45** | +3.36 / +5.76 / +4.22 | 0.024 | +1.5…+5.5 | içinde |
| görülmemiş bozulma ort. (p30, p50, gürültü, bulanıklık, sis, IR kontrast) | 22.83 ± 0.39 | 20.59 ± 0.69 | +2.24 | +1.74 / +3.37 / +1.61 | 0.058 | — (ikincil) | 3/3 seed > 0, sınırda anlamsız |
| **temiz** `val_map50` (korkuluk) | 40.45 ± 1.47 | 39.34 ± 1.00 | **+1.11** | **−1.57** / +3.17 / +1.73 | 0.51 | −2.0…+0.5 (tavan e +3) | beklenti üstü, anlamsız (§3.2) |
| temiz mAP50:95 | 24.15 ± 0.83 | 23.67 ± 0.66 | +0.48 | −0.80 / +1.92 / +0.30 | 0.61 | — | — |
| yaygın sınıf (People+Car) AP50 | 71.71 ± 0.16 | 71.59 ± 0.46 | +0.13 | −0.18 / +0.08 / +0.48 | 0.58 | — | yaygın sınıflarda fark yok |
| People / Car AP50 | 63.59 / 79.83 | 63.99 / 79.18 | −0.40 / +0.65 | — | 0.42 / 0.11 | — | — |
| FPPI (temiz) | 3.57 | 3.77 | −0.20 | −0.26 / −0.23 / −0.12 | 0.045 | — | bedel yok (hafif iyileşme) |
| D-ECE (temiz, preds) | 0.067 | 0.066 | +0.001 | 0.065 / 0.069 / 0.068 | — | > 0.10 ise rapor | bedel yok (taban 0.075) |
| `epoch_sure_sn` | 155.25 | 154.06 | +0.8 % | — | 0.052 | uyarı > 1.25 × B | bedel yok |
| `gecikme_ms` (L4) | 38.47 | 38.53 | −0.06 | — | 0.96 | değişmemeli | OK |
| `param_sayisi` | 206.225.635 | 206.225.635 | 0 | — | — | ≈ 206.2 M | OK |
| karartma tutma (karartma ort. / temiz) | 0.763 | 0.503 | +0.260 | 0.765 / 0.754 / 0.770 (A) | 0.0026 | tavan a: > 0.92 | en çok 0.770 |

**Değişiklik devreye girdi mi (plasebo denetimi):** `md_sayim.json` (3 seed × 20 epoch × 2.948 görüntü): Kol A RGB sıfırlama oranı 0.1521 / 0.1502 / 0.1507,
IR 0.1510 / 0.1501 / 0.1472, ikisi birden 0. Kol B 0 / 0 / 0. Aşama kapılarında `kollar_farkli` ve `farkli_seedler_farkli` OK.
İki kol her seed'de aynı başlangıç ağırlığından çıktı (`baslangic_agirlik_sha256` s0 92598861…, s1 c9712cec…, s2 d424f6b8…; A ve B eşit).
`yukleme_denetim.json`: 1445/1445 tensör aktarıldı, anchor'lar checkpoint'le eşit, `--noautoanchor` (Tuzak 2 kapalı).
Veri imzaları (train 42dccdcb4dcf, val 601065cca201) CFT tabanıyla aynı. Değerlendirilen ağırlık 6 koşumun hepsinde `egitim/weights/last.pt` (birincil kural).

**Preds düzeyi (GF karşılaştırması için aynı boru hattı, `results/analysis/tahlil_h04.json`):** Kol A DDIL 28.09 / temiz 39.55, Kol B 19.88 / 38.31.
Preds düzeyi Δ̄(DDIL) = +8.22 (seed +7.03 / +9.53 / +8.09), metrics.json'la uyumlu (güven ≥ 0.01 kesimi değerleri 0.5–1.0 puan düşürüyor; hata-analizi sayı kuralı).
**Val farkı ≥ 5 puan** olduğu için ONCELIK §7'deki "val'e özgü olabilir" notu DDIL ve karartma için gerekmiyor. Paket (+4.69), mPC (+4.45),
görülmemiş bozulma (+2.24), foto (+1.01) ve temiz (+1.11) farkları 5'in altında: bu metrikler için "val'e özgü olabilir" notu geçerli. Son söz K5 testinin.

## 2. Kartın TUT / ÖLDÜR koşulları (H04.md "Öldürme kuralı", birebir)

| koşul | ölçülen | sonuç |
|---|---|---|
| ÖLDÜR (i) Δ̄(karartma ort.) < +3.0 | +11.07 | tetiklenmedi |
| ÖLDÜR (ii) Δ̄(DDIL) < MDE_DDIL^CFT = 1.30 | +7.88 | tetiklenmedi |
| ÖLDÜR (iii) Δ̄(temiz) < −1.0 | +1.11 | tetiklenmedi |
| ÖLDÜR (iv) s0 etki koşulu | Δ_s0(karartma) +8.22 ≥ +2.0; Δ_s0(temiz) −1.57 ≥ −2.0; tavan yok (aşama 2 özel kapı GEÇTİ) | tetiklenmedi |
| TUT 1: Δ̄(DDIL) ≥ MDE_DDIL^CFT (1.30) | +7.88 (6.1 × MDE) | ✔ |
| TUT 2: p < 0.05 ya da 3/3 seed Δ > 0 | p = 0.0071 **ve** 3/3 | ✔ (ikisi de) |
| TUT 3: blok ≥ 7/10 ya da blok-bootstrap %95 GA alt sınırı > 0 | **10/10** **ve** GA [+5.90, +13.86] | ✔ (ikisi de) |
| TUT 4: Δ̄(mPC) ≥ 0 | +4.45 (p 0.024) | ✔ |
| TUT 5: temiz koruma (Δ̄(temiz) ≥ −1.0) | +1.11 | ✔ |
| TUT 6: tavan bayrağı yok | (a) Kol A karartma tutma en çok 0.770 ≤ 0.92 · (b) tek karartma senaryosu tutma en çok 0.897 (A s2 IR karartma) ≤ 1.00 · (c) p30 / p50 tutma en çok 0.727 / 0.614 ≤ 0.95 · (d) Δ̄ DDIL +7.88 ≤ +15 (seed en çok +8.99) · (e) Δ̄ temiz +1.11 ≤ +3 · (f) Δ̄ karartma +11.07 ≤ +20 | ✔ (seed başına okumada da: s1 temiz +3.17 > 3 tek seed, kart tanımı Δ̄; aşağıda §3.2) |
| TUT 7: Kol B geçerli (Δ̄(temiz, B − CFT taban) ≥ −3.0) | −2.37 (s0 −1.16 / s1 **−4.68** / s2 −1.26; p 0.18) | ✔ (Δ̄ tanımıyla; s1 tek başına sınırın altında, §3.3) |

**Blok tablosu** (DDIL = 4 DDIL senaryosunun blok mAP50 ortalaması, preds düzeyi, seed ortalaması; `results/analysis/tahlil_h04.json`, `tur_tahlil.py` H01 ile aynı kod):

| blok | B01 | B02 | B03 | B04 | B05 | B06 | B07 | B08 | B09 | B10 | pozitif |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A − B, DDIL | +29.8 | +20.0 | +9.0 | +20.0 | +6.9 | +25.9 | +7.6 | +8.5 | +8.0 | +0.9 | **10/10** |
| A − B, karartma | +44.4 | +30.2 | +13.6 | +22.2 | +11.1 | +36.2 | +9.3 | +13.3 | +21.0 | +1.3 | 10/10 |
| A − B, paket | +15.3 | +9.8 | +4.4 | +17.7 | +2.7 | +15.6 | +5.8 | +3.8 | −5.0 | +0.5 | 9/10 |
| A − B, mPC | +15.2 | +13.4 | +4.8 | +10.7 | +3.6 | +13.3 | +3.6 | +4.9 | +5.2 | −0.1 | 9/10 |
| A − B, temiz | 0.0 (eşit) | +2.8 | −2.4 | −0.3 | −0.5 | +10.2 | +0.7 | +1.0 | +1.5 | +1.4 | 6/10 |
| A − GF, DDIL | +16.4 | −5.1 | −1.7 | +6.4 | −5.7 | +9.3 | +8.5 | +3.6 | +9.0 | +2.3 | 7/10 |

Blok-bootstrap (1.000, rng 0, aynı blok örneği tüm seed ve senaryolarda): A − B DDIL ort +8.80, SD 1.95, GA **[+5.90, +13.86]**, P(Δ ≤ 0) = 0.000;
karartma +12.94, GA [+8.77, +20.73]; temiz +1.02, GA [−0.89, +2.47] (P(Δ ≤ 0) = 0.10). B10 (dual'de "sahne-yeni" blok) H01'de tek negatif bloktu, burada +0.9.
B06 (3 kare) temizde +10.2 ile uç değer, temiz blok sayısı (6/10) bu yüzden zayıf bir göstergedir. Temiz kazanç iddia edilmez.

## 3. Kırmızı bayrak taraması (S/D/I)

### 3.1 Tavan ve "görülmemiş kadar iyi" denetimi (S: sonuç sağlam mı?)

Kartın (a)–(f) tavanlarının hiçbiri aşılmadı. Aşama 3'te yerleşik ve özel kapı GEÇTİ, İHLAL yok. Tek tek seed değerleri de tavanların altında,
yalnız (e) seed başına okunursa s1 temiz Δ +3.17 sınırı 0.17 geçiyor (§3.2'de açıklandı; kart tanımı Δ̄ ve kayıtlı özel kural da Δ̄).
"Görülmemiş kadar iyi" bir değer yok: Kol A'nın en iyi karartma tutma oranı 0.770. Bu, literatürdeki en yüksek tek-ağ tutmanın (0.87, FlexibleFusion,
arXiv 2609.03516 T-III) ve bu projedeki GF tutmasının (0.88) altında. DDIL kazancı (+7.88) H01'in (+9.02) altında, yalın dropout literatür maksimumunun
(+13.6, Pseudo Modality Dropout arXiv 2511.06406 T6) altında. Kartın ince ayar indirimi beklentisiyle tutarlı.

**Plasebo ve kanal sırası:** dropout devrede (§1 sayaçlar). Kanal sırası yanlış olsaydı eğitimdeki sıfırlamalar değerlendirmedeki tam karartmalarla
örtüşmez, en az bir karartma senaryosunda kazanç küçük kalırdı. Ölçülen: iki karartmada da 3/3 seed pozitif (RGB karartma +13.3…+17.0, IR karartma +3.1…+8.9).

**Mekanizma denetimi (D: beklentinin yönü doğru mu?):** Kazanç yalnız tek modalitenin kaybolduğu ya da bozulduğu senaryolarda var (karartma, paket,
sis, IR kontrast). İki modaliteyi birden bozan gürültü (+0.08, p 0.91) ve bulanıklıkta (−0.54, p 0.57) yok. Küresel bir sızıntı ya da değerlendirme
kayması bütün senaryoları birlikte kaldırırdı. Desen H01'deki ile aynı.

**Baskın modalite tersine döndü, kazanç yine baskın modalitenin kaybında en büyük.** CFT tabanı RGB'ye yaslanıyor: RGB karartıldığında tutma
**0.23**, IR karartıldığında 0.78. YOLOv8n dual'de tersiydi (IR karartma tutma 0.28, RGB karartma 0.60; tahlil-tur1 §1). Kart bunu öngörmüştü
("CFT'nin RGB akışı COCO ön-eğitimli, baskın modalite YOLOv8n'dekinden farklı olabilir"). Dropout'un en büyük etkisi iki mimaride de baskın
modalitenin kaybında: H01'de IR karartma +13.3, H04'te RGB karartma **+15.7** (tutma 0.25 → 0.64). Zayıf modalitenin kaybında etki küçük:
H01 RGB karartma +11.5, H04 IR karartma +6.4. Bu, "füzyon baskın modaliteye yaslanıyor, dropout bunu kırıyor" mekanizmasının doğrudan
öngörüsü. Mimari değişince yön de değişiyor. Makalede genellik argümanının en güçlü parçası bu.

### 3.2 Temiz Δ̄(A−B) = +1.11 beklenti üstü (−2.0…+0.5), anlamsız (p 0.51). Arıza alarmı değil

- Seed farkları işaret değiştiriyor: −1.57 / +3.17 / +1.73. Fazlanın kaynağı Kol A'nın yükselmesi değil, **Kol B'nin s1'de düşmesi**:
  B_s1 temiz 38.35, CFT taban s1 43.03 (−4.68). A_s1 41.52 (tabana göre −1.51).
- Bu yüzden temizde doğru okuma iki referansla yapılmalı: **Kol A − Kol B = +1.11** (karar ölçüsü, temiz koruma sağlandı) ama
  **Kol A − CFT taban = −1.26** (s0 −2.73 / s1 −1.51 / s2 +0.47, p 0.31). Temiz kaybın kaynağı dropout değil, ince ayar rejiminin kendisi (§3.3).
- Tavan (e) seed başına okunursa s1 +3.17 > 3. Kart tanımı Δ̄ (+1.11), özel kapıda da böyle kayıtlı (`beklenti-ozel-k4-h04-asama3.md`).
  H01'deki tek-seed temiz aşımından farklı olarak burada aşım, varyant kolunun yükselmesinden değil, kontrol kolunun düşmesinden geliyor.
  Sızıntı ya da değerlendirme hatası hipotezi için gerekçe yok (Kol A'nın kendisi tabanın üstüne çıkmıyor: A_s1 41.52 < T_s1 43.03). Eşik gevşetilmedi.
- **Makale için:** "temiz korundu" cümlesi Kol B'ye göre doğru, ama CFT tabanına göre −1.3 (anlamsız) yazılmadan kurulmaz (I-grubu, M7).

### 3.3 İnce ayar tanısı (Kol B − CFT taban; karar vermez)

| metrik | Kol B − taban Δ̄ | seed (s0/s1/s2) | p | kart beklentisi | not |
|---|---|---|---|---|---|
| DDIL | −0.64 | −0.01 / −2.10 / +0.18 | 0.47 | \|Δ̄\| ≤ 2 | ✔, \|Δ̄\| ≤ 3 → "ince ayar kendi başına dayanıklılığı değiştiriyor" notu **gerekmez** |
| temiz | **−2.37** | −1.16 / **−4.68** / −1.26 | 0.18 | \|Δ̄\| ≤ 2 | **beklenti dışı** (0.37 aşıyor); geçerlilik sınırı (≥ −3.0) içinde |
| mPC | −0.71 | +0.25 / −2.38 / +0.01 | 0.49 | — | — |
| karartma ort. | −1.31 | +0.18 / −3.51 / −0.61 | 0.36 | — | — |
| Truck AP50 | **−11.23** | −14.15 / −19.62 / +0.09 | 0.20 | — | temiz kaybın %79'u |
| preds düzeyi blok (Kol B − taban) | DDIL 2/10 pozitif (8 negatif), bootstrap GA **[−1.47, −0.15]** · karartma 2/10, GA [−2.87, −0.23] · temiz 3/10, GA [−5.42, +0.19] | — | — | — | ince ayarın görüntü düzeyinde küçük ama tutarlı DDIL bedeli (−0.8). Seed düzeyinde anlamsız. `results/analysis/tahlil_h04_kolB_taban.json` |

- **Kaynak:** temiz Δ̄ −2.37'nin −1.87'si (%79) Truck'tan (ΔAP/6). Kalan Lamp −0.43, Motorcycle −0.31. People/Car/Bus ≈ 0 ya da pozitif.
  H01'deki temiz sapmayı da Truck taşımıştı (tahlil-tur1 §3.1). Truck val'de 37 nesne, M3FD'nin en oynak sınıfı. Bu tabloda da aynı rol.
- **Rejim:** iç doğrulama eğrisi (temiz, `results.txt`) ince ayarın CFT'yi optimumundan ittiğini gösteriyor. Taban iç val 41.48 / 42.85 / 40.55.
  Kol B epoch 0'da 40.96 / 43.55 / 39.95, yeniden ısınmanın tepesinde (epoch 5–7, LR ≈ 0.0086) 35.3–38.0 aralığına iniyor, epoch 19'da 40.25 / 38.27 / 39.16'ya
  kısmen dönüyor. Kart bu riski öngörmüştü (İNCELE dalı, H04b lr0 0.001). Sınır (−3.0) tutulduğu için H04b tetiklenmiyor.
- **Kapsam notu:** s1'de Kol B tek başına geçerlilik sınırının altında (−4.68). Kural Δ̄ tanımlı ve sağlanıyor. Ama s1'in A−B farkı (DDIL +8.99,
  temiz +3.17) kısmen bozulmuş bir kontrolün katkısını içeriyor. Duyarlılık: DDIL Δ̄'yı CFT tabanına karşı ölçünce **+7.24** (+6.68 / +6.90 / +8.15,
  p 0.0040). s1 hariç A−B iki seed ortalaması +7.33. Sonuç s1'e bağlı değil.

### 3.4 Ağırlık seçim kuralı tanısı (kart "Ağırlık seçim kuralı" madde 5)

- Repo-fitness en iyi epoch (0-tabanlı; metrics.json `en_iyi_epoch` 1-tabanlı yazıyor, `results.txt` satırıyla doğrulandı):
  **Kol A 2 / 0 / 17**, Kol B 15 / 1 / 17. Kol A'da **2 seed'de ≤ 2** → kartın endişesi **gerçekleşti**: repo kuralı A_s0 ve A_s1'de dropout'u
  neredeyse hiç görmemiş bir modeli seçerdi. Kol B s1'de de epoch 1 seçiliyor (ince ayarın temiz düşüşü yüzünden). Son-epoch kuralı önceden
  sabitlendiği için birincil sonuç bu yanlılıktan arınmış.
- **İkincil satır (best.pt duyarlılık) YAPILMADI.** Repo-fitness best.pt'ler Drive'da (`kosum_ayar.json` `ikincil_best_pt`), yerelde yok.
  Kartın planı: yerel GTX 1650'de 6 × ≈20 dk değerlendirme, 0 L4. Beklenen yön: A_s0/A_s1 best.pt'leri tabana yakın olduğu için ikincil satırda Δ̄(DDIL)
  belirgin küçülür. İşaret değişirse kart iki satırın da raporlanmasını istiyor (birincil kural geçerli kalır). **Eksik kanıt (D5), K5 öncesi şef tamamlar.**

### 3.5 İkincil metrik bedelleri (M7, I-grubu)

Süre (+0.8 %), gecikme, parametre, FPPI (−0.20), D-ECE (0.067; taban 0.075) ve yaygın sınıflarda bedel yok. Temiz σ Kol A 1.47, Kol B 1.00
(oran 1.5; H01'de dropout temiz σ'yı 2.7 kat artırmıştı, burada artış daha küçük). Nadir sınıflar (yalnız tanı, karara girmez): Bus −0.99, Truck −0.01,
Motorcycle +2.90, Lamp +4.51 (hepsi p > 0.2, seed σ 1.4–6.1).

### 3.6 Usul notları

- **Beklenti dışı ama karar dışı iki sapma:** temiz Δ̄(A−B) +1.11 (> +0.5) ve Kol B − taban temiz −2.37 (\|·\| > 2). İkisi de aynı kaynaktan
  (Kol B s1 düşüşü, Truck). Kart beklentisi değiştirilmez.
- `leaderboard.md`, `leaderboard-ddil.md` scipy'li `env/.venv` ile yeniden üretildi (tur-1 dersi). Yeni: `leaderboard-ddil-cft.md` (baseline = `cft`).
  Leaderboard p değerleri **taban kolu** karşısındadır. H04'ün karar farkı (A−B) leaderboard'da değil, bu tahlilde.
- `leaderboard-ddil.md` 1. satırı hâlâ `yolov8_dual_kalib` (lit8020, GEÇERSİZ, n = 1). Okuyan dikkate almamalı.

## 4. Geç-füzyon (GF) karşılaştırması — ONCELIK §2 (karar dışı)

GF satırı dondurulmuş tanımla yeniden üretildi (∪+NMS IoU 0.7, ≤ 300, güven ≥ 0.01; girdi = K3 YOLOv8n RGB-only ve IR-only preds, seed-eşli).
Değerler `gec_fuzyon_tabani.json` ve tahlil-tur1 §4 ile birebir aynı (DDIL 27.13, temiz 32.17). Preds düzeyi, seed ortalaması (mAP50):

| kol | temiz | RGB kar. | IR kar. | p30 | p50 | gürültü | bulanık | sis | IR kontr. | **DDIL** | karartma | paket | foto | mPC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CFT taban (ince ayarsız) | 41.04 | 9.09 | 31.69 | 24.74 | 17.56 | 3.00 | 8.01 | 33.93 | 35.55 | 20.77 | 20.39 | 21.15 | 20.12 | 20.45 |
| Kol B `cft_ft20` | 38.31 | 9.19 | 28.11 | 24.31 | 17.90 | 1.75 | 8.34 | 32.62 | 33.86 | 19.88 | 18.65 | 21.11 | 19.14 | 19.51 |
| **GF ∪+NMS** (2 × YOLOv8n) | 32.17 | **31.41** | 25.44 | 25.07 | **26.58** | **4.25** | **8.37** | 31.18 | 26.05 | 27.13 | 28.43 | 25.83 | 17.46 | 22.30 |
| **Kol A `cft_ft20_md`** | **39.55** | 25.54 | **35.27** | **28.42** | 23.15 | 1.72 | 7.62 | **34.53** | **36.54** | **28.09** | **30.40** | 25.78 | **20.10** | **24.10** |

| ölçüt | değer | not |
|---|---|---|
| δ DDIL = A − GF(∪+NMS) | **+0.97** (seed +2.33 / −0.53 / +1.09) | \|δ\| < 1.3 |
| blok (A − GF, DDIL) | 7/10 pozitif | bootstrap GA [−3.31, +5.71], ort +1.51, P(Δ ≤ 0) = 0.20 |
| **GF etiketi** | **GF-EŞİT** | Kart: etiket TUT/ÖLDÜR'ü değiştirmez |
| δ RGB karartma / IR karartma | **−5.88** / **+9.83** | tersine iki yüz: IR yolu GF'nin IR-only uzmanının altında, RGB yolu GF'nin RGB-only uzmanının çok üstünde |
| δ paket / p50 | −0.05 / −3.44 | dilim kaybında GF hâlâ p50'de önde |
| δ foto / mPC / temiz | +2.64 / +1.80 / **+7.39** (GA [+2.01, +13.04]) | temizdeki fark kapasiteden |
| ρ DDIL = (A − B)/(GF − B) | 1.13 (+8.22 / +7.25) | GF − B IR karartmada negatif (−2.67) olduğu için senaryo ρ'ları tanımsız/yanıltıcı, yorumlanmadı |

**Okuma (kapasite notu zorunlu):** Kol A DDIL'de GF ile **eşit**. Ama iki taraf eşit kapasitede değil. CFT 206 M parametreli ve COCO ön-eğitimli,
temizde GF'nin 7.4 puan üstünde. GF iki adet sıfırdan eğitilmiş YOLOv8n (6.0 M, 2 × 8.9 ms). Kol A tek ağ ama 38.5 ms. Dolayısıyla "GF-EŞİT" şunu söylüyor:
**34 kat büyük, ön-eğitimli bir füzyon dedektörü dropout ince ayarıyla ancak eğitimsiz küçük bir geç-füzyonun DDIL seviyesine çıkıyor.**
Dropout'suz CFT tabanı GF'nin 6.4 puan altında (GF − taban seed +4.54 / +7.48 / +7.07, blok 7/10, GA [+1.03, +15.89]). Kol B 7.3 altında (GA [+2.02, +16.43]). Bu, GF'nin güçlü bir DDIL referansı olduğu gözlemini (tahlil-tur1 §4)
ikinci bir mimaride tekrarlıyor. GF'nin önde kaldığı yerler: RGB karartma (IR-only uzmanı CFT'nin IR yolundan güçlü: 31.4 ve 25.5), p50 (26.6 ve 23.2) ve iki modaliteyi birden bozan gürültü (4.3 ve 1.7).
Kararı değiştirmez (kart). Leaderboard bilgi notu: H01 (YOLOv8n + dropout, 4.4 M) DDIL 24.17, dropout'suz CFT tabanı 21.33'ün üstünde (`leaderboard-ddil-cft.md`).

## 5. Göreli etki: H04 (CFT, ince ayar) ve H01 (YOLOv8n, sıfırdan) yan yana

| metrik | H04 Δ̄(A−B) | H01 Δ̄ (H01 − YOLOv8n dual) | oran H04/H01 |
|---|---|---|---|
| DDIL | +7.88 | +9.02 | 0.87 |
| karartma ort. | +11.07 | +12.40 | 0.89 |
| baskın modalite kaybı (CFT: RGB karartma; YOLOv8n: IR karartma) | +15.74 | +13.27 | 1.19 |
| zayıf modalite kaybı (CFT: IR karartma; YOLOv8n: RGB karartma) | +6.40 | +11.52 | 0.56 |
| paket ort. | +4.69 | +5.64 | 0.83 |
| foto ort. | +1.01 | +2.66 | 0.38 |
| mPC | +4.45 | +5.84 | 0.76 |
| görülmemiş bozulma ort. | +2.24 | +3.65 | 0.61 |
| temiz | +1.11 (A − taban −1.26) | +2.37 | — (ikisi de anlamsız) |
| **c_kar** = Δ̄(karartma) / ort_s[temiz(B_s) − karartma(B_s)] | **0.567** (s0 0.435 / s1 0.647 / s2 0.611; açık 19.54) | **0.676** (açık 18.35) | 0.84 |

c_kar 0.567 kartın aralığında (0.25…0.70). Kartın ince ayar indirimi (H01 etkisinin %30–100'ü) tuttu: karartmada %89, DDIL'de %87.
**20 epoch ince ayar (tam eğitimin %20'si), sıfırdan 100 epoch dropout'un etkisinin çoğunu veriyor.** Bu indirim keşifsel ve kaynaksızdı (kart).
Şimdi ölçüldü, ama iki mimari ve iki rejim birlikte değiştiği için "ince ayar yeterli" genellemesi kurulamaz (kart Ablasyon planı, yapısal karışıklık).

## 6. Karar ve sonraki adım

**Öneri: TUT** (karar kullanıcının ve şefin). Kartın TUT koşullarının hepsi kartın kendi tanımıyla sağlandı:
Δ̄(DDIL) +7.88 ≥ 1.30, p 0.0071 ve 3/3, blok 10/10 ve GA [+5.90, +13.86], Δ̄(mPC) +4.45 ≥ 0, Δ̄(temiz) +1.11 ≥ −1.0, tavan yok, Kol B geçerli (−2.37 ≥ −3.0).
Açılan dört bayrağın hiçbiri kartın İNCELE ya da ÖLDÜR koşuluna denk gelmiyor. Bayraklar makalede beyan gerektiriyor (temiz iki referansla, seçim kuralı tanısı, GF kapasite farkı).

**Makaleye girecek cümle (kartın TUT şablonu, sayılarla):** "Modalite-dropout, farklı bir omurga ve füzyon (COCO ön-eğitimli yolov5l +
çapraz-modal transformer, 206 M parametre) ve farklı bir uygulama rejimi (sonradan 20 epoch ince ayar) altında da sensör kaybı kırılganlığını
azaltıyor: DDIL Δ = +7.9 (p = 0.007, 3/3 seed), karartma Δ = +11.1, temiz korunuyor (Δ = +1.1, anlamsız; ince ayarsız CFT'ye göre −1.3, anlamsız).
Kazanç iki mimaride de baskın modalitenin kaybında en büyük (CFT'de RGB, YOLOv8n'de IR)." c_kar CFT 0.57, YOLOv8n 0.68 yan yana verilir.

**Kapsam sınırları (kart, birebir korunur):** genellik **eğitim tarifi** (H01) için gösterildi. **H02'nin kapısı CFT'de sınanmadı**, kapı katkı
iddiası yalnız YOLOv8n için geçerli. Mimari ile ince ayar rejimi ayrıştırılmadı (sıfırdan CFT + dropout kolu bütçe dışı, gelecek çalışma).
Sonuç val'de, 3 seed. Son söz K5 testinde (CFT kolları da test edilirse).

**Sonraki tura öneri:**
1. H04 kendi başına bir iyileştirme turu değil. Durma sayacına girmez (kart). H02 → H03 → K5 sırası değişmez (orkestrasyon_durumu 2026-12-07 18:05).
2. K5 test kümesine **CFT kollarının (taban, Kol B, Kol A)** da girmesini öneriyorum. Değerlendirme yerelde yapılabilir, L4 harcamaz (best.pt/last.pt Drive'dan alınır).
   Genellik cümlesinin "son söz test" şartını bu karşılıyor.
3. K5 öncesi şefin tamamlaması gereken iki eksik: (a) Kol A/B best.pt ikincil değerlendirmesi (§3.4, yerel, ≈2 sa GTX 1650);
   (b) makale tablosunda CFT tabanı + Kol B + Kol A üçlüsü birlikte verilmeli (Kol A − taban temiz −1.26 gizlenmez).
4. H04b (lr0 0.001) açılmasına **gerek yok**: Kol B geçerli (Δ̄ −2.37 ≥ −3.0). Yalnız kullanıcı "temiz kaybı sıfır" isterse bütçe kararıyla (≈ 6.6 L4-sa) düşünülebilir.

## 7. Bütçe görüşü

- H04 gerçek maliyeti: kuyruk 21.646,6 s ≈ **6.0 L4-sa** (8/8 rc 0; plan 6.6, tavan 7.0). s0 kapısı geçildi, tam koşum yapıldı.
- Harcanan ≈ 19.9 (K3 + H01) + 13.2 (k3-cft-v2) + 6.0 (H04) ≈ **39.1 / 50 L4-sa** (orkestrasyon_durumu 2026-12-07 "50 L4-sa planı"). Kalan ≈ **10.9**.
- Plan: H02 ≈ 3.2 + H03 ≈ 3.1 = 6.3 → K5 yedeği ≈ 4.6 (planın 3.2'sinin üstünde, çünkü H04 tavanın 1.0 altında kaldı).
  K5'te CFT kollarının test değerlendirmesi ve best.pt ikincil satırı yerelde yapılırsa L4 harcamaz.
- Durma kuralı (topic.md: art arda 2 turda mPC < +1.0): H04 sayaca girmez (kart).

## 8. Öğrenilen (başarısız denemeler / günlük için)

"Modalite-dropout'u yakınsamış bir transformer-füzyon dedektörüne (CFT, 206 M) yalnız 20 epoch ince ayarla eklemek, sıfırdan eğitimdeki etkinin
çoğunu veriyor (DDIL +7.9, H01'in %87'si; karartma +11.1). CFT RGB'ye yaslanıyor (RGB karartma tutma 0.23), YOLOv8n IR'ye. Dropout'un kazancı
iki mimaride de baskın modalitenin kaybında en büyük (CFT RGB karartma +15.7). Bedel ince ayar rejiminde: yüksek LR'li yeniden ısınma temizi
tabana göre Kol B −2.4, Kol A −1.3 puan düşürüyor (çoğu Truck). Dropout'un kendisi temize bedel getirmiyor (A−B +1.1, anlamsız)."

## 9. Arıza tablosu

Bu turda İHLAL yok (aşama 1–3, yerleşik ve özel kapı GEÇTİ). Arıza tablosuna satır önerilmiyor. Kol B s1 temiz −4.68 bir gözlem olarak §3.3'te.

## 10. Tekrar üretim

```
PY=env/.venv/Scripts/python.exe          # scipy'li; -I ile PYTHONIOENCODING yok sayılır → -X utf8
$PY -I -X utf8 scripts/analysis/h04_metrik.py --ws .        # → results/analysis/tahlil_h04_metrik.json (Δ̄, eşli t, c_kar, H01 göreli, D-ECE, en iyi epoch)
$PY -I -X utf8 scripts/analysis/tur_tahlil.py --ws . --etiket H04 \
   --varyant 20261207-220321_cft_ft20_md_s0,20261208-000219_cft_ft20_md_s1,20261208-020110_cft_ft20_md_s2 \
   --ebeveyn 20261207-230312_cft_ft20_s0,20261208-010208_cft_ft20_s1,20261208-030047_cft_ft20_s2 \
   --cikti results/analysis/tahlil_h04.json                 # blok, blok-bootstrap (1.000, rng 0), GF etiketi, ρ
$PY -I -X utf8 scripts/analysis/tur_tahlil.py --ws . --etiket H04B \
   --varyant 20261207-230312_cft_ft20_s0,20261208-010208_cft_ft20_s1,20261208-030047_cft_ft20_s2 \
   --ebeveyn 20261207-081613_cft_s0,20261207-124014_cft_s1,20261207-170535_cft_s2 \
   --cikti results/analysis/tahlil_h04_kolB_taban.json      # ince ayar tanısı (Kol B − CFT taban), preds düzeyi
L=../../tools/leaderboard.py
$PY -I -X utf8 $L --kok . --metrik val_map50 --yon max --baseline yolov8_dual --md results/leaderboard.md
$PY -I -X utf8 $L --kok . --metrik val_map50_ddil_ort --yon max --baseline yolov8_dual --md results/leaderboard-ddil.md
$PY -I -X utf8 $L --kok . --metrik val_map50_ddil_ort --yon max --baseline cft --md results/leaderboard-ddil-cft.md
```
Blok/bootstrap/GF hesabı H01 ile aynı kod (`tur_tahlil.py`, değiştirilmedi). GF satırı dondurulmuş tanımla (∪+NMS, `gec_fuzyon.gf_nms`) yeniden üretilir.
