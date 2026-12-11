# Tur Tahlili — K4 · H02b (H02 uzamsal kapının s1/s2 tamamlaması) · H02 n = 3 kesin etiketi

*deney-tahlilci · 2026-12-08 · Mod 2 (K4c). Split: sahne/val (420 kare, 10 blok). **Test kümesine bakılmadı.** Koşum başlatılmadı.
Yerelde yalnız CPU analizi (metrics.json + preds düzeyi) yapıldı. GPU değerlendirmesi yok.*

Girdiler: `hypotheses/H02.md` (ön-kayıt; kart üstü değişmedi), `queues/k4-h02.beklenti.json` (MDE_DDIL = 1.30), `queues/k4-h02b.beklenti.json`
(ön-kayıt: "H02'nin kararı DEĞİŞMEZ; s1/s2 H06 I_kapı ve H09 n = 3 için"), `results/colab/k4-h02b/results/beklenti-k4-h02b-asama{1,3}.md` ve
`beklenti-ozel-k4-h02b-asama3.md` (üçü de **GEÇTİ**), `results/tahlil-H02.md` (s0), `results/tahlil-tur1.md` (H01), `results/gec_fuzyon_tabani.json`.
Koşumlar (karar): H02 = `20261208-051836_yolov8_dual_kapi_s0` (k4-h02), `20261208-121144_yolov8_dual_kapi_s1`, `20261208-131106_yolov8_dual_kapi_s2` (k4-h02b);
ebeveyn H01 = `20261207-044840 / 054530 / 064208_yolov8_dual_md_s{0,1,2}`. Taban dual (tanı) = `20261206-145017 / 170559 / 192142_yolov8_dual_s{0,1,2}`.
Duman `20261208-120719_yolov8_dual_kapi_duman_s0` karara girmez. Maliyet (k4-h02b): duman 169.6 s + s1/s2 2 × 3.542 s ≈ **2.0 L4-sa**.

## 0. Özet kutusu

| | |
|---|---|
| **Etiket (n = 3)** | **ÖLDÜR — teyit.** Öldürme kuralı (i) Δ̄(DDIL) −0.32 < MDE 1.30, (ii) Δ̄(paket) −0.87 ≤ 0 ve (v) s0 kapısı (n = 1) birlikte tetiklendi. TUT koşullarından 5'i tutmadı. Kırmızı bayrak yok → İNCELE değil |
| Ana metrik | `val_map50_ddil_ort` H02 23.85 ± 1.65 ← H01 24.17 ± 0.40. **Δ̄ = −0.32** (seed −2.12 / +1.88 / −0.73; eşli t p = **0.81**; 1/3 pozitif) |
| Hedef hata (paket) | 20.76 ± 2.25 ← 21.62 ± 0.71. **Δ̄ = −0.87** (seed −4.11 / +1.46 / +0.06; p = 0.66). p50 −1.21 (−4.80 / +0.90 / +0.26). Kart beklentisi +1…+5 |
| Blok / bootstrap (preds) | DDIL **3/10** blok pozitif (7 negatif). Blok-bootstrap (1.000, rng 0) %95 GA **[−1.30, +1.35]**, P(Δ ≤ 0) = 0.71 |
| **s0 okumasının düzeltilmesi** | s0'daki "beklentinin tersi" (paket −4.1, DDIL −2.1) **tekrarlanmadı**: s1'de H02 H01'in üstünde (DDIL +1.88, paket +1.46), s2'de eşit. n = 3 okuması: kapı **etkisiz** (ters değil). tahlil-H02 §2'deki "kapı H01'in dilim dayanıklılığının ≈%73'ünü siliyor" cümlesi n = 1 artefaktıdır, **geri çekilir** |
| Mekanizma | P3 · p50 kayıp/sağlam kapı oranı **0.988 / 0.950 / 0.878** (eşik < 0.5) → 3/3 seed'de **doğrulanmadı**. Kare düzeyindeki tam-karartma kuralı 3/3 seed'de tekrarlandı (IR karartmada P5 w_IR 0.36 / 0.36 / 0.33, temiz 0.81 / 0.83 / 0.83) |
| Bedel | gecikme 13.30 ms ← 11.51 (**+1.79**, × 1.16; 3/3 seed; p 0.009). Kart hedefi ≤ 13.1 → **UYARI** (öldürme sınırı 1.5 × 11.51 = 17.3 aşılmadı). `epoch_sure_sn` × 1.03. Seed σ'sı DDIL'de 4.2 kat (1.65 / 0.40) |
| GF (katkı kapısı) | δ_DDIL = H02 − GF(∪+NMS) = **−3.91** (seed −3.12 / −3.64 / −4.97; blok 3/10; GA [−9.57, −0.50]) → **GF-ALTI**. ρ_DDIL 0.70 (H01 0.73), ρ_paket 0.43 (H01 0.53) |
| Kırmızı bayrak | **0** karar bayrağı. Tavan (a)–(d) yok (özel kapı GEÇTİ). Plasebo yok (seed farkları sıfır değil; md_sayim H01 ile bayt-aynı). 1 bedel notu (gecikme hedef aşımı), 1 okuma düzeltmesi (yukarıda) |

## 1. Ölçüm okuması (metrics.json, seed-eşli, n = 3)

Δ̄ = (1/3) Σ_s [X(H02_s) − X(H01_s)]. p = eşli t-testi (scipy `ttest_rel`, df = 2, `env/.venv`). Kaynak: `results/analysis/tahlil_h02b_metrik.json`
(`scripts/analysis/h02b_metrik.py`). Leaderboard değerleriyle birebir aynı (`results/leaderboard-ddil.md` satır 5: 23.85 ± 1.65).

| metrik | H02 ort ± std | H01 ort ± std | Δ̄(H02−H01) | seed Δ (s0/s1/s2) | p | kart beklentisi | H02 − dual | H01 − dual |
|---|---|---|---|---|---|---|---|---|
| **DDIL ort.** (ana) | **23.85 ± 1.65** | 24.17 ± 0.40 | **−0.32** | −2.12 / +1.88 / −0.73 | 0.81 | 0…+3.5 (merkez +1.5) | +8.69 | +9.02 |
| paket ort. (ikincil hedef) | 20.76 ± 2.25 | 21.62 ± 0.71 | **−0.87** | −4.11 / +1.46 / +0.06 | 0.66 | +1…+5 | +4.77 | +5.64 |
| ↳ p30 / p50 | 22.19 / 19.33 | 22.71 / 20.54 | −0.52 / −1.21 | p50: −4.80 / +0.90 / +0.26 | 0.77 / 0.57 | — | — | — |
| karartma ort. | 26.94 ± 1.74 | 26.72 ± 0.23 | +0.22 | −0.13 / +2.31 / −1.52 | 0.86 | −1…+2 | +12.62 | +12.40 |
| ↳ RGB / IR karartma | 30.93 / 22.94 | 31.06 / 22.38 | −0.13 / +0.57 | IR: −1.49 / +3.79 / −0.60 | 0.92 / 0.76 | — | — | — |
| foto ort. | 18.27 ± 0.46 | 18.07 ± 0.40 | +0.20 | +0.04 / +0.39 / +0.17 | 0.19 | −1…+1.5 | +2.86 | +2.66 |
| ↳ gürültü / bulanıklık / sis / IR kontrast | 0.96 / 10.28 / 32.41 / 29.44 | 1.83 / 9.10 / 32.65 / 28.71 | −0.86 / +1.18 / −0.24 / +0.73 | bulanıklık 3/3 > 0 | 0.31 / 0.18 / 0.79 / 0.52 | — | — | — |
| **mPC** (`val_map50_bozulma_ort`) | 21.06 ± 0.96 | 21.12 ± 0.22 | **−0.06** | −1.04 / +1.13 / −0.28 | 0.93 | 0…+2.5 | +5.78 | +5.84 |
| görülmemiş bozulma ort. | 19.10 | 19.26 | −0.16 | −1.35 / +0.74 / +0.14 | 0.83 | — | — | — |
| **temiz** `val_map50` | 35.59 ± 1.11 | 35.03 ± 1.38 | **+0.56** | −0.27 / +0.61 / +1.34 | 0.35 | −1.0…+0.5 | +2.92 | +2.37 |
| temiz mAP50:95 | 21.38 | 20.93 | +0.45 | +0.30 / +0.53 / +0.53 | 0.028 | — | — | — |
| People / Car / Truck AP50 | 64.78 / 79.04 / 29.97 | 62.98 / 78.64 / 29.51 | +1.80 / +0.40 / +0.45 | Car 3/3 > 0 | 0.46 / 0.081 / 0.79 | — | — | — |
| FPPI temiz / p50 | 3.35 / 1.00 | 3.05 / 1.46 | +0.29 / −0.46 | p50: −0.50 / −0.05 / −0.83 | 0.49 / 0.18 | — | — | — |
| tutma p30 / p50 | 0.623 / 0.543 | 0.649 / 0.587 | −0.026 / −0.044 | — | 0.58 / 0.43 | tavan (a) ≤ 0.95 | — | — |
| D-ECE (temiz, preds) | 0.059 / 0.058 / 0.051 | 0.060 / 0.072 / 0.055 | −0.006 | — | — | > 0.10 ise rapor | — | — |
| `gecikme_ms` (L4) | 13.30 ± 0.10 | 11.51 ± 0.37 | **+1.79** | +2.13 / +1.59 / +1.64 | 0.009 | hedef ≤ 13.1 | — | — |
| `epoch_sure_sn` | 31.90 | 30.88 | +1.02 (× 1.033) | 3/3 | 0.010 | ≤ 1.5 × H01 | — | — |
| `param_sayisi` | 4.491.608 | 4.362.434 | +129.174 | — | — | ≈ 4.49 M | — | — |

**Okuma.** DDIL, paket, karartma, mPC farkları seed gürültüsü içinde ve işaret değiştiriyor. Tek tutarlı farklar: gecikme +1.8 ms (bedel),
temiz mAP50:95 +0.45 (3/3, p 0.028; ikincil, çoklu karşılaştırma düzeltmesi yok, iddia edilmez), bulanıklık +1.18 (3/3, p 0.18) ve p50 FPPI −0.46 (3/3 düşük:
s0'daki "daha az tespit" deseni tekrarlanıyor ama mAP'e yansımıyor). Temiz +0.56 beklenti üst ucunu (+0.5) 0.06 aşıyor, p 0.35, tavan (d) +3'ün çok altında.

**Değişiklik devreye girdi mi (plasebo denetimi):** `egitim/md_sayim.json` H02_s ↔ H01_s **bayt-aynı** (sha256 eşit, 3/3 seed) → tek değişken korunmuş, fark yalnız kapıdan.
`kapi_ozdeslik_maks_fark` = 0 (3/3; k4-h02b aşama 1/3). Seed farkları bit-aynı değil (−2.12 / +1.88 / −0.73). Kapı her seed'de tam karartmaya tepki veriyor (§3).

**Preds düzeyi (GF ile aynı boru hattı, `results/analysis/tahlil_h02.json`, `tur_tahlil.py` değişmeden):** Δ̄(DDIL) = −0.44 (seed −2.24 / +1.90 / −0.99), paket −1.01,
karartma +0.12, mPC −0.21, temiz +0.49. metrics.json'la aynı desen (güven ≥ 0.01 kesimi değerleri 0.1–0.7 puan oynatıyor; hata-analizi sayı kuralı).

## 2. Kartın kuralları (H02.md "Öldürme kuralı", birebir; MDE_DDIL = 1.30, k4-h02.beklenti.json)

| koşul | ölçülen | sonuç |
|---|---|---|
| ÖLDÜR (i) Δ̄(DDIL) < MDE_DDIL (1.30) | −0.32 | **tetiklendi** |
| ÖLDÜR (ii) Δ̄(paket ort.) ≤ 0 | −0.87 | **tetiklendi** |
| ÖLDÜR (iii) Δ̄(temiz) < −1.0 | +0.56 | tetiklenmedi |
| ÖLDÜR (iv) `epoch_sure_sn` > 1.5 × H01 ya da `gecikme_ms` > 1.5 × H01 | × 1.03 / × 1.16 (13.30 ≤ 17.27) | tetiklenmedi (gecikme hedefi 13.1 aşıldı → UYARI) |
| ÖLDÜR (v) s0 kapısı geçilemedi | Δ_s0 DDIL −2.12 < +0.5, paket −4.11 ≤ 0 (tahlil-H02 §3) | **tetiklendi** (n = 1'de verilen karar) |
| TUT 1: Δ̄(DDIL) ≥ MDE | −0.32 | ✘ |
| TUT 2: p < 0.05 ya da 3/3 seed Δ > 0 | p 0.81, 1/3 | ✘ |
| TUT 3: blok ≥ 7/10 ya da bootstrap GA alt > 0 | 3/10; GA [−1.30, +1.35] | ✘ |
| TUT 4: Δ̄(mPC) ≥ 0 | −0.06 | ✘ |
| TUT 5: temiz koruma | +0.56 | ✔ |
| TUT 6: tavan bayrağı yok | (a) tutma p30 / p50 en çok 0.656 / 0.591 ≤ 0.95 · (b) IR kar. 22.94 ≤ 27.88, RGB kar. 30.93 ≤ 33.83 (seed en çok 25.85 / 31.98) · (c) Δ̄ DDIL −0.32 ≤ +8 · (d) Δ̄ temiz +0.56 ≤ +3 | ✔ |
| Mekanizma (kayıp/sağlam < 0.5) | 0.988 / 0.950 / 0.878 | **doğrulanmadı** (3/3) |

**Etiket:** n = 1'de verilen **ÖLDÜR (v)** n = 3'te ayrıca (i) ve (ii) ile bağımsız olarak teyit edildi. "Arada kalan → İNCELE" dalına düşmüyor: öldürme kuralı tetiklendi.
Kararı değiştiren bir n = 3 okuması yok. k4-h02b ön-kaydının "karar değişmez" beyanıyla da tutarlı. Eşik gevşetilmedi, yeniden tanımlanmadı.

**Kartın güç hesabıyla tutarlılık:** kart "etki yoksa s0 kapısından geçme olasılığı ≈ %21" diyordu. n = 3'te Δ̄ ≈ 0 (−0.32), yani gerçek etki büyük olasılıkla sıfıra yakın.
s0'daki −2.12 bu sıfır etkinin alt kuyruğundan bir çekiliş: H02'nin kendi seed σ'sı (1.65) ile −2.12, Δ̄'nın ≈ 1.1 σ altında. s0 kapısı doğru kararı (ÖLDÜR) yanlış gerekçeyle
("ters etki") vermiş. Ön-kayıtlı kapı tasarımı bunu zaten öngörüyordu (n = 1'de yön, n = 3'te büyüklük).

## 3. Blok tutarlılığı ve blok-bootstrap (preds düzeyi, seed ortalaması; `tur_tahlil.py`, H01/H04 ile aynı kod)

| blok | B01 | B02 | B03 | B04 | B05 | B06 | B07 | B08 | B09 | B10 | pozitif |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H02 − H01, DDIL | −2.2 | −2.6 | −0.7 | −0.5 | −3.3 | +6.1 | −1.5 | −0.6 | +0.8 | +1.2 | **3/10** |
| H02 − H01, paket | −4.5 | −4.7 | −1.9 | −2.3 | −7.4 | +7.4 | −2.6 | −0.1 | +0.3 | +0.4 | 3/10 |
| H02 − H01, karartma | +0.2 | −0.6 | +0.6 | +1.3 | +0.8 | +4.8 | −0.3 | −1.1 | +1.3 | +1.9 | 7/10 |
| H02 − H01, mPC | −2.3 | −1.6 | +1.0 | +0.1 | −2.4 | +2.0 | −1.4 | −0.1 | +1.7 | +1.3 | 5/10 |
| H02 − H01, temiz | 0.0 (eşit) | −0.8 | +0.4 | +4.9 | +2.0 | +7.9 | −2.9 | −0.6 | −4.0 | +0.2 | 5/10 |
| H02 − GF, DDIL | −21.9 | −12.8 | −4.6 | −2.8 | −7.7 | −6.7 | +1.2 | −1.9 | +8.0 | +0.3 | 3/10 |

Blok-bootstrap (1.000, rng 0, aynı blok örneği tüm seed ve senaryolarda): H02 − H01 DDIL ort −0.24, GA **[−1.30, +1.35]**, P(Δ ≤ 0) = 0.71;
karartma +0.33, GA [−1.20, +2.57]; temiz +0.25, GA [−0.60, +0.93]. Hepsi sıfırı kapsıyor.
B06 (3 kare) yine uç değer (+6.1 DDIL, +7.9 temiz). B06 hariç DDIL bloklarının 2/9'u pozitif: paket ve DDIL'deki hafif negatif eğilim bloklara yayılmış, ama seed düzeyinde anlamsız.

## 4. Mekanizma (kart "Yan etkiler"; `degerlendirme/kapi_ozet.json`, seed başına)

| seed | temiz w_IR P4 / P5 | IR karartma w_IR P4 / P5 | RGB karartma w_RGB P5 (temiz) | p50 kayıp/sağlam oranı P3 (RGB düştü / IR düştü) | P4 | P5 |
|---|---|---|---|---|---|---|
| s0 | 0.93 / 0.81 | 0.38 / 0.36 | 0.40 (0.64) | 0.86 / 1.10 | 0.90 / 0.84 | 0.99 / 0.96 |
| s1 | 0.97 / 0.83 | 0.45 / 0.36 | 0.42 (0.69) | 0.85 / 1.04 | 1.05 / 0.95 | 1.00 / 0.95 |
| s2 | 1.00 / 0.83 | 0.38 / 0.33 | 0.46 (0.69) | 0.85 / 0.91 | 0.96 / 0.86 | 1.03 / 0.92 |

tahlil-H02 §2'nin mekanizma okuması **3/3 seed'de tekrarlandı**: kapı tam karartmayı kare düzeyinde öğreniyor (P4/P5'te ölü modalite ≈ 0.4 katına iniyor),
şerit kaybını ayırt etmiyor (en düşük oran 0.84, eşik 0.5). Tekrarlanmayan şey bunun **mAP sonucu**: s0'da paket −4.1, s1/s2'de +1.5 / +0.1.
Yani "kapının ayırt etmemesi" sabit, paket üzerindeki etkisi seed'e bağlı ve ortalamada ≈ 0. "Çarpımsal kısa yol aşağı akış dayanıklılığını siliyor" açıklamasının
dayanağı olan büyük negatif etki n = 3'te yok. H09'un sorusu bu yüzden zayıfladı (§7).

## 5. Kırmızı bayrak taraması (S/D/I)

- **S (sonuç sağlam mı?):** Üç aşama kapısı ve özel kapı GEÇTİ (`colab/k4-h02b/results/`). Özdeşlik bit-eşit, param deterministik, md_sayim bayt-aynı.
  Değerlendirme boru hattı ve bozulma sürümü H01 ile aynı (`bozulma.py` sha256 1ea6258a…, `PAKET.json`). Yerel ↔ Colab bağımsızlık denetimi s1/s2 için henüz yok
  (best.pt'ler artık yerelde; k4-h09-n3 aşama 2'nin C0 ↔ Colab ≤ 0.05 kuralı bunu yapacak, §7).
- **D (yön):** Beklenti DDIL 0…+3.5, paket +1…+5. Ölçülen ikisi de aralığın altında, ama "ters ve açıklanamıyor" değil: n = 3'te sıfırdan ayırt edilemiyor ve mekanizma ölçüldü (§4).
  Arıza alarmı yok. Etkisiz sonuç → ÖLDÜR (kartın kuralı).
- **I (bedel / gizlenmeyecekler, M7):** (1) gecikme +1.79 ms (× 1.16), hedef 13.1'i 0.2 aşıyor. (2) Seed σ'sı 4 kat: H02 DDIL 22.34–25.60, H01 23.72–24.46.
  n = 3'te varyans farkı test edilemez (karar dışı gözlem), ama makaledeki başarısız denemeler satırına "kararsız" diye girer.
- **"Görülmemiş kadar iyi":** yok. En iyi seed (s1) DDIL 25.60, H01'in en iyisi 24.46; tavan (c) +8'in çok altında.

## 6. Geç-füzyon karşılaştırması (katkı kapısı; GF tanımı ONCELIK §2, dondurulmuş `gec_fuzyon_tabani.json` ile aynı ∪+NMS)

| ölçü | H02 (preds) | H01 (preds) | GF (∪+NMS) | dual taban | δ = H02 − GF | ρ_H02 = (H02 − dual)/(GF − dual) | ρ_H01 |
|---|---|---|---|---|---|---|---|
| DDIL | 23.22 | 23.66 | 27.13 | 14.33 | **−3.91** (−3.12 / −3.64 / −4.97) | **0.70** | 0.73 |
| paket | 19.91 | 20.93 | 25.83 | 15.43 | −5.91 | 0.43 | 0.53 |
| karartma | 26.53 | 26.40 | 28.43 | 13.24 | −1.90 | 0.88 | 0.87 |
| mPC | 20.23 | 20.44 | 22.30 | 14.47 | −2.07 | 0.74 | 0.76 |
| temiz | 34.99 | 34.50 | 32.17 | 32.27 | **+2.83** (GA [+0.39, +3.74]) | — | — |

- **Etiket: GF-ALTI** (δ_DDIL −3.91 ≤ −1.3; blok 3/10; bootstrap GA [−9.57, −0.50]). H01'in kendi etiketi de GF-ALTI (δ −3.46).
  Kart: GF-ALTI kartı öldürmez (karar ebeveyne göre verildi), katkı cümlesi kurulmaz. Temiz koşulu (H02 ≥ GF − 1.0) sağlanıyor ama tek başına yetmez.
- ρ: kapı, GF açığını H01'in kapattığından daha fazla kapatmıyor (DDIL 0.70 ↔ 0.73, paket 0.43 ↔ 0.53). Rota kuralı §2.4 (GF-ALTI **ve** ρ < 0.5) en iyi
  tek-ağ YOLOv8n varyantı H01 için değerlendirilir. H01 ρ_DDIL 0.73 ≥ 0.5 → **tetiklenmedi** (tahlil-H02 §4 ile aynı).

## 7. Bağımlı kartlar ve şefe öneriler

1. **H09 / H09b n = 3:** H02 s1/s2 best.pt'leri yerelde **yoktu** (zip dışı). Drive'ın yerel senkron klasöründe bulundu
   (`<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/runs/<id>/egitim/weights/best.pt`) ve `runs/<id>/egitim/weights/` altına kopyalandı. sha256 Drive = yerel:
   s1 `45e1ff0a31a5…`, s2 `b230788eb5bd…`. H01 s1/s2 best.pt zaten yerelde. **Koşum başlatılmadı** (yerel GPU şef kuyruğuyla meşgul).
   Hazırlanan: `queues/k4-h09-n3.jsonl` (28 satır: a1 w̄ × 2 + birim × 4, a2 kontroller × 8, a3 müdahaleler × 14) ve `queues/k4-h09-n3.beklenti.json` (ön-kayıt, koşumdan önce).
   Tahmini süre (k4-h09 / k4-h09b s0 sürelerinden): seed başına ≈ 28 dk → **≈ 1 sa yerel GTX 1650, 0 L4**.
   Başlatma: `kuyruk.py --kok . kos k4-h09-n3 --kademeli`, ardından
   `h09_gate_intervention.py ozet --seedler 0,1,2 --cikti results/analysis/h09_kapi_mudahale_n3.json` ve
   `h09b_decomposition.py ozet --seedler 0,1,2 --cikti results/analysis/h09b_ayristirma_n3.json` (s0 çıktıları üzerine yazılmasın).
   **Şu an etiketler n = 1 tanısal:** H09 HİÇBİRİ (kâhin ARA), H09b (i) AY, (ii) GENEL.
2. **H09'un değeri düştü, H09b'ninki düşmedi.** H09 "H02'nin paketi neden ters gitti?" diye soruyordu. n = 3'te paket tersliği yok (Δ̄ p50 −1.21, p 0.57; s1/s2'de H02 p50 H01'in üstünde).
   R_p50'nin paydası [p50(H01) − p50(C0)] Colab değerleriyle s0 +4.81, s1 −0.90, s2 −0.26 → 3-seed paydası ≈ +1.2. R_p50 kararsız olur.
   Bu, koşumdan önce beklenti dosyasına not olarak yazıldı (`on_not_tahlilci`). H09b'nin iki sorusu (tam karartmada kapı eylemi, kâhin-0'ın genelliği) paket tersliğine bağlı değil.
   Önerim: k4-h09-n3 tek kuyruk olarak koşsun (H09b'nin H02 ve H09 C0/C1/C4 koşumlarına bağımlılığı var, ayırmak tasarruf getirmiyor).
3. **H06 etkileşim hücresi** (k4-h02b'nin asıl amacı): H02 n = 3 hücresi hazır. Paket ort. 20.76 ± 2.25, DDIL 23.85 ± 1.65, temiz 35.59 ± 1.11 (metrics.json, bu tahlil §1).
   H02'nin σ'sı H01'in 3–4 katı olduğu için H06'nın I_kapı hücresinde güven aralığı geniş olacak. H06 tahlilinde bu not düşülmeli.
4. **Makale (başarısız denemeler):** H02 satırı n = 3 cümlesiyle yazılır (§8). tahlil-H02 ve günlükteki n = 1 "%73'ünü siliyor" cümlesi kullanılmaz.
5. **Durma sayacı:** tur 2'de H02 mPC Δ̄ −0.06 < +1.0 (s0 −1.04'ten değişen sayım yok) → kayıt değişmez.
6. **Bütçe:** H02b ≈ 2.0 L4-sa (Colab). Kullanıcı kararıyla bütçe sınırı yok (2026-12-08). k4-h09-n3 0 L4.

## 8. Öğrenilen (başarısız denemeler tablosu, n = 3)

"Tam-modalite dropout'la eğitilen konum başına güvenilirlik kapısı (P3/P4/P5), H01'e göre DDIL'de etkisiz: Δ̄ −0.3 (p 0.81, n = 3), paket −0.9 (p 0.66), temiz +0.6.
Kapı tam karartmayı 3/3 seed'de kare düzeyinde öğreniyor (IR karartmada P5 w_IR ≈ 0.35, temiz ≈ 0.82), ama eğitimde görülmeyen şerit kaybını ayırt etmiyor
(kayıp/sağlam ağırlık oranı 0.88–0.99; ön-kayıtlı eşik < 0.5). Bedel: gecikme +1.8 ms (+%16) ve seed varyansının ≈ 4 katına çıkması.
İlk seed'de görülen paket düşüşü (−4.1) tekrarlanmadı. Uzamsal kapının işlemesi için eğitimde yerel kayıp sinyali gerekiyor."

## 9. Arıza tablosu

İHLAL yok (k4-h02b aşama 1 ve 3, özel kapı GEÇTİ). Arıza satırı önerilmiyor. Günlüğe yalnız tur satırı eklendi ("2 (sonuç, H02 n = 3 / H02b)").

## 10. Tekrar üretim

```
PY=env/.venv/Scripts/python.exe          # scipy'li; -I ile PYTHONIOENCODING yok sayılır → -X utf8
$PY -I -X utf8 scripts/analysis/h02b_metrik.py --ws .       # → results/analysis/tahlil_h02b_metrik.json (Δ̄, eşli t, kart kuralları, mekanizma, md_sayim sha)
$PY -I -X utf8 scripts/analysis/tur_tahlil.py --ws . --etiket H02 \
   --varyant 20261208-051836_yolov8_dual_kapi_s0,20261208-121144_yolov8_dual_kapi_s1,20261208-131106_yolov8_dual_kapi_s2 \
   --ebeveyn 20261207-044840_yolov8_dual_md_s0,20261207-054530_yolov8_dual_md_s1,20261207-064208_yolov8_dual_md_s2 \
   --cikti results/analysis/tahlil_h02.json                 # blok, blok-bootstrap (1.000, rng 0), GF etiketi, ρ (ebeveyne göre; dual tabanlı ρ §6'da tahlil_h01.json ile)
L=../../tools/leaderboard.py
$PY -I -X utf8 $L --kok . --metrik val_map50 --yon max --baseline yolov8_dual --md results/leaderboard.md
$PY -I -X utf8 $L --kok . --metrik val_map50_ddil_ort --yon max --baseline yolov8_dual --md results/leaderboard-ddil.md
$PY -I -X utf8 $L --kok . --metrik val_map50_ddil_ort --yon max --baseline cft --md results/leaderboard-ddil-cft.md
# D-ECE: hata_kirilim.d_ece(gt_dizi, preds_temiz, ids) — 6 koşum, §1 tablosu
```
Leaderboard notu: `yolov8_dual_kapi` artık n = 3 (OK). Leaderboard'daki Δ taban dual'e göredir (DDIL +8.69). Karar farkı (H01'e göre) bu tahlilde.
