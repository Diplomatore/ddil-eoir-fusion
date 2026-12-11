# Tur Tahlili — K4 Tur 1 · Kart H01 (modalite-dropout, p_d = 0.30)

*deney-tahlilci · 2026-12-07 · Mod 2 (K4c). Split: sahne/val (420 kare, 10 blok). **Test kümesine bakılmadı.** Uzun koşum başlatılmadı.
Yerelde yalnız değerlendirme yapıldı (GTX 1650, temiz senaryo: train420 ve iki val yeniden değerlendirmesi, toplam ≈6 dk).*

Girdiler: `hypotheses/H01.md`, `hypotheses/ONCELIK.md` §2/§5/§7, `results/hata-analizi.md`, `results/teshis-sahne-val-2026-12-07.md` §3.1/§5,
`results/beklenti-k4-h01-asama{1,2,3}.md`, `results/beklenti-ozel-k4-h01-asama{2,3}.md`, `kuyruk` beklenti.json (`results/colab/k4-h01/queues/`).
Koşumlar: H01 = `20261207-044840_yolov8_dual_md_s0`, `20261207-054530_..._s1`, `20261207-064208_..._s2`;
taban = `20261206-145017_yolov8_dual_s0`, `20261206-170559_yolov8_dual_s1`, `20261206-192142_yolov8_dual_s2`;
GF girdileri = `20261206-{133058,154644,180202}_yolov8_rgb_s{0,1,2}`, `20261206-{141059,162645,184217}_yolov8_ir_s{0,1,2}`.

## 0. Özet kutusu

| | |
|---|---|
| **Karar (öneri)** | **TUT.** Kartın TUT koşullarının altısı da sağlandı, öldürme kurallarının hiçbiri tetiklenmedi. Kartın tanımıyla (Δ̄, 3 seed) hiçbir tavan aşılmadı |
| Ana metrik | `val_map50_ddil_ort` 24.17 ± 0.40 (n=3) ← taban 15.16 ± 0.44. **Δ̄ = +9.02**, seed Δ = +9.38 / +8.09 / +9.58, eşli t p = **0.0026** |
| Blok | **9/10** blokta seed-ortalamalı Δ_blok(DDIL) > 0 (yalnız B10 −1.4; B10 dual'de 0.8 alan "sahne-yeni" bloğu). Blok-bootstrap (1.000) %95 GA **[+6.36, +15.17]** |
| GF etiketi | **GF-ALTI**: δ(DDIL, preds) = H01 − GF(∪+NMS) = **−3.46** (seed −0.88 / −5.54 / −3.98). Blok 2/10, bootstrap GA [−9.17, −0.61]. WBF'ye karşı da δ = −3.29 |
| Açık kapatma ρ | **DDIL 0.73**, **karartma 0.87** (RGB karartma 0.95, IR karartma 0.81), paket 0.53, foto 0.91, mPC 0.76 |
| Aşama 3 İHLAL yorumu | **Salt uygulama farkı değil.** Seed-eşli okumada da s1'de Δ_s1(temiz) = 36.27 − 32.42 = **+3.85 > 3**. Kartın tavan (e) tanımı Δ̄ (koşumdan önce beklenti.json `ozel_kurallar`'da böyle kayıtlı): +2.37 ≤ 3 → aşılmadı. Kartın istediği teşhis (sızıntı, kanal sırası, değerlendirme hatası) bu tahlilde yapıldı ve üçü de dışlandı (§3.1). Temizdeki fazlanın %78'i tek bir nadir sınıftan (Truck, 37 nesne) geliyor. Temiz kazanç **iddia edilemez** |
| H02 / H03 | **H02 öncelikli** (kalan GF açığının en büyük parçası paket: δ = −4.9, ρ = 0.53). Rota kuralı (§2.4) tetiklenmedi (ρ_DDIL 0.73 ≥ 0.5). H03'ün hedef açığı (foto) H01 ile büyük ölçüde kapandı (H01 foto ≈ GF, ρ 0.91). H03'ün değeri artık esasen H02 için ayrışma (karşı-olgusal) kolu olmak. MDE_DDIL = 1.3, MDE_mPC = 1.2 (formül §5) |
| Kırmızı bayrak | 5 bayrak açıldı, **TUT'u engelleyen 0**: (1) aşama-3 vekil tavan İHLALİ (teşhisli kapandı), (2) temiz beklenti dışı, (3) GF geç donduruldu (M1 usul sapması), (4) `leaderboard.py` scipy'siz p-değeri hatası, (5) H01 temiz seed varyansı 2.7 kat → H02/H03 temiz kuralları için gürültü riski |

## 1. Ölçüm okuması (metrics.json, seed-eşli, n = 3; şefin ön hesabı doğrulandı)

Δ̄ = (1/3) Σ_s [H01_s − taban_s]. p = eşli t-testi (scipy `ttest_rel`, df = 2). "Beklenti" kartın ön-kayıtlı aralığıdır.

| metrik | H01 ort ± std | taban ort ± std | Δ̄ | seed Δ (s0/s1/s2) | p | kart beklentisi | konum |
|---|---|---|---|---|---|---|---|
| **DDIL ort.** (ana) | **24.17 ± 0.40** | 15.16 ± 0.44 | **+9.02** | +9.38 / +8.09 / +9.58 | **0.0026** | +2.5…+8.5 (tavan +12) | üst ucun 0.5 üstü, tavanın altı |
| karartma ort. | 26.72 ± 0.23 | 14.32 ± 0.76 | +12.40 | +13.15 / +11.62 / +12.42 | 0.0013 | +5…+13 | içinde |
| IR karartma | 22.38 ± 0.27 | 9.11 ± 0.33 | +13.27 | +13.75 / +12.75 / +13.30 | 0.0005 | 15–24 (mutlak) | içinde; tavan 27.88'in 5.3 altı |
| RGB karartma | 31.06 ± 0.32 | 19.53 ± 1.20 | +11.52 | +12.54 / +10.49 / +11.54 | 0.0026 | 23.5–30.5 (mutlak) | üst ucun 0.6 üstü; tavan 33.83'ün 2.8 altı |
| paket ort. | 21.62 ± 0.71 | 15.99 ± 0.92 | +5.64 | +5.61 / +4.56 / +6.73 | 0.012 | 0…+4 (keşifsel, kaynaksız) | üstünde |
| paket p30 / p50 | 22.71 / 20.54 | 18.59 / 13.39 | +4.12 / +7.15 | — | 0.027 / 0.017 | — | p50 tutma 0.587 (tavan 0.95) |
| foto ort. | 18.07 ± 0.40 | 15.41 ± 0.44 | +2.66 | +2.50 / +2.79 / +2.68 | 0.0010 | −1…+1 | üstünde (§3.2) |
| ↳ gürültü / bulanıklık | 1.83 / 9.10 | 2.52 / 8.14 | −0.70 / +0.96 | — | 0.059 / 0.15 | — | iki modaliteyi birden bozanlar: etki yok |
| ↳ sis / IR kontrast | 32.65 / 28.71 | 29.02 / 21.98 | +3.63 / +6.74 | — | 0.005 / 0.012 | — | tek modaliteyi bozanlar: büyük etki |
| **mPC** (korkuluk) | 21.12 ± 0.22 | 15.28 ± 0.39 | **+5.84** | +5.94 / +5.44 / +6.13 | 0.0012 | +0.8…+4.8 | üstünde |
| görülmemiş bozulma ort. | 19.26 ± 0.34 | 15.61 ± 0.60 | +3.65 | +3.54 / +3.38 / +4.03 | 0.0029 | — (ikincil) | eğitimde görülmeyen 6 bozulmada da kazanç var |
| **temiz** `val_map50` (korkuluk) | 35.03 ± **1.38** | 32.67 ± 0.52 | **+2.37** | +2.02 / **+3.85** / +1.22 | 0.094 | −1.0…+0.5 (tavan Δ̄ +3) | beklenti üstü, anlamsız (§3) |
| temiz mAP50:95 | 20.93 ± 0.67 | 19.90 ± 0.09 | +1.03 | +0.92 / +1.83 / +0.34 | 0.14 | — | — |
| yaygın sınıf (People+Car) AP50 | 70.81 ± 1.65 | 70.15 ± 0.67 | +0.67 | +1.78 / −1.08 / +1.30 | 0.53 | — | temiz kazancın yaygın sınıflarda karşılığı yok |
| People / Car AP50 | 62.98 / 78.64 | 63.41 / 76.88 | −0.43 / +1.76 | People s1 **−4.66** | 0.86 / 0.08 | — | §3.3 |
| Truck AP50 (tanı) | 29.51 ± 7.41 | 18.33 ± 4.58 | +11.18 | +8.84 / +16.43 / +8.28 | 0.051 | karara girmez | temiz fazlanın kaynağı |
| FPPI (temiz, ≥0.25) | 3.05 | 3.17 | −0.12 | — | 0.78 | — | bedel yok |
| D-ECE (temiz, preds) | 0.0625 | 0.0618 | +0.001 | 0.060 / 0.072 / 0.055 | — | > 0.10 ise rapor | bedel yok |
| `epoch_sure_sn` | 30.88 | 30.67 | +0.7 % | — | 0.37 | uyarı > 38.5 | bedel yok |
| `gecikme_ms` (L4) | 11.51 | 11.95 | −0.44 | — | 0.17 | — | bedel yok |
| `param_sayisi` | 4.362.434 | 4.362.434 | 0 | — | — | değişmemeli | OK |
| en iyi epoch | 77 / 93 / 92 | 75 / 90 / 100 | — | — | — | — | benzer |

**Değişiklik devreye girdi mi (plasebo denetimi):** `egitim/md_sayim.json`, 3 seed × 100 epoch: RGB sıfırlama oranı 0.1507 / 0.1505 / 0.1497,
IR 0.1500 / 0.1493 / 0.1503, ikisi birden 0. Ebeveynle bit-bit aynı sonuç yok. Veri imzaları (train 42dccdcb4dcf, val 601065cca201) ebeveynle aynı.

**Preds düzeyi (GF karşılaştırması için aynı boru hattı):** H01 DDIL 23.66 / temiz 34.50, taban 14.33 / 32.27. Preds düzeyi Δ̄(DDIL) = +9.33,
metrics.json ile uyumlu (güven ≥ 0.01 kesimi değerleri 0.3–0.8 puan düşürüyor; hata-analizi sayı kuralı).

## 2. Kartın TUT / ÖLDÜR koşulları (H01.md "Öldürme kuralı", birebir)

| koşul | ölçülen | sonuç |
|---|---|---|
| ÖLDÜR (i) Δ̄(karartma ort.) < +5.0 | +12.40 | tetiklenmedi |
| ÖLDÜR (ii) Δ̄(DDIL) < +1.3 | +9.02 | tetiklenmedi |
| ÖLDÜR (iii) Δ̄(temiz) < −1.0 | +2.37 | tetiklenmedi |
| ÖLDÜR (iv) s0 kapısı | s0: karartma +13.15 ≥ +3.0; temiz +2.02 ≥ −2.0; tavan yok (aşama 2 GEÇTİ) | tetiklenmedi |
| TUT 1: Δ̄(DDIL) ≥ +1.3 | +9.02 | ✔ |
| TUT 2: p < 0.05 ya da 3/3 seed Δ > 0 | p = 0.0026 **ve** 3/3 | ✔ |
| TUT 3: blok ≥ 7/10 ya da blok-bootstrap %95 GA alt sınırı > 0 | **9/10** **ve** GA [+6.36, +15.17] | ✔ (ikisi de) |
| TUT 4: Δ̄(mPC) ≥ 0 | +5.84 | ✔ |
| TUT 5: temiz koruma (Δ̄ ≥ −1.0) | +2.37 | ✔ |
| TUT 6: tavan bayrağı yok | (a) IR karartma en çok 22.57 ≤ 27.88 · (b) RGB karartma en çok 31.39 ≤ 33.83 · (c) p50 tutma en çok 0.607 ≤ 0.95 · (d) Δ̄ DDIL +9.02 ≤ +12 (seed en çok +9.58) · (e) Δ̄ temiz +2.37 ≤ +3 | ✔ kart tanımıyla. **Not:** (e) seed başına okunursa s1 +3.85 aşıyor → §3.1 |

**Blok tablosu** (DDIL = 4 DDIL senaryosunun blok mAP50 ortalaması, preds düzeyi, seed ortalaması; `results/analysis/tahlil_h01.json`):

| blok | B01 | B02 | B03 | B04 | B05 | B06 | B07 | B08 | B09 | B10 | pozitif |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H01 − taban, DDIL | +7.1 | +16.9 | +8.7 | +26.9 | +14.8 | +16.2 | +10.0 | +8.4 | +16.0 | −1.4 | **9/10** |
| H01 − taban, karartma | +1.2 | +25.2 | +9.2 | +36.1 | +18.8 | +24.0 | +11.0 | +12.0 | +23.2 | −1.9 | 9/10 |
| H01 − taban, paket | +13.0 | +8.5 | +8.2 | +17.6 | +10.8 | +8.4 | +8.9 | +4.8 | +8.8 | −1.0 | 9/10 |
| H01 − taban, temiz | 0.0 (eşit) | +0.3 | +0.7 | +0.9 | +0.1 | +6.3 | +8.5 | +1.8 | +2.9 | +0.6 | 9/10 |
| H01 − GF, DDIL | −19.7 | −10.1 | −4.0 | −2.3 | −4.4 | −12.8 | +2.6 | −1.3 | +7.2 | −0.9 | 2/10 |

Blok-bootstrap (1.000, rng 0, aynı blok örneği tüm seed ve senaryolarda): H01 − taban DDIL ort +9.60, SD 2.18, GA [+6.36, +15.17];
karartma +13.43, GA [+7.99, +23.27]. **Val farkı ≥ 5 puan** olduğu için ONCELIK §7'deki "val'e özgü olabilir" notu DDIL ve karartma için gerekmiyor.
Temiz farkı (+2.4) bu eşiğin altında: "val'e özgü olabilir" notu temiz için geçerli.

## 3. Kırmızı bayrak taraması

### 3.1 Aşama 3 İHLAL — s1 temiz 36.27 > 35.67 (tavan (e) vekili)

**Ne oldu?** Beklenti.json aşama 3 `ikincil_aralik`, kartın (e) tavanını "taban 3-seed ortalaması + 3 = 35.6685" sabit sınırına çevirmiş ve her koşuma
ayrı uygulamış. Aynı dosyanın `aciklama`'sı bunun bilinçli olarak "ortalamaya göre daha sıkı" bir vekil olduğunu yazıyor. Kartın kendi tanımı (Δ̄)
`ozel_kurallar`'da ayrı denetlendi ve geçti (+2.37 ≤ 3). İkisi de koşumdan önce yazıldı. Yani burada sonradan yorum seçilmiyor.

**Şefin hipotezi ("s1'in kendi tabanı 32.42 hesaba katılmadı, salt uygulama farkı") tutmuyor.** Seed-eşli okumada fark daha büyük:
Δ_s1 = 36.27 − 32.42 = **+3.85**. Kartın s0 kapısı tavanları seed başına uyguladığı için seed başına okuma da meşru. Bu okumayla s1 tavanı aşıyor.
Dolayısıyla İHLAL bir ölçüm sinyali ve kartın öngördüğü teşhis gerekiyordu. Teşhis yapıldı:

| hata hipotezi | ölçülebilir test | sonuç |
|---|---|---|
| Değerlendirme hatası (Colab/L4 boru hattı) | s1 best.pt'leri yerelde (GTX 1650) yeniden değerlendirildi (`scripts/analysis/kos_h01_ezber.sh`) | H01 s1 temiz **36.270** (Colab 36.271), IR karartma 22.071 (22.067). Taban s1 32.416 (32.416). **Cihazdan bağımsız, birebir.** Dışlandı |
| Değişiklik devreye girmedi ya da doğrulayıcıya sızdı | `md_sayim.json` sayaçları; dumandaki doğrulayıcı sayacı | 300 epochta RGB/IR ≈ 0.150 / 0.150, ikisi 0. Dumanda doğrulayıcıda 96 görüntüde sıfırlanmış modalite 0 (günlük 1. tur uygulama satırı). Dışlandı |
| Kanal sırası | birim test (duman): çatal fonksiyonlarıyla 0:3 = R,G,B, 3 = IR (bayt eşit); karartma tutma oranları | Sıra yanlış olsaydı eğitimdeki sıfırlamalar değerlendirmedeki tam karartmalarla örtüşmez, en az bir karartma senaryosunda kazanç küçük kalırdı. Ölçülen: ikisinde de büyük (IR karartma +13.3, tutma 0.28 → 0.64; RGB karartma +11.5, tutma 0.60 → 0.89). Dışlandı |
| Sızıntı / val'e uyum | (1) görülmüş sahne değerlendirmesi: train420 (train'den 420 kare, teşhis §8), 6 best.pt; (2) senaryo deseni | (1) H01 train420'de **75.97**, taban **79.11** → **Δ = −3.14** (seed −3.82 / −2.11 / −3.50; 6 sınıfın hepsinde düşüş, People −1.1 … Truck −5.0). Sızan ya da val'e uyan bir model görülmüş sahnede düşmez. (2) Kazanç yalnız tek modalitenin kaybolduğu ya da bozulduğu senaryolarda var (karartma, paket, sis, IR kontrast). İki modaliteyi birden bozan senaryolarda yok (gürültü −0.70, bulanıklık +0.96, p 0.06 / 0.15). Küresel bir sızıntı bütün senaryoları birlikte kaldırırdı. Dışlandı |
| Nadir sınıf varyansı | temiz Δ'nın sınıf katkı ayrışımı (ΔAP/6), Truck TIDE (`results/analysis/h01_temiz_mekanizma.json`) | Preds düzeyi temiz Δ̄ +2.23'ün **+1.73'ü (%78) Truck'tan** geliyor (s1: +3.59'un +2.56'sı). Truck val'de 37 nesne. Doğru Truck tespiti 6/6/5'ten 8/11/7'ye çıkıyor (seed başına +2…+5 nesne). Truck → Car karışıklığı 23/20/15'ten 20/17/18'e iniyor. Truck dışı 5 sınıfın katkısı +0.49 / +1.03 / −0.03. Yaygın sınıflarda (People+Car) Δ̄ +0.67, p 0.53, s1'de **−1.08**. **Kök neden bu** |

**Yorum:** İHLAL'in kaynağı, H01'in temiz seed varyansını artırması (σ 1.38, tabanda 0.52) ve s1'de nadir bir sınıfın yukarı sapması.
Kartın endişe ettiği arıza türleri (sızıntı, kanal sırası, değerlendirme hatası) ölçümle dışlandı. Kart tanımıyla (Δ̄) tavan aşılmadı.
Bu yüzden İHLAL TUT'u engellemiyor. Eşik gevşetilmedi: Δ̄ tanımı koşumdan önce kayıtlı. Seed başına okumada İHLAL olduğu da açıkça yazıldı.
**Makale için:** temiz kazanç (+2.4, p = 0.094) iddia edilmez. "Temiz performans korundu (Δ̄ ≥ −1.0)" denir. Truck kaynaklı sapma dipnotta verilir.

### 3.2 Beklenti üstü ama tavan altı sonuçlar (arıza alarmı değil, mekanizmayla açıklanıyor)

- **DDIL +9.02** (üst uç +8.5) karartma ve paketin toplamından geliyor. Karartma beklenti içinde (+12.40 ∈ [+5, +13]). Fazlalık paketten (+5.64, aralık
  0…+4 kaynaksız ve keşifsel yazılmıştı). Paket kaybı tek modalitenin dilim düzeyinde kaybı olduğu için, tam-modalite sıfırlamasının kısmi kayba
  aktarılması kartın mekanizmasıyla uyumlu.
- **Foto +2.66** (aralık ±1): kazanç tamamen tek modaliteyi bozan iki senaryodan (sis RGB'yi, IR kontrast IR'yi bozuyor; H03.md de bunu böyle
  sınıflandırıyor). İki modaliteyi birden bozan gürültü ve bulanıklıkta kazanç yok. Desen mekanizmanın öngördüğü gibi. Kart beklentisi bu ayrımı yapmamıştı.
- **RGB karartma 31.06** (üst uç 30.5): IR-only'nin 31.83'ünün 0.8 altında, tavanın (33.83) 2.8 altında. Tek-ağ dual'in IR yolu, IR-only modeline
  neredeyse yaklaştı. Kaynak (1)'in "güçlü modalite +5" değeri FLIR/mAP50:95 üzerinde ölçülmüştü, bizde +11.5. Taban burada çok düşük başladığı için
  (tutma 0.60) daha fazla iyileşme payı vardı.
- Bu sonuçların hiçbiri "görülmemiş kadar iyi" değil: hepsi eğitimsiz geç-füzyonun **altında** (§4). Literatür dışı bir başarı gibi okunacak bir değer yok.

### 3.3 İkincil metrik bedelleri (M7, I-grubu)

- Süre, gecikme, parametre, FPPI ve D-ECE'de bedel yok.
- **Temiz seed varyansı arttı** (σ 1.38, tabanda 0.52; People AP σ 3.5, tabanda 0.9; s1'de People −4.66). Ortalama bir bedel değil, ama
  H02/H03'ün ebeveyni H01 olduğu için **temiz koruma kuralı (Δ̄ ≥ −1.0) ve temiz tavanı (+3) artık daha gürültülü bir ebeveyne göre ölçülecek.**
  Tek seed temiz farkının σ'sı ≈ √(1.38² + σ_H02²) ≈ 1.5–2. H02/H03 s0 kapısındaki Δ_s0(temiz) ≥ −2.0 eşiğinin, gerçek etki sıfırken
  rastgele tetiklenme olasılığı ≈ %9–15 (normal yaklaşım; H02 σ'sı 0.5 ile 1.4 arasında varsayıldı). Kural değiştirilmez (ön-kayıt). Şefe risk notu olarak iletilir (§5).
- Görülmüş sahnede (train420) −3.14: dropout, görülmüş sahnelere uyumu düşürüyor. Bu, görülmemiş sahnedeki temiz farkın düzenlileştirme yönünde olduğunu
  gösteriyor (genelleme oranı val/train420: H01 0.46, taban 0.41). Ancak temiz val farkı istatistiksel olarak anlamlı değil ve çoğu nadir sınıftan
  geliyor. "Dropout sahne genellemesini iyileştirir" cümlesi **kanıtlanmadı**, yalnız tutarlı bir gözlem. Makalede iddia olarak değil, gözlem olarak yazılabilir.

### 3.4 Usul ve araç bayrakları

- **GF geç donduruldu (M1 sapması):** ONCELIK §2, GF satırının ilk K4 koşumundan *önce* dondurulmasını istiyordu. Hesap bu tahlilde yapıldı.
  Etkisi sınırlı: girdiler yalnız K3 tek-modalite preds'leri (H01'den bağımsız), tanım (∪, NMS IoU 0.7, ≤ 300, güven ≥ 0.01) önceden yazılı,
  serbest parametre yok, val'de ayar yapılmadı. K3.5'in bilinen değerleri birebir tuttu: temiz 32.17 (30.39 / 32.62 / 33.48), IR karartma 25.44,
  RGB karartma 31.41. Beyan edilir. Dosya adı orkestratör isteğine göre `results/gec_fuzyon_tabani.json` (ONCELIK'te `gec-fuzyon-taban.json` yazıyordu).
- **`leaderboard.py` p-değeri hatası:** scipy'siz Python'da (uv cpython-3.11) yedek t yaklaşımı df = 2'de çok yanlış: H01 DDIL için p = 0.082 verdi,
  doğrusu 0.0026. `leaderboard-ddil.md` scipy'li `env/.venv` ile yeniden üretildi. Önceki `leaderboard.md` hangi Python'la üretildiyse p'leri yeniden
  doğrulanmalı. Betik düzeltmesi (scipy yoksa uyarı ya da `math` tabanlı tam t dağılımı) şefin işi.
- `leaderboard-ddil.md` 1. satırı `yolov8_dual_kalib` (lit8020 bölmesi, GEÇERSİZ koşum, n = 1). Sahne/val ile karşılaştırılamaz. Tabloyu okuyan dikkate almamalı.

## 4. Geç-füzyon (GF) karşılaştırması — ONCELIK §2

**Donduruldu:** `results/gec_fuzyon_tabani.json` (`scripts/analysis/gec_fuzyon.py`; girdi preds sha256 kayıtlı). İkincil WBF için `ensemble_boxes`
env'de yok. ensemble_boxes 1.0.9 `weighted_boxes_fusion` mantığı (eşit ağırlık, iou_thr 0.55, conf_type avg) betikte yeniden yazıldı ve öyle beyan edildi.

Preds düzeyi, seed ortalaması (mAP50):

| kol | temiz | RGB kar. | IR kar. | p30 | p50 | gürültü | bulanık | sis | IR kontr. | **DDIL** | karartma | paket | foto | mPC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RGB-only | 25.43 | 0.00 | 25.43 | — | 12.31 | — | — | — | — | 12.72 | 12.72 | 12.72 | 12.54 | 12.63 |
| IR-only | 31.41 | 31.41 | 0.00 | — | 17.90 | — | — | — | — | 17.12 | 15.71 | 18.53 | 12.83 | 14.97 |
| taban dual | 32.27 | 18.83 | 7.64 | 18.01 | 12.84 | 2.14 | 7.34 | 28.17 | 20.77 | 14.33 | 13.24 | 15.43 | 14.60 | 14.47 |
| **GF ∪+NMS** | 32.17 | 31.41 | 25.44 | 25.07 | 26.58 | 4.25 | 8.37 | 31.18 | 26.05 | **27.13** | 28.43 | 25.83 | 17.46 | 22.30 |
| GF WBF | 33.01 | 31.28 | 24.74 | 25.59 | 26.17 | 4.22 | 8.60 | 31.53 | 25.95 | 26.95 | 28.01 | 25.88 | 17.57 | 22.26 |
| **H01** | **34.50** | 30.74 | 22.06 | 22.00 | 19.86 | 1.09 | 8.36 | 32.05 | 27.33 | **23.66** | 26.40 | 20.93 | 17.21 | 20.44 |

Muhafazakâr kural (ONCELIK §2): DDIL'de güçlü olan ∪+NMS (27.13 > 26.95), etiket ona göre verildi.

| ölçüt | değer | not |
|---|---|---|
| δ DDIL = H01 − GF(∪+NMS) | **−3.46** (seed −0.88 / −5.54 / −3.98) | WBF'ye karşı −3.29 |
| blok (H01 − GF, DDIL) | **2/10** pozitif (B07 +2.6, B09 +7.2) | bootstrap GA **[−9.17, −0.61]**, P(Δ ≤ 0) = 0.995 |
| **GF etiketi** | **GF-ALTI** (δ ≤ −1.3) | Kart: etiket TUT/ÖLDÜR'ü değiştirmez. H01 bir **katkı değil, güçlü taban koludur** |
| δ karartma / paket / foto / mPC | −2.03 / **−4.90** / −0.25 / −1.86 | kalan açığın ağırlığı paket kaybında (p50 −6.7) |
| δ temiz | **+2.34** (blok 7/10, GA [+0.52, +3.45]) | "temiz ≥ GF temiz − 1.0" koşulu sağlanıyor |
| ρ DDIL = (H01 − taban)/(GF − taban) | **0.73** (+9.33 / +12.80) | |
| ρ karartma | **0.87** (+13.17 / +15.19); RGB kar. 0.95, IR kar. 0.81 | tam kayıpta açığın çoğu kapandı |
| ρ paket | 0.53 (+5.50 / +10.40) | kısmi kayıpta açığın yarısı açık |
| ρ foto / mPC | 0.91 / 0.76 | |
| ρ temiz | tanımsız (GF − taban = −0.11 ≈ 0) | |

**Okuma:** Tek-ağ dual'e modalite-dropout eklemek, eğitimsiz geç-füzyonla arasındaki DDIL açığının ≈ %73'ünü kapatıyor. Tam modalite kaybında
(karartma) GF'ye çok yaklaşıyor (RGB karartmada fark 0.7). Kısmi (dilim) kayıpta GF hâlâ belirgin üstün (p50: 26.6 ve 19.9). GF iki ağ çalıştırıyor
(6.01 M parametre, 2 × 8.9 ms). H01 tek ağ (4.36 M, 11.5 ms). Temizde H01, GF'nin 2.3 puan üstünde (iki taraf aynı preds boru hattında).

## 5. Sonraki tur önerisi — H02 / H03 (ONCELIK §2.4 rota kuralı ve §5 karar ağacı)

1. **Karar ağacı adım 3 (H01 TUT):** H02 başlar. Rota kuralı (§2.4) H02 bittikten sonra uygulanıyor. Bilgi olarak bugünkü durum: en iyi tek-ağ
   varyantı (H01) DDIL'de **GF-ALTI**, ama **ρ_DDIL = 0.73 ≥ 0.5**, yani kural şu anki verilerle tetiklenmiyor.
2. **Hata kütlesi hâlâ nerede?** GF'ye kalan DDIL açığı (−3.46) bileşenlerine ayrıldığında: paket −4.90 (p50 −6.72, p30 −3.07), karartma −2.03
   (IR karartma −3.38, RGB karartma −0.67). Yani açığın yaklaşık 2/3'ü **kısmi (dilim) kayıpta**. Bu, H02'nin (uzamsal güvenilirlik kapısı) doğrudan
   hedefi (Z2) ve H02 kartının "paket +1…+5" beklentisiyle örtüşüyor. **H02 öncelikli.** GF'yi DDIL'de yakalamak için H02'nin H01'e göre ≈ +3.5
   kazanması gerekir. Bu, H02 kartının beklenti aralığının (0…+3.5) üst ucu. Dürüst beklenti: H02 büyük olasılıkla GF-EŞİT'e yaklaşır, GF-ÜSTÜ zor.
3. **H03:** Hedeflediği Z3 açığı (asimetrik fotometrik: sis, IR kontrast) H01 ile büyük ölçüde kapandı. Preds düzeyinde H01 sis 32.05 / GF 31.18,
   IR kontrast 27.33 / 26.05, foto ρ = 0.91. H03'ün kendi kazanç beklentisi (mPC +0.7, MDE 1.2'nin altında) daha da zayıfladı. Değeri esasen
   **H02'nin karşı-olgusal kolu** olmasından geliyor ("uzamsal mı, küresel mi?"). Bütçe kuralı (§5.3) H03'ü tam koşmaya izin veriyor (aşağıda).
   Önerim: H03'ün ayrışma rolü kaybolmasın diye kuralın izin verdiği tam koşum uygulansın. Ama kart sonucu "ÖLDÜR (etkisiz)" çıkarsa bu beklenen
   bir sonuç, arıza değil. Şef H03'ü yalnız s0'a (keşifsel) düşürmeyi düşünürse ayrışma testi n = 1'de kalır. Bunu yazıyorum, karar şefte.
4. **MDE değerleri (formül önceden yazılı, H02/H03 başlamadan beklenti.json'a girer):**
   - MDE_DDIL (H02) = max(1.3, 3.04 · σ_DDIL(H01) = 3.04 · 0.395 = 1.20) = **1.3**
   - MDE_mPC (H03) = max(1.2, 3.04 · σ_mPC(H01) = 3.04 · 0.222 = 0.67) = **1.2**
   - Ebeveyn H01 s0 değerleri (s0 kapıları için): DDIL 24.4579, paket ort. 22.2969, temiz 35.2844, mPC 21.3761, foto ort. 18.2943,
     karartma ort. 26.6190, `epoch_sure_sn` 30.74, `gecikme_ms` 11.09 (`runs/20261207-044840_yolov8_dual_md_s0/metrics.json`).
5. **Risk notu (kural değişikliği DEĞİL):** H01'in temiz σ'sı 1.38. H02/H03'te Δ_s0(temiz) ≥ −2.0 kapısı ve Δ̄(temiz) ≥ −1.0 koruması daha gürültülü
   bir ebeveyne göre ölçülecek. Temiz koruma gerekçesiyle bir ÖLDÜR çıkarsa, tahlilde ilk bakılacak yer sınıf katkı ayrışımı olur
   (`scripts/analysis/h01_temiz_mekanizma.py` deseni: Truck/People seed sapması mı?). Eşik değişmez.
6. **H01'in makaledeki rolü:** "aynı artırımla eğitilmiş taban" (H02/H03 ebeveyni) ve güçlü kol. Katkı cümlesi H01'e dayanamaz (GF-ALTI;
   modalite-dropout literatürde yerleşik, hata-analizi §7 Z1). Başarısız denemeler tablosu için öğrenilen cümle §6'da.

## 6. Bütçe görüşü

- H01 gerçek maliyeti: kuyruk 10.454 s ≈ **2.9 L4-sa** (plan ≤ 3.0). Harcanan ≈ 19.9 / 45 L4-sa (orkestrasyon_durumu 2026-12-07 10:50).
- Şu an koşan k3-cft-v2 ≈ 13.6 L4-sa → bittiğinde ≈ 33.5. **Kalan ≈ 11.5 L4-sa ≥ 7.3** → ONCELIK §5.3'e göre **H02 tam + H03 tam** (6.3).
  Sonrasında K5 yedeği ≈ 5.2. Bu, finalist çiftini 5 seed'e çıkarmaya (≈ 2.0) yetiyor. K5 test değerlendirmesi yerelde yapılırsa L4 harcamaz.
- Durma kuralı (topic.md: art arda 2 turda mPC'de ebeveyne göre < +1.0): tur 1'de mPC +5.84 → sayaç sıfır.
- En verimli harcama: H02 (DDIL'e özgü boşluk, GF açığının 2/3'ü). H03 ikinci sırada ve rolü ayrışma testi.

## 7. Öğrenilen (başarısız denemeler / günlük için)

"Tam modalite sıfırlamalı dropout (p_d = 0.30), tek-ağ orta-füzyon dual'in modalite kaybındaki çöküşünü büyük ölçüde onarıyor: DDIL +9.0,
karartma +12.4, temiz korunuyor. Eğitimde görülmeyen kısmi (dilim) kayba da +5.6 aktarıyor. Yine de eğitimsiz geç-füzyonun altında kalıyor
(δ = −3.5; açığın %73'ü kapandı). Kalan açık esas olarak kısmi kayıpta. Temizdeki +2.4 anlamlı değil ve nadir bir sınıftan (Truck) geliyor."

## 8. Arıza tablosu satır önerisi (günlük)

| Tarih | Belirti | Hipotez | Teşhis yöntemi | Kök neden | Düzeltme | Etkilenen koşumlar |
|---|---|---|---|---|---|---|
| 2026-12-07 | k4-h01 aşama 3 İHLAL: s1 `val_map50` 36.27 > 35.67 (tavan (e) vekili, taban ort. + 3). Seed-eşli Δ_s1 +3.85 | değerlendirme hatası · dropout doğrulayıcıya sızması / devreye girmemesi · kanal sırası · val sızıntısı · nadir sınıf varyansı | yerel yeniden değerlendirme (36.270 = Colab 36.271) · `md_sayim.json` sayaçları · senaryo deseni (yalnız tek-modalite senaryolarında kazanç) · train420 görülmüş sahne (H01 −3.14) · sınıf katkı ayrışımı + Truck TIDE | Kod/veri hatası yok. Temiz Δ'nın %78'i Truck'tan (37 nesne). H01 temiz seed varyansı 2.7 kat. Kartın Δ̄ tanımıyla tavan aşılmadı (+2.37) | Eşik değişmedi. Temiz kazanç iddia edilmeyecek. H02/H03 tahlilinde temiz kuralları için sınıf ayrışımı ilk kontrol | Yok (3 koşum geçerli) |

## 9. Tekrar üretim

```
PY=env/.venv/Scripts/python.exe          # scipy'li; -I ile PYTHONIOENCODING yok sayılır → -X utf8
$PY -I -X utf8 scripts/analysis/gec_fuzyon.py --ws .                       # → results/gec_fuzyon_tabani.json (GF ∪+NMS + WBF, dondurulmuş)
$PY -I -X utf8 scripts/analysis/tur_tahlil.py --ws . --etiket H01 \
   --varyant 20261207-044840_yolov8_dual_md_s0,20261207-054530_yolov8_dual_md_s1,20261207-064208_yolov8_dual_md_s2 \
   --ebeveyn 20261206-145017_yolov8_dual_s0,20261206-170559_yolov8_dual_s1,20261206-192142_yolov8_dual_s2 \
   --cikti results/analysis/tahlil_h01.json                                 # blok, blok-bootstrap (1.000, rng 0), GF etiketi, ρ (≈25 dk CPU)
$PY -I -X utf8 scripts/analysis/h01_temiz_mekanizma.py --ws .              # → results/analysis/h01_temiz_mekanizma.json (sınıf katkısı, Truck TIDE, D-ECE)
bash scripts/analysis/kos_h01_ezber.sh                                     # train420 + yerel val yeniden değerlendirme (best.pt → cache/analysis/agirlik/)
$PY -I tools/leaderboard.py --kok . --metrik val_map50_ddil_ort --yon max --baseline yolov8_dual --md results/leaderboard-ddil.md
```
H02/H03 için aynı `tur_tahlil.py` (`--varyant` H02 koşumları, `--ebeveyn` H01 koşumları) kullanılabilir. GF satırı dondurulmuş dosyadan okunur ve değişmez.
