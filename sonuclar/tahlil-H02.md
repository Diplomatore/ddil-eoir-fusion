# Tur Tahlili — K4 · Kart H02 (uzamsal güvenilirlik kapısı, P3/P4/P5) · ERKEN DURDURMA (s0 kapısı)

*deney-tahlilci · 2026-12-08 · Mod 2 (K4c). Split: sahne/val (420 kare). **Test kümesine bakılmadı.** Koşum başlatılmadı. Yalnız metrics.json ve
`degerlendirme/kapi_ozet.json` okundu. n = 1 olduğu için preds düzeyi blok/bootstrap ve GF hesabı yapılmadı (şefin talimatı, kart buna izin veriyor).*

Girdiler: `hipotezler/H02.md` (ön-kayıt), `kuyruk/k4-h02.beklenti.json` (MDE_DDIL = 1.30), `sonuclar/beklenti-k4-h02-asama2.md` (**İHLAL**, kuyruk aşama 2'de durdu),
`sonuclar/beklenti-ozel-k4-h02-asama2.md` (GEÇTİ), `hipotezler/ONCELIK.md` §2.4 / §6, `sonuclar/tahlil-tur1.md` (H01).
Koşumlar: duman `20261208-051431_yolov8_dual_kapi_duman_s0` (karara girmez), **karar** `20261208-051836_yolov8_dual_kapi_s0`.
Ebeveyn: H01 s0 `20261207-044840_yolov8_dual_md_s0`. Tanı referansı: taban dual s0 `20261206-145017_yolov8_dual_s0`.
Entegrasyon: `k4-h02_sonuc.zip` → `sonuclar/_gelen/k4-h02/`. İki koşum klasörü `runs/` altına, 5 kapı raporu `sonuclar/` altına kopyalandı (önceden yoktular, üzerine yazma olmadı).

## 0. Özet kutusu

| | |
|---|---|
| **Karar (öneri)** | **ÖLDÜR (n = 1, erken durdurma)**. Öldürme kuralı (v) tetiklendi: s0 kapısının iki koşulu tutmadı (Δ_s0 DDIL ≥ +0.5 ve Δ_s0 paket > 0) |
| Ana metrik | `val_map50_ddil_ort` H02 s0 **22.34** ← H01 s0 24.46. **Δ_s0 = −2.12** (H01 3-seed σ_DDIL 0.39; fark gürültünün çok dışında) |
| Hedef hata (paket) | paket ort. 18.18 ← 22.30, **Δ_s0 = −4.11** (p30 −3.42, p50 −4.80). Kart beklentisi **+1…+5**. Sonuç beklentinin **tersi** |
| Mekanizma metriği | P3 · p50 kayıp/sağlam kapı ağırlığı oranı **0.988** (ön-kayıtlı beklenti < 0.5) → **mekanizma doğrulanmadı**. Kapı kayıp dilimleri ayırt etmiyor |
| Korkuluklar | temiz −0.27 (≥ −2.0 ✔), karartma −0.13, foto +0.04, bozulma ort. (mPC) **−1.04** |
| Maliyet | `epoch_sure_sn` 31.86 (H01 × 1.04 ✔), `gecikme_ms` **13.22** (hedef ≤ 13.1 → **UYARI**; öldürme sınırı 1.5 × 11.09 = 16.6 aşılmadı), param 4.49 M (beklenen) |
| Kırmızı bayrak | 2: (1) beklentinin tersi (paket −4.1); mekanizması §2'de açıklandı, arıza işareti yok → İNCELE gerekmiyor. (2) gecikme hedef aşımı (+0.12 ms, ölçüm gürültüsü ±0.4) |
| Rota (§2.4) | **Tetiklenmedi.** En iyi YOLOv8n tek-ağ H01: GF-ALTI ama ρ_DDIL 0.73 ≥ 0.5. (CFT Kol A GF-EŞİT.) ONCELIK §6'nın önceden yazılı koşulu ise **gerçekleşti**: dilim-modu dropout kartı aday |

## 1. Ölçüm okuması (metrics.json, s0-eşli, n = 1; şefin okuması doğrulandı)

| metrik | H02 s0 | H01 s0 | Δ_s0 | dual s0 (tanı) | H02 − dual | H01 − dual | H02'nin koruduğu pay |
|---|---|---|---|---|---|---|---|
| **DDIL ort.** | **22.34** | 24.46 | **−2.12** | 15.08 | +7.26 | +9.38 | %77 |
| paket ort. | 18.18 | 22.30 | **−4.11** | 16.69 | +1.49 | +5.61 | **%27** |
| ↳ p30 / p50 | 19.85 / 16.51 | 23.28 / 21.32 | −3.42 / −4.80 | 20.21 / 13.16 | — | — | — |
| ↳ p50 tutma | 0.472 | 0.604 | −0.13 | 0.40 | — | — | — |
| karartma ort. | 26.49 | 26.62 | −0.13 | 13.47 | +13.02 | +13.15 | **%99** |
| ↳ IR / RGB karartma | 21.00 / 31.98 | 22.49 / 30.75 | −1.49 / +1.23 | 8.73 / 18.21 | — | — | — |
| foto ort. | 18.33 | 18.29 | +0.04 | 15.79 | +2.54 | +2.50 | ≈%100 |
| ↳ gürültü / bulanıklık | 0.53 / 11.33 | 2.36 / 8.99 | −1.83 / +2.34 | — | — | — | — |
| mPC (`val_map50_bozulma_ort`) | 20.34 | 21.38 | **−1.04** | — | — | — | — |
| görülmemiş bozulma ort. | 18.28 | 19.63 | −1.35 | — | — | — | — |
| **temiz** `val_map50` | 35.01 | 35.28 | −0.27 | 33.26 | — | — | — |
| People / Car AP50 | 64.89 / 78.95 | 63.86 / 78.75 | +1.02 / +0.20 | — | — | — | — |
| FPPI temiz / p50 | 3.19 / 0.61 | 3.25 / 1.11 | −0.06 / −0.50 | — | — | — | — |

**Gürültü düzeyi (H01, n = 3):** σ DDIL 0.39, paket 0.71, karartma 0.23, temiz 1.38. Tek-seed fark σ'sı ≈ σ·√2: DDIL −2.12 ≈ −3.8σ, paket −4.11 ≈ −4.1σ.
Karartma (−0.13) ve foto (+0.04) farkları gürültü içinde. Kayıp **yalnız dilim kaybında** ve onu içeren DDIL ortalamasında.

## 2. Teşhis — kapı neden açık kalıyor: uygulama hatası mı, sinyal yokluğu mu?

**Uygulama hatası hipotezi zayıf. Ölçülen dört kanıt:**
(a) Özdeşlik testi Colab tam koşumunda da bit-eşit (eval ve train maks fark 0.0, `egitim/kapi_ozdeslik.json`). Kapı doğru katmanlara (21/22/23, f = [6,16] / [8,18] / [10,20]) takılmış, ek param 129.174.
(b) Dropout iki kolda birebir aynı: `md_sayim.json` RGB 0.1507 / IR 0.1500 / ikisi 0, 100 epoch (H01 s0 ile aynı sayılar). Tek değişken korunmuş.
(c) Kapı plasebo değil, öğrenmiş. Temizde bile w ≠ 1 (P5'te RGB 0.64 / IR 0.81). Tam karartmaya güçlü tepki veriyor: IR karartmada w_IR P4/P5'te **0.38 / 0.36** (temiz 0.93 / 0.81, oran 0.41 / 0.44).
RGB karartmada w_RGB P5'te 0.40 (temiz 0.64). Gürültüde P5 w_RGB 0.37.
(d) Bozulma sürümü ve seed iki değerlendirmede aynı (`bozulma-v1`, seed 0). Yerel birim testte, dilim kaybıyla eğitilen oyuncak görevde aynı modül ölü bölgeyi ayırt ediyordu (oran 0.12–0.16; günlük, H02 uygulama satırı).
Yani modülün kapasitesi var.

**Sinyal yokluğu hipotezi ölçümle destekleniyor.** Eğitimde yalnız tam-modalite sıfırlama görüldü. Kapı bu yüzden **kare düzeyinde** bir "ölü modalite" algılayıcısı öğrenmiş, kuralı da büyük alıcı alanlı P4/P5'e yerleştirmiş.
P3'te tam karartmaya bile tepki zayıf (IR karartma w_IR 0.90, temiz 0.95). %30–50 şerit kaybında kare düzeyindeki imza tetiklenmiyor.
p50'de w_IR P5'te 0.745: temize (0.805) yakın, karartmadan (0.356) uzak. Hücre düzeyinde de ayrım yok:

| p50, düşen modalitenin kayıp/sağlam w oranı | P3 (s8) | P4 (s16) | P5 (s32) |
|---|---|---|---|
| RGB düştü (221 kare) | 0.86 | 0.90 | 0.99 |
| IR düştü (199 kare) | **1.10** (kayıp şeritte ağırlık daha yüksek) | 0.84 | 0.96 |
| havuz (kart metriği P3) | **0.988** | 0.87 | 0.97 |

p30'da aynı desen görülüyor (havuz 0.99 / 0.89 / 0.97). Bu, ONCELIK §6'da (satır ~207) önceden yazılan tahminin kendisi: kapı **genellemiyor**, çünkü dilim kaybı eğitimde yok.
Kart da hipotezin asıl sınanan kısmının bu genelleme olduğunu yazıyordu.

**Beklentinin tersi (paket −4.1) neden?** Önerilen açıklama "kısa yol" (sınanmadı): H02 tam kaybı çarpımsal kapıyla, kare düzeyinde çözüyor. Karartma kazancının %99'u korunuyor.
H01'de aynı iş sonraki C2f katmanlarının sıfır-bölge dayanıklılığıyla yapılıyordu ve bu dayanıklılık kısmen dilim kaybına aktarılıyordu (H01 ρ_paket 0.53).
H02'de kapı bu baskıyı üstlenince dilim kaybına aktarım kayboluyor: paket kazancının yalnız %27'si kalıyor.
Destekleyen gözlemler: kayıp DDIL içinde yalnız pakette; p50 tutma 0.60 → 0.47 (dual 0.40); FPPI p50 1.11 → 0.61 (daha az tespit, daha düşük duyarlılık).
**Ayırt edici test (≈0 L4, yerel, isteğe bağlı, karar dışı):** H02 best.pt'de çıkarım-zamanı w ≡ 1 sabitleme.
p50 H01'e yaklaşırsa kapının kendisi şeritlerde zarar veriyor demektir. Değişmezse aşağı akış dayanıklılığı yitirilmiş demektir.
Kâhin maske (kayıp şeritte w_düşen = 0) de kapı yolunun üst sınırını verir. İkisi de kararı değiştirmez.

**Ölçüm notu:** P3'te 16 satırlık şerit 2 hücre satırına denk geliyor ve öznitelik alıcı alanı şerit sınırını bulandırıyor. Bu yüzden P3 oranı yapısal olarak 1'e doğru çekilmiş olabilir.
Ama P4'te de oran 0.84–0.90 ve karar çıktı metriğiyle (paket mAP) verildi. Mekanizma metriğinin katman seçimi kararı etkilemiyor.

## 3. Kartın kuralları (H02.md, birebir)

| koşul | ölçülen | sonuç |
|---|---|---|
| s0 kapısı: Δ_s0(DDIL) ≥ +0.5 | −2.12 | ✘ |
| s0 kapısı: Δ_s0(paket ort.) > 0 | −4.11 | ✘ |
| s0 kapısı: Δ_s0(temiz) ≥ −2.0 | −0.27 | ✔ |
| s0 kapısı: tavan bayrağı yok | (a) tutma p30/p50 0.57/0.47 ≤ 0.95 · (b) IR kar. 21.00 ≤ 27.88, RGB kar. 31.98 ≤ 33.83 · (c) Δ DDIL −2.12 ≤ +8 · (d) Δ temiz −0.27 ≤ +3 | ✔ |
| s0 kapısı: `epoch_sure_sn` ≤ 1.5 × H01 s0 (46.1) | 31.86 | ✔ |
| **ÖLDÜR (v) s0 kapısı geçilemedi** | iki koşul ✘ | **tetiklendi** |
| ÖLDÜR (iv) gecikme > 1.5 × H01 | 13.22 ≤ 16.6 | tetiklenmedi (kart hedefi 13.1 aşıldı → UYARI) |
| Mekanizma (kayıp/sağlam < 0.5) | 0.988 | **doğrulanmadı** |

Bayrak taraması: bit-aynı sonuç yok (plasebo değil). n = 1 ama kart erken durdurmayı n = 1'de ön-kayıtla tanımlıyor (YETERSİZ değil).
Beklentinin tersi var ama mekanizma ölçümle açıklanıyor (§2) ve arıza işareti yok. Bu yüzden İNCELE değil ÖLDÜR.
Kart güç hesabı: etki +2 olsaydı geçme olasılığı ≈ %99'du. Ölçülen −2.12 bu hipotezle bağdaşmıyor.

## 4. Rota kuralı (ONCELIK §2.4) ve sonraki adım

- **§2.4:** "en iyi tek-ağ varyantı DDIL'de GF-ALTI **ve** ρ < 0.5 → yeni füzyon kartı yok". En iyi YOLOv8n tek-ağ hâlâ H01 (H02 s0 H01 s0'ın altında).
  H01 GF-ALTI (δ −3.46) ama ρ_DDIL **0.73 ≥ 0.5** → **tetiklenmedi**. CFT Kol A (H04) GF-EŞİT, onun için de tetiklenmez. K4'te kart açmak kurallara göre serbest.
- **ONCELIK §6'nın ön-kayıtlı koşulu gerçekleşti** ("H02 ÖLDÜR + mekanizma metriği kapının dilimleri ayırt etmediğini gösteriyor → dilim-modu dropout adayı").
  O satırdaki "H04" adı artık CFT kartında kullanılıyor. Önerilen ad **H05**: ebeveyn H01, değişen tek şey dropout'a dilim modunun eklenmesi.
  Hedef, kalan en büyük GF açığı: paket δ −4.9, ρ 0.53. Ön-kayıtta açıkça yazılması gerekenler:
  (i) Dilim parametreleri değerlendirmeden ayrık seçilir (ör. farklı şerit yüksekliği ve oranı). Yoksa paket senaryosu dağılım-içi olur ve "görülmemiş" iddiası düşer (§6'daki ayrık bozulma ilkesi).
  (ii) GF karşılaştırması asimetrik olur (tek-modalite modelleri artırımsız), bu beyan edilir.
  (iii) Kapı (H02b = H05 + kapı) ancak H05 TUT alırsa ve bütçe kalırsa düşünülür.
- **H03 (küresel ağırlık):** Ablasyon rolü H02 ölünce düştü. Kendi beklentisi zayıf (mPC +0.7 < MDE 1.2, P(TUT) ≈ 0.20).
  H02'nin kapısı fiilen kare düzeyinde davranıp bir şey kazandırmadığı için P(TUT) daha da düştü. **Önerim: H03 koşulmasın, payı H05'e ya da K5'e gitsin.** Karar şefin ve kullanıcının.
- **Durma sayacı (konu.md: art arda 2 turda mPC Δ < +1.0):** tur 2'de sayılan tek kart H02 (H04 sayılmaz). mPC Δ_s0 −1.04 → **1/2**.
  H05 tur 3 olarak açılır ve mPC +1.0'ın altında kalırsa K5'e geçilir.

## 5. Bütçe görüşü

- H02 gerçek maliyeti: duman 140 s + s0 3.528 s ≈ **1.1 L4-sa** (plan 3.2, erken durdurmalı beklenen 2.3). Toplam ≈ **40.2 / 50**, kalan ≈ **9.8**.
- Kalan bütçe: H05 (3 seed × 100 ep ≈ 3.2, s0 kapılı) + K5 yedeği (5 seed ve test ≈ 3.2) → ≈ 3.4 pay kalır. H03 koşulmazsa bu pay K5'e eklenebilir.
- Ayırt edici çıkarım testleri (§2: w ≡ 1, kâhin maske) yerelde ≈0 L4. İsteğe bağlı, makalenin "başarısız denemeler" bölümünü güçlendirir.

## 6. Öğrenilen (başarısız denemeler tablosu için)

"Tam-modalite dropout'la eğitilen konum başına güvenilirlik kapısı (P3/P4/P5) tam karartmayı kare düzeyinde öğreniyor.
IR karartmada P4/P5 IR ağırlığı temizin ≈0.4 katına iniyor. Bu kural eğitimde görülmeyen şerit (paket) kaybına genellenmiyor: kayıp/sağlam ağırlık oranı P3'te 0.99.
Sonuç olarak H01'e göre DDIL −2.1, paket −4.1 (n = 1, erken durdurma). Karartma ve temiz değişmiyor.
Kapı, H01'in dilim kaybına kendiliğinden aktarılan dayanıklılığının ≈%73'ünü siliyor (önerilen açıklama: tam kayıp için çarpımsal kısa yol).
Uzamsal kapının işlemesi için eğitimde yerel kayıp sinyali gerekiyor."

## 7. Arıza tablosu önerisi

Aşama 2 İHLAL'i (aralık + ikincil paket) ön-kayıtlı s0 kapısının **tasarlanmış** tetiklenmesi. Kod/veri hatası yok (§2 a–d). Günlüğe teşhisli satır eklendi. Geçersiz koşum yok.

## 8. Tekrar üretim

```
# metrikler: runs/20261208-051836_yolov8_dual_kapi_s0/metrics.json ↔ runs/20261207-044840_yolov8_dual_md_s0/metrics.json (alan alan fark)
# kapı haritası: runs/20261208-051836_yolov8_dual_kapi_s0/degerlendirme/kapi_ozet.json (senaryo × katman × düşen modalite; mekanizma_p3_p50)
PY=env/.venv/Scripts/python.exe; L=../../tools/leaderboard.py
$PY -I -X utf8 $L --kok . --metrik val_map50 --yon max --baseline yolov8_dual --md sonuclar/leaderboard.md
$PY -I -X utf8 $L --kok . --metrik val_map50_ddil_ort --yon max --baseline yolov8_dual --md sonuclar/leaderboard-ddil.md
$PY -I -X utf8 $L --kok . --metrik val_map50_ddil_ort --yon max --baseline cft --md sonuclar/leaderboard-ddil-cft.md
```
Leaderboard notu: `yolov8_dual_kapi` n = 1 (YETERSİZ SEED). Leaderboard'daki Δ taban dual'e göredir (DDIL +7.18). Karar farkı (H01'e göre) bu tahlilde.
