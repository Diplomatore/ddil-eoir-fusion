# K5 KARAR TASLAĞI — KULLANICI SEÇİMİ BEKLİYOR

*deney-tahlilci · 2026-12-10 · Mod 3. Bu belge karar vermez; üç çıkışın kanıtını yan yana koyar ve bir öneri yazar. Seçim kullanıcının.*
*Bütün sayılar `results/tahlil-K5.md` (kaynak anahtarlarıyla) ve onun okuduğu `results/analysis/k5_tahlil.json`'dan. Test kümesi bir kez açıldı; bu belge için
hiçbir koşum yapılmadı.*

---

## 0. Bir bakışta

- Ön-kayıtlı test aileleri: **T1 3/4** (ModDrop iki mimaride ✓, baskınlık manipülasyonu ✓, "sıfır dolgu ModDrop kazancını abartır (gri)" ✗), **T2 4/4** (iki veri-dışı küme).
- Protokol bulgusu (sıfır dolgu yöntem sıralamasını yanıltır) **val'de ve testte ayrı ayrı tekrarlandı**, ama Holm ailesinde değil (betimleyici + GA).
- Önerilen yöntem (H02 SpatialGate) testte de ModDrop'u geçmiyor; ModDrop eğitimsiz geç füzyonu (GF) DDIL ortalamasında geçemiyor.
- Açık kırmızı bulgu: **1** (CFT taban replikasyonu 61.11 ∉ [66.2, 70.2]; değerlendirici dışlandı; yalnız mutlak CFT düzeyini etkiliyor).
- **Tahlilci önerisi: A/B karması, B ekseni önde** (§3). C bir çıkış değil, sınırlılık.

---

## 1. İstatistik (D2) — test, tohum-eşli, n = 3

| karşılaştırma | val Δ̄ | test tam Δ̄ (Holm p; GA) | test seg456 Δ̄ (GA) | val → test (seg456) | aşırı-ayar işareti |
|---|---|---|---|---|---|
| H01 ModDrop − taban, DDIL | +9.02 | +13.34 (0.0009; [+10.49, +17.15]) | +9.01 ([+7.48, +11.58]) | −0.01 | yok |
| Kol A − Kol B (CFT), DDIL | +7.88 | +11.38 (0.0024; [+8.97, +13.73]) | +8.34 ([+6.84, +10.18]) | +0.46 | yok |
| H01 − taban, temiz | +2.37 | +3.14 (p 0.073, ham) | +2.68 (p 0.055) | +0.31 | yok |
| H05 − H01, paket sıfır | +9.37 | +11.53 (p 0.0003; [+8.75, +13.93]) | +9.79 | +0.42 | yok |
| H05 − H01, paket gri / satır | +0.90 / +0.25 | −0.15 / −0.03 (GA 0'ı içeriyor) | +0.15 / +0.29 | ≈ 0 | yok |
| H01 − GF, DDIL (preds) | −3.46 | −1.69 ([−3.24, −0.56]) | — | — | — |
| kâhin K0 (H01), kodek U | +0.42 | +2.26 (p 0.007, 3/3) | açık ölçüm | **+1.84** | aşırı-ayar değil (val'de seçim yapılmadı); §4 risk |

Model sırası val → test korunuyor: Spearman 0.94–0.97 (tam), 0.90–0.99 (segment-ayrık). Tam testteki farkların val'den büyük olması test bileşiminden
(831 karenin 375'i eğitimle segment paylaşıyor); segment-ayrık alt kümede farklar val'le neredeyse aynı (`tahlil-K5.md` §9, §10.2).

---

## 2. Üç çıkışın kanıt tablosu

### A — GEÇTİ ("yöntem tabanı anlamlı ve pratik marjla geçer")

| ölçüt | kanıt | durum |
|---|---|---|
| anlamlı | T1.1 Holm 0.0009, T1.2 0.0024; T2 4/4 (p ≤ 0.027) | ✓ |
| pratik | seg456 DDIL +9.01 / +8.34 (val MDE 2.15'in 4 katı); kodek U +4.63 | ✓ |
| bayraksız | H01 tavanları (d)/(e) tam testte aşıldı → teşhisli (segment örtüşmesi; seg456'da altında) | ✓ (teşhisli) |
| ablasyon tutarlı | iki mimari (YOLOv8n, CFT); COCO hücresinde de (Kol D − Kol N +13.96); D5 best.pt işareti koruyor (+2.61 vs +6.69) | ✓ |
| **ama** "geçen" yöntem kimin? | ModDrop literatürde bilinen reçete; projenin önerdiği SpatialGate ModDrop'u geçmiyor (−1.70, 1/3); ModDrop GF'nin altında (M3FD −1.69, LLVIP −4.51, FLIR −14.25) | ✗ yeni yöntem iddiası yok |

**Tez (tek cümle):** "Eğitimde bir kamerayı rastgele kapatmak (ModDrop), kesintili haberleşme senaryolarında RGB-termal füzyon dedektörünün kayıp ortalamasını iki mimaride,
test kümesinde ve iki veri-dışı kümede anlamlı biçimde artırır."
**Katkı listesi:** (1) ModDrop'un iki mimaride, segment-ayrık test ve iki OOD kümede ön-kayıtlı doğrulanması; (2) gerçek H.264 kod çözücüde kazancın %58'inin korunması;
(3) parametre ve gecikme bedeli olmaması.
**Hakemin ilk sorusu:** "Bilinen bir yöntemi doğruladınız; yenilik nerede? Üstelik eğitimsiz geç füzyon DDIL'de sizden iyi." → A tek başına **zayıf katkı** ve GF satırı
iddiayı zayıflatıyor. İkinci soru: "Tam testteki +13.3 sizin kendi tavanınızı aşıyor" (yanıt hazır: seg456 +9.0).

### B — ANLAŞILDI-GEÇEMEDİ ("geçemedik ama nedenini ölçtük")

| ölçüt | kanıt | durum |
|---|---|---|
| geçemedi | H02 SpatialGate − H01 test −1.70 (p 0.20, 1/3; val −0.32); H01 − GF DDIL −1.69 [−3.24, −0.56] | ✓ (iki bağımsız "geçemedi") |
| mekanizma 1: ölçüm protokolü | sıfır dolgu sıralamayı yanıltıyor: BlockDrop − ModDrop sıfır +11.53 → gri −0.15 / satır −0.03; BlockDrop − GF +8.30 → −1.24 / +0.22; ModDrop − GF sıfır −3.47 → zaman +4.71 (iki uçta GA 0'ı dışlıyor); hepsi val ve testte aynı yönde | ✓ (betimleyici, iki küme) |
| mekanizma 2: neden | siyah şerit basamağı (kenarın ~25 katı) ve sağlam şeritlere bulaşma (`tahlil-H11-d2.md`, `-d4.md`); DAMSDet'te de kodek U > kodek-içi sıfır | ✓ (val, keşifsel) |
| mekanizma 3: yan bilgi | kâhin K0: sıfır +7.64 → gri +5.27 → satır +4.28 → kodek U +2.26 (val +5.61 → +0.42) | ✓ yön; büyüklük kümeye bağlı |
| GF neden önde | DDIL'deki GF üstünlüğü sıfır dolgulu paket ayağından; tam karartmada başa baş (+0.10 [−1.34, +0.88]) | ✓ |
| ön-kayıtlı test ailesi | T1.4 (sıfır − gri abartısı) Holm p 0.278 → **doğrulanmadı**; sıralama yanılmaları T-ailesi dışında | ✗ Holm'la "bulduk" denemez |

**Tez (tek cümle):** "Kısmi kayıpta eksik bölgeyi siyahla doldurarak yapılan dayanıklılık ölçümü RGB-termal yöntemlerin sırasını yanıltabilir; gerçek kod çözücü gizlemesiyle ölçüldüğünde
siyah dolguda öne çıkan bir eğitim artırımının ve kayıp konumu yan bilgisinin üstünlüğü kaybolur ya da belirgin küçülür."
**Katkı listesi:** (1) sıfırdan gerçek H.264 dilim kaybına uzanan dolgu ailesiyle değerlendirme protokolü; (2) iki sıralama yanılmasının iki bağımsız kümede gösterilmesi;
(3) yanılmanın mekanizması (siyah şerit basamağı, bulaşma); (4) kayıp konumu yan bilgisinin değerinin dolguya bağlı olduğu; (5) önerilen SpatialGate'in olumsuz sonucu.
**Hakemin ilk sorusu:** "Ana bulgunuz ön-kayıtlı Holm ailesinde değil; ailedeki tek protokol hipotezi (T1.4) geçmedi." Yanıt: sıralama yanılmaları val'de ön-kayıtlı
kartlarda (H05, H11 dolgu) ölçüldü ve testte GA ile tekrarlandı; ama metin "iki kümede tekrarlandı" dilinde kalmalı, "Holm-doğrulandı" denmemeli.
İkinci soru: "Tek kodek ayarı (QP 23, FFmpeg varsayılan gizleme) genellenebilir mi?"

### C — TEKRARLANAMADI ("literatür sonucu bizim protokolde tutmadı")

| ölçüt | kanıt | durum |
|---|---|---|
| replikasyon | CFT taban test 61.11 ± 1.10 ∉ [66.2, 70.2] ([guo_2024_damsdet] T1, 68.2) | KIRMIZI |
| değerlendirici | DAMSDet aynı GT ve değerlendiricide 79.65 (resmî 80.16; lit. 80.2) | dışlandı |
| eğitim süresi | CFT val eğrisi ~50. epoch'ta plato (en iyi epoch 49 / 50 / 90), 100 epoch | dışlandı |
| veri farkı | DAMSDet − CFT açığı: train-ortak 13.70, val-ortak 23.21, görülmemiş 26.95 → val karelerini görmemek küçük kısım | küçük |
| protokol farkının ölçülmüş etkisi | CFT'nin M3FD ayarı yayımlanmamış; seçim iyimserliği vekili ≈ +2.1 (val eğrisi max − son) | **ölçülemedi** |
| öteki çıpalar | YOLOv8n (K3, 82.5 ∈ [78.1, 82.76]) ve DAMSDet (80.16) YEŞİL | C'yi daraltıyor |

**Tez (tek cümle):** "Sızıntısız sahne bölmesinde, aynı değerlendiriciyle literatür değerini tekrarlayan bir dış rakibin yanında, CFT'nin bildirilen M3FD başarımı yeniden eğitimle
tekrarlanamadı."
**Katkı listesi:** (1) değerlendirici doğrulaması (DAMSDet ile); (2) replikasyon açığının alt küme dağılımı.
**Hakemin ilk sorusu:** "Kök nedeni bulamadınız; bu bir bulgu mu, kurulum hatası mı?" Tekil kök neden gösterilemediği için C makale ekseni taşıyamaz.

---

## 3. Tahlilci önerisi (gerekçeli) — **A/B karması, B ekseni önde; C sınırlılık**

**Önerilen tez (tek cümle):** "Kesintili haberleşmede RGB-termal tespitin dayanıklılığı siyah dolguyla ölçüldüğünde yöntem sıralaması yanılabilir: gerçek kod çözücüyle ölçen bir protokolde
bilinen ModDrop reçetesi iki mimaride tabanı test ve veri-dışı kümelerde geçiyor, ama eğitimsiz geç füzyonu kayıp ortalamasında geçemiyor ve siyah dolgudaki üstünlüklerin bir kısmı gerçekçi gizlemede kayboluyor."

Gerekçe:
1. **En güçlü ön-kayıtlı sonuç A tarafında** (T1.1/T1.2/T2, Holm ≤ 0.0024, segment-ayrık = val). Bunu bırakmak kanıtı israf eder.
2. **Yenilik B tarafında.** A tek başına "bilinen yöntemi doğruladınız" eleştirisine açık; B'nin protokol bulgusu iki kümede tekrarlanan, mekanizması ölçülmüş bir gözlem.
3. **Karma eksen: "dropout reçetesi tabanı geçer ama GF'yi DDIL'de geçemez + sıfır dolgu protokol yanıltması".** İkisi aynı veriden geliyor ve birbirini açıklıyor:
   GF'nin DDIL üstünlüğü sıfır dolgulu paket ayağına bağlı (paket sırası sıfırda −3.47, zamansal kopyada +4.71; tam karartmada +0.10). Yani "GF'yi geçemez"
   cümlesi bile kısmen protokol bulgusunun bir örneği. Bu, A'nın zayıf noktasını B'nin kanıtına çeviriyor.
4. Taslak-3'ün mevcut çerçevesi (Öz, Giriş katkıları, §6.6) zaten bu eksende; çıkış seçimi metni büyük ölçüde değiştirmez.

**Bu öneri seçilirse dil kuralları (I-grubu):**
- "Holm ile doğrulandı" yalnız T1.1, T1.2, T1.3 (manipülasyon), T2 için. Sıralama yanılmaları için "doğrulama ve test kümelerinde ayrı ayrı tekrarlandı".
- "Sıfır dolgu ModDrop kazancını abartır" genel cümlesi Öz'e girmez (T1.4 ✗).
- Büyüklükler segment-ayrık alt kümeden (+9.0 / +8.3), tam test yön için. **Öz'deki +13.3 / +11.4 için kullanıcı kararı gerekiyor** (`tahlil-K5.md` §10.2).
- FLIR'de füzyon modellerinin tek-kamera ve GF altında kaldığı satır T2 cümlesinin yanında verilir.
- Kâhin: "gerçek gizlemede kazanç yok" yalnız val; ortak okuma "kazanç dolguya bağlı, siyah dolgu abartıyor".
- H07: ΔK testte tekrarlanmadı → keşifsel; Ek B'ye T1.3 tanım notu (`tahlil-K5.md` §10.7).

**Önerilen çıkışın riskleri (hakemin ilk soracakları, öncelik sırasıyla):**
1. Ana protokol bulgusu Holm ailesinde değil, ailedeki protokol hipotezi geçmedi (T1.4 p 0.278).
2. Test kümesinin %45'i eğitimle segment paylaşıyor (tam test farkları şişkin; tavan aşımı).
3. Tek kodek ayarı ve tek eğitim veri seti.
4. CFT replikasyonu tutmadı (eşli farklar etkilenmiyor ama hakem görecek).
5. Kâhin kodek ucu val ve testte farklı (+0.42 / +2.26).

---

## 4. Açık bayraklar (karar öncesi bilinmesi gerekenler)

| bayrak | durum | etkilediği çıkış |
|---|---|---|
| CFT replikasyonu KIRMIZI | açık; kullanıcı onayıyla **sınırlılık** olarak yazılır (sonuc-tahlili §4.3 (c)) | C; A/B'de yalnız mutlak CFT düzeyi |
| H01 tavanı (d)/(e) tam testte aşıldı | teşhisli (segment örtüşmesi) | A, Öz sayıları |
| kâhin kodek val +0.42 → test +2.26 | arıza işareti yok; segment kırılımı açık ölçüm | B'nin 3. mekanizması |
| LLVIP dual RGB-karartma tutma > 1 | teşhisli (dual LLVIP'te IR'ye çöküyor, gürültü içinde) | yok |
| D5 best.pt | kapandı; işaret korunuyor (+2.61 vs +6.69) | A (ablasyon satırı) |
| T1.3 tanım yazım hatası (finalist metni) | kart tanımı kullanıldı; Ek B notu gerekli | yok (H07 keşifsel) |
| FLIR'de füzyon tek-kamera altında | betimleyici; metinde açıkça verilmeli | A, T2 cümlesi |

---

## 5. Deney kanıt paketi kontrolü (D5)

| bileşen | durum | eksik / yapılacak | kim, ne zaman |
|---|---|---|---|
| Deney günlüğü | ✓ `logbook/experiment-log.md` | K5 arıza satırı (CFT İHLAL, `tahlil-K5.md` §10.1'de hazır) eklenmeli | şef, K6 öncesi |
| Replikasyon tablosu | ◐ `results/replikasyon.md` yalnız K3 YOLOv8n (YEŞİL) | DAMSDet test YEŞİL (80.16) ve CFT KIRMIZI (61.11 + teşhis) satırları | şef / kanıt-çıkarıcı, K6 öncesi |
| Ablasyon | ✗ `ablasyon.csv` yok | mevcut JSON'lardan derlenir (yeni koşum yok): H04 A/B/taban, H07 2×2, H11 dolgu merdiveni, H13 K0/KR/Kp, H15 U/Z/kS, D5 best.pt | kanıt-çıkarıcı, K6 öncesi |
| ≥ 3 tohum istatistik | ✓ eğitilmiş bütün finalistler n = 3, tohum-eşli t + blok-bootstrap + Holm | istisnalar etiketli: H05 kodek n = 1, DAMSDet n = 1 (eğitimsiz), D5 n = 1 (yalnız işaret) | — |
| Başarısız denemeler tablosu | ✓ taslak-3 Ek A (SpatialGate, BlockDrop, ters kontroller, koşulmayanlar) | test satırları eklendi; tamam | — |
| Test bir kez | ✓ finalist v1 kilidiyle; ikinci test koşumu yok | — | — |
| Kırmızı bulgu kaydı | ◐ `SANITY_ALERT.md` yok; CFT bulgusu `tahlil-K5.md` §10.1'de | kullanıcı onayıyla "sınırlılık" kararı kaydedilir | şef |

---

## 6. Sınırlılıklar taslağı (kısa)

- **Test bir kez açıldı** ve bütün model seçimleri doğrulama kümesinde yapıldı; test sonuçları hiçbir kararı yeniden açmadı.
- **Üç tohum.** Bütün eğitilmiş modellerde üç bağımsız tekrar; farklar tohum-eşli ve sahne bloklu istatistikle veriliyor.
- **Bölme.** M3FD sahne bölmesinde test karelerinin bir kısmı eğitimle aynı video segmentlerinden geliyor; etki büyüklüklerini bu yüzden segment-ayrık alt kümede veriyoruz.
- **Veri.** Eğitim tek veri setinde (M3FD); LLVIP ve FLIR eğitimsiz aktarım için kullanıldı.
- **Kod çözücü.** Gerçek kayıp tek bir H.264 ayarıyla (libx264, QP 23, FFmpeg 9.1 varsayılan gizleme) ölçüldü; testte CFT kolları bu değerlendirmenin dışında.
- **CFT.** Kendi eğittiğimiz CFT tabanı literatür değerinin altında kaldı; CFT sonuçlarını yalnız aynı eğitim hattının eşli farkları olarak kullanıyoruz.
- **Donanım.** Değerlendirmeler iki GPU'da yapıldı; her tablo tek cihazda, cihazlar arası fark ölçülen bantta.

---

## 7. Kullanıcıdan beklenen kararlar

1. **Çıkış:** A / B / C / önerilen A-B karması.
2. **Öz sayıları:** tam test (+13.3 / +11.4) mi, segment-ayrık (+9.0 / +8.3) mı, ikisi birden mi?
3. **CFT replikasyonu:** "sınırlılık olarak yazılır" onayı (alternatif yok; test yeniden açılmaz).

---

## KULLANICI KARARI (2026-12-10)
- **Çıkış: A/B karması, "GEÇTİ" ayağı ÖNDE.** Kullanıcı: "geçti isek geçtiğimizi anlatamaz mıyız?" → Tez iki ayaklı ve eşit ağırlıkta:
  (1) ModDrop reçetesi tabanı iki mimaride geçer (Holm T1.1/T1.2) ve NEDEN geçtiği mekanizmayla anlatılır (modalite kaybına eğitimde maruz kalma; val→test tutarlı; OOD 4/4);
  (2) Gerçekçi gizlemede (zaman kopyası, gerçek kodek) ModDrop GF'yi de geçer/eşitler; sıfır dolguda GF önde görünür → protokol bulgusu (sıfır dolgu sıralamayı yanıltır).
  Dürüst sınır: DDIL ortalamasında (sıfır ağırlıklı) GF'nin 1.7 altında; FLIR'de GF önde. Yeni mimari iddiası yok.
- **Öz sayıları: segment-ayrık** (+9.0 / +8.3; tam test tabloda).
- **CFT replikasyonu: sınırlılık** olarak kısa yazılır, ek teşhis yok.
