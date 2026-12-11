# tahlil-K5 — DEVAM NOTU (şef isteğiyle güvenli noktada durduruldu, 2026-12-10)

**Durum:** `sonuclar/tahlil-K5.md` ve `sonuclar/karar.md` HENÜZ YAZILMADI. Test koşumu başlatılmadı, yeniden koşulmadı.

## Bitenler
- `sonuclar/k5-l4_sonuc.zip` açıldı → `sonuclar/_gelen/k5-l4/` (94 koşum, 94/94 `.done` rc=0; kapı raporları
  `sonuclar/_gelen/k5-l4/sonuclar/beklenti-k5-l4-asama{1,3}.md`). `runs/` altına KOPYALANMADI (betik `_gelen`'den okuyor).
- Yerel test koşumları damga ile doğrulandı: kodek dual/h01/rgb/ir s0–s2 + h05 s0 + kâhin K0 kodek s0–s2 rc=0; DAMSDet
  ortak/resmi/flir/llvip rc=0, kodek rc=1 (metrics tam, geçerli). Yetimler (`.done` yok) dışlandı: 142630 kolA-kodek, 151623 h05,
  151646/151707 kâhin, 232940 damsdet-llvip; 235603 rc=97.
- Betik `scripts/k5/k5_tahlil.py` (metrics tabloları + seed-eşli t + val + kodek/kâhin/OOD/DAMSDet + ağırlıklı blok-bootstrap
  [24 EME segmenti; LLVIP 75 / FLIR 121 blok + LLVIP koşu-düzeyi duyarlılık] + Holm T1/T2). Metrics-only çıktı:
  `sonuclar/analiz/k5_tahlil_metrik_onizleme.json` (bootstrap yok).
- `scripts/k5/k5_cft_teshis.py` → `sonuclar/analiz/k5_cft_teshis.json` (CFT replikasyon teşhisi, alt küme A375/B116/C340).
- **AÇIK KOŞUM (CPU, test çıkarımı değil):** `k5_tahlil.py --bootstrap 2000` arka planda → `sonuclar/analiz/k5_tahlil.json` +
  `k5_tahlil.log` (biterse log sonunda `rc=0`). Kesilirse aynı komutla yeniden: 
  `PYTHONUTF8=1 env/.venv/Scripts/python.exe -X utf8 scripts/k5/k5_tahlil.py --bootstrap 2000 --cikti sonuclar/analiz/k5_tahlil.json` (~15–25 dk).

## Kalan (sırayla)
1. `k5_tahlil.log` rc=0 mı denetle; değilse yeniden koş. Holm T1/T2 ve GA'lar oradan.
2. `sonuclar/tahlil-K5.md` yaz (tablolar: model × temiz/mPC/DDIL/paket[sıfır/gri/satır/zaman]/seg456/seg340, OOD, kodek, kâhin, DAMSDet; bayraklar).
3. `sonuclar/karar.md` ("KULLANICI SEÇİMİ BEKLİYOR"): A/B/C kanıt tablosu + tez cümleleri + D5 paket kontrolü + sınırlılıklar.

## Ön bulgular (yalnız betik çıktısı; test, n=3 seed ort±sd; p eşleştirilmiş t df=2)
- **T1.1 H01−dual DDIL** +13.34±0.35, p 0.0002, 3/3; preds-bootstrap +14.00 GA [+10.49, +17.15], 24/24 segment; seg456 +9.01 (bootstrap +9.38 [+7.48, +11.58]); val +9.02.
- **T1.2 KolA−KolB DDIL** +11.38±0.56, p 0.0008, 3/3; seg456 +8.34; val +7.88.
- **T1.3 H07 ΔD (KolN−taban)** −0.579, Welch p 0.0056 (val −0.535). AMA taban testte IR-baskın değil (D +0.05; val +0.32); kart birincili ΔK +0.08 p 0.52 (val −0.321) → **ΔK testte tekrarlanmadı**.
- **T1.4 H11 D_G** +1.51±1.77, p 0.28, 2/3 → doğrulanamadı (R_G 0.81; val 0.61). D_S +3.85 p .014, D_T +4.81 p .011 (betimleyici). Δ(H01−dual) paket: sıfır 7.94 / gri 6.44 / satır 4.09 / zaman 3.13.
- **H05−H01 paket** sıfır +11.53 (p .0003, 3/3) → gri −0.15 / satır −0.03 (ÇÖKTÜ, n=3 testte tekrarlandı); kodek U s0 ≈ −1.4 (val −1.43).
- **T2 OOD DDIL:** LLVIP H01−dual +9.96 p .027; FLIR +12.49 p .0003; LLVIP KolA−KolB +28.35 p .0005 (KolB çöküşü, tutma .04–.27); FLIR +13.84 p .0002.
- **Kodek (GTX):** H01−dual U +4.63 (R_U 0.58; val 0.43). **Kâhin K0−noop (H01):** sıfır +7.64 / gri +5.27 / satır +4.28 / kodek U **+2.26 (p .007; val +0.42)** → val→test tutarsızlığı.
- **CFT replikasyon KIRMIZI:** test 61.11±1.10 ∉ [66.2, 70.2] (k5-l4 aşama-3 tek İHLAL). Eğitim eğrisi ep ~50'de plato; DAMSDet aynı GT'de 80.16 (resmî) / 79.65 (ortak) → değerlendirici dışlandı; DAMSDet−CFT açığı görülmemiş C kümesinde en büyük (26.9) → train∪val farkı açığın ancak küçük kısmı.
- **Val→test sıra:** Spearman 0.94–0.97 (temiz/mPC/DDIL/karartma/paket). Tek değişim: IR-only testte dual/RGB'nin altına düştü (seg340'ta dual−IR DDIL −0.31, val'e benzer).
- **Bayrak adayları:** H01 kart tavanı (d) Δ DDIL>12 ve (e) Δ temiz>3 tam testte aşıldı (+13.34/+3.14), seg456'da yok (+9.01/+2.68); LLVIP dual RGB-karartma tutma >1; D5 (s0 val best.pt) A−B DDIL +2.61, işaret korunuyor.

## EK (durduktan sonra): bootstrap koşumu BİTTİ — `k5_tahlil.log` rc=0, `sonuclar/analiz/k5_tahlil.json` tam
Kalan adım 1 tamam; sıradaki: tahlil-K5.md → karar.md. Betik çıktısından:
- **Holm T1:** T1.1 p_holm .0009 ✓ GA [+10.49, +17.15] · T1.2 .0024 ✓ [+8.97, +13.73] · T1.3 .0113 ✓ [−0.68, −0.42] · **T1.4 .278 ✗** (GA [+0.42, +2.68] 0'ı dışlıyor ama p geçmiyor) → 3/4 doğrulandı.
- **Holm T2:** dördü de ✓ (LLVIP H01−dual .027, koşu-GA [+5.98, +12.32]; FLIR .001; LLVIP KolA−KolB .001; FLIR .0008).
- **GF (betimleyici, preds):** H01−GF DDIL −1.69 [−3.24, −0.56] (GF-ALTI sürüyor); paket sıfır −3.47 → gri −1.06 → satır +0.28 → zaman **+4.71** [+3.28, +6.56] (sıra dolguya göre dönüyor, testte de). KolA−GF DDIL +6.66 [+3.73, +8.32]. OOD: H01−GF FLIR −14.25, LLVIP −4.51; KolA−GF LLVIP +9.22, FLIR +1.04 (ns).
- **H05:** H05−H01 sıfır +11.77 [+8.75, +13.93] → gri −0.18 / satır −0.06 (GA 0'ı içeriyor); H05−GF sıfır +8.30 → gri −1.24 / satır +0.22 → sıralama yanılması testte tekrarlandı.

TAMAMLANDI 2026-12-10 — `sonuclar/tahlil-K5.md` ve `sonuclar/karar.md` (KULLANICI SEÇİMİ BEKLİYOR) yazıldı; test koşumu yapılmadı.
