# tahlil-K5 — Test ve veri-dışı tahlil (Mod 3 girdisi)

*deney-tahlilci · 2026-12-10 · test kümesi bir kez açıldı (K5 finalist v1). Bu tahlilde **hiçbir test koşumu başlatılmadı ya da yeniden koşulmadı**,
model çıkarımı yapılmadı. Sayıların tamamı aşağıdaki dosyalardan okundu; her tablonun altında JSON anahtarı yazılı.*

**Kaynaklar**
- `sonuclar/analiz/k5_tahlil.json` (betik `scripts/k5/k5_tahlil.py --bootstrap 2000`; `k5_tahlil.log` sonu `rc=0`, 2849 s). Kısaca **[K5]**.
- `sonuclar/analiz/k5_cft_teshis.json` **[CFTt]** · `sonuclar/analiz/h15_kodek.json` ve `sonuclar/tahlil-H15.md` (val kodek) · `sonuclar/k5-finalistler.md`
  (Holm aileleri §5, D5 §7) · ön-kayıt kopyaları `sonuclar/analiz/H01.onkayit-kopya.md`, `H04.onkayit-kopya.md`, `H07.onkayit-kopya.md`.
- Bu tahlil için koşulan küçük CPU okuma betiği (eğitim/çıkarım yok): Spearman, CFT eğitim eğrisi, LLVIP tutma oranları, D5 farkı.
  Girdileri `k5_tahlil.json`, `runs/*cft_s*/egitim/results.txt`, `sonuclar/_gelen/k5-l4/runs/*llvip*/metrics.json`, `runs/20261210-0232*_k5_d5_*/metrics.json`.
  Bu dört ölçünün sayıları aşağıda **[ek-okuma]** etiketiyle geçiyor.
- Koşum kümesi `k5_tahlil.json → kosumlar` (41 anahtar). Yetimler (`.done` yok) dışlandı: 142630 kolA-kodek, 151623 h05, 151646/151707 kâhin,
  232940 damsdet-llvip; 235603 rc=97 (`tahlil-K5.DEVAM.md`).
- Cihaz (`[K5] cihaz`): M3FD model satırları, kâhin ve OOD → NVIDIA L4; kodek tablosu ve DAMSDet → GTX 1650. Tablolar arası karşılaştırma
  yalnız betimleyici (finalist §0 madde 5).

**Gösterim.** mAP50, n = 3 tohum, ort ± sd. Farklar tohum-eşli; p eşleştirilmiş t (df = 2) ya da kartın ön-kayıtlı Welch testi. "k/3" =
pozitif tohum sayısı. GA = %95 ağırlıklı blok-bootstrap (2000; M3FD 24 EME segmenti, LLVIP 75, FLIR 121 blok). Bootstrap nokta değerleri tahmin
(preds) hattından geliyor; güven ≥ 0.01 kesimi yüzünden metrics.json değerinden birkaç puan sapabilir, ikisi de veriliyor (`[K5] bootstrap.*.preds_nokta`).
**tam** = 831 test karesi; **seg456** = eğitimle segment paylaşmayan 456 kare (R5 ön-kayıt); **seg340** = train∪val ile segment paylaşmayan 340 kare.

---

## 0. Özet (kart başına tek satır)

| kart / satır | test sonucu | etiket önerisi |
|---|---|---|
| T1.1 H01 ModDrop − taban, DDIL | +13.34 ± 0.35, Holm p 0.0009, GA [+10.49, +17.15], 24/24 segment; seg456 +9.01 | **doğrulandı**; kart tavanı (d)/(e) tam testte aşıldı → §10.2 teşhisli |
| T1.2 H04 Kol A − Kol B, DDIL | +11.38 ± 0.56, Holm p 0.0024, GA [+8.97, +13.73], 23/24; seg456 +8.34 | **doğrulandı**; D5 best.pt satırı işareti koruyor (§10.5) |
| T1.3 H07 ΔD (Kol N − taban) | −0.579, Holm p 0.0113, GA [−0.68, −0.42] | **doğrulandı (manipülasyon)**; birincil ΔK testte tekrarlanmadı (+0.08, p 0.52) → keşifsel kalır; tanım notu §10.7 |
| T1.4 H11 D_G (sıfır − gri abartısı) | +1.51 ± 1.77, Holm p 0.278, GA [+0.42, +2.68], 2/3 tohum | **doğrulanmadı** (iki koşuldan biri tutmadı) |
| T2 OOD (4 hipotez) | LLVIP/FLIR H01 − taban +9.96 / +12.49; Kol A − B +28.35 / +13.84; hepsi Holm p ≤ 0.027 | **4/4 doğrulandı**; FLIR'de füzyon tek-kamera altında (§5.3) |
| H05 BlockDrop − H01, paket | sıfır +11.53 (p 0.0003, 3/3) → gri −0.15 / satır −0.03 (GA 0'ı içeriyor) | sıralama yanılması **testte tekrarlandı** (aile dışı, betimleyici) |
| H01 − GF (geç füzyon) | DDIL −1.69 [−3.24, −0.56]; paket sıfır −3.47 → zaman +4.71 | GF-ALTI sürüyor; paket sırası dolguya göre dönüyor (betimleyici) |
| Kâhin K0 (H01) | sıfır +7.64 → gri +5.27 → satır +4.28 → kodek U +2.26 (val +0.42) | merdiven tekrarlandı; kodek ucu val'den yüksek → §10.3 |
| Kodek H01 − taban | U +4.63 (p 0.0036, 3/3), R_U 0.58 (val 0.43) | betimleyici; kazancın yarıdan fazlası korunuyor |
| CFT taban replikasyon | 61.11 ± 1.10 ∉ [66.2, 70.2] | **KIRMIZI**, teşhis §10.1; değerlendirici dışlandı |
| DAMSDet | ortak geometri 79.65, resmî 80.16 (lit. 80.2 ± 2.0) | **YEŞİL** (değerlendirici çıpası) |

Kırmızı bayrak sayısı: **1 açık KIRMIZI** (CFT replikasyonu; mutlak CFT düzeyini etkiler, eşli farkları etkilemez) + **6 teşhisli/yorum bayrağı**
(§10.2–§10.7). İNCELE gerektiren arıza işareti yok.

---

## 1. Model × senaryo tabloları (M3FD test)

Sütunlar: temiz · mPC (8 bozulma ort.) · DDIL (RGB-kar., IR-kar., p30, p50 sıfır dolgu ort.) · karartma ort. · paket ort. dört dolguda
(sıfır / gri / önceki satır / zamansal kopya) · D (baskınlık endeksi). "—" = finalist listesinde o senaryo yok (finalist §1 "senaryolar").

### 1.1 Tam test (831 kare) — `[K5] test.<model>.tam`

| model | temiz | mPC | DDIL | karartma | paket sıfır | paket gri | paket satır | paket zaman | D |
|---|---|---|---|---|---|---|---|---|---|
| taban dual | 47.94 ± 0.51 | 22.04 | 23.31 ± 0.71 | 21.59 | 25.02 | 31.40 | 35.38 | 40.70 | +0.05 |
| RGB-only | 41.33 ± 0.57 | 21.09 | 21.72 ± 0.61 | 20.67 | 22.78 | 26.86 | 28.57 | 33.52 | −1.00 |
| IR-only | 39.40 ± 2.77 | 18.67 | 20.82 ± 1.47 | 19.70 | 21.95 | 23.40 | 26.65 | 31.85 | +1.00 |
| H01 ModDrop | 51.09 ± 1.05 | 30.92 | 36.65 ± 1.04 | 40.33 | 32.97 | 37.84 | 39.47 | 43.83 | −0.02 |
| H02 SpatialGate | 50.83 ± 0.73 | 30.25 | 34.95 ± 1.13 | 38.66 | 31.24 | 36.32 | 39.31 | — | −0.01 |
| H05 BlockDrop | 49.74 ± 1.98 | 33.18 | 41.75 ± 1.26 | 39.01 | 44.49 | 37.69 | 39.44 | — | −0.00 |
| H07 Kol N | 52.87 ± 0.39 | 27.03 | 27.24 ± 1.92 | 24.77 | 29.71 | — | — | — | −0.53 |
| H07 Kol D | 53.50 ± 0.45 | 34.69 | 41.20 ± 0.97 | 42.83 | 39.58 | — | — | — | −0.19 |
| H07 tanı (RGB COCO) | 48.81 ± 0.66 | 27.49 | 27.94 ± 0.03 | 24.40 | 31.47 | — | — | — | −1.00 |
| CFT taban | 61.11 ± 1.10 | 31.93 | 33.47 ± 0.65 | 30.08 | 36.87 | — | — | — | −0.76 |
| H04 Kol A (CFT + ModDrop) | 61.51 ± 0.52 | 37.96 | 44.92 ± 0.69 | 47.11 | 42.74 | 45.35 | 47.61 | — | −0.32 |
| H04 Kol B (CFT kontrol) | 60.98 ± 0.44 | 31.76 | 33.54 ± 0.45 | 30.00 | 37.08 | 42.52 | 45.68 | — | −0.73 |
| geç füzyon GF ∪+NMS (preds hattı) | 45.49 ± 1.09 | — | 37.54 ± 1.31 | 39.68 | 35.41 | 37.87 | 38.28 | 38.35 | — |
| DAMSDet (ortak geometri, n = 1) | 79.65 | 57.60 | 54.86 | 46.24 | 63.49 | 63.05 | 64.68 | 68.27 | −0.53 |

GF satırı `[K5] gf_test.gf` (preds hattı). Aynı hatta H01: temiz 50.15, DDIL 35.86, paket sıfır/gri/satır/zaman 31.94 / 36.81 / 38.56 / 43.06
(`gf_test.h01`). **GF ile model satırlarını çıkarmayın; homojen farklar §3.4'te.** DAMSDet `[K5] damsdet.ortak`.
Ek ölçüler (`test.<model>.tam.map5095|fppi`): mAP50:95 dual 28.62, H01 30.41, Kol A 36.22, Kol B 36.05; FPPI (temiz, güven ≥ 0.25) dual 1.92,
H01 1.81, Kol A 1.99, Kol B 2.03.

### 1.2 Segment-ayrık 456 kare (R5 ön-kayıt, birincil alt küme) — `[K5] test.<model>.seg456`

| model | temiz | mPC | DDIL | karartma | paket sıfır | paket gri | paket satır | paket zaman | D |
|---|---|---|---|---|---|---|---|---|---|
| taban dual | 36.43 ± 1.93 | 15.57 | 17.42 ± 0.67 | 17.08 | 17.76 | 25.07 | 26.89 | 29.08 | +0.05 |
| RGB-only | 31.28 ± 0.39 | 15.43 | 16.39 ± 0.63 | 15.64 | 17.14 | 20.27 | 21.47 | 23.84 | −1.00 |
| IR-only | 27.94 ± 2.75 | 13.16 | 15.35 ± 1.38 | 13.97 | 16.72 | 18.14 | 19.55 | 21.48 | +1.00 |
| H01 ModDrop | 39.11 ± 1.23 | 22.16 | 26.43 ± 1.22 | 29.24 | 23.62 | 28.75 | 29.85 | 32.09 | −0.03 |
| H02 SpatialGate | 39.25 ± 0.88 | 22.10 | 25.55 ± 1.25 | 28.11 | 22.99 | 28.99 | 30.54 | — | −0.09 |
| H05 BlockDrop | 37.89 ± 2.12 | 24.06 | 30.90 ± 1.81 | 28.38 | 33.41 | 28.90 | 30.14 | — | −0.07 |
| H07 Kol N | 41.71 ± 0.96 | 20.49 | 20.91 ± 2.03 | 19.43 | 22.38 | — | — | — | −0.48 |
| H07 Kol D | 40.91 ± 0.16 | 25.40 | 30.45 ± 0.51 | 31.38 | 29.52 | — | — | — | −0.25 |
| H07 tanı (RGB COCO) | 37.41 ± 2.41 | 20.09 | 21.06 ± 0.93 | 18.71 | 23.41 | — | — | — | −1.00 |
| CFT taban | 48.16 ± 1.04 | 24.41 | 26.03 ± 0.60 | 23.64 | 28.43 | — | — | — | −0.75 |
| H04 Kol A | 47.75 ± 0.65 | 28.75 | 34.33 ± 0.91 | 35.32 | 33.34 | 35.89 | 36.76 | — | −0.36 |
| H04 Kol B | 48.00 ± 0.72 | 24.09 | 26.00 ± 0.62 | 23.32 | 28.67 | 33.65 | 35.10 | — | −0.72 |

### 1.3 Segment-ayrık 340 kare (train∪val ile ortak segment yok; sıkı) — `[K5] test.<model>.seg340`

| model | temiz | mPC | DDIL | karartma | paket sıfır | paket gri | paket satır | paket zaman | D |
|---|---|---|---|---|---|---|---|---|---|
| taban dual | 35.61 ± 2.16 | 13.93 | 14.80 ± 0.61 | 13.65 | 15.94 | 22.94 | 26.15 | 27.74 | −0.02 |
| RGB-only | 28.21 ± 0.33 | 13.67 | 14.61 ± 0.41 | 14.10 | 15.11 | 18.09 | 19.50 | 21.14 | −1.00 |
| IR-only | 27.90 ± 2.16 | 13.25 | 15.11 ± 0.83 | 13.95 | 16.27 | 17.22 | 18.10 | 20.25 | +1.00 |
| H01 ModDrop | 38.28 ± 2.25 | 21.01 | 24.47 ± 2.37 | 27.64 | 21.30 | 26.15 | 27.92 | 30.67 | +0.03 |
| H02 SpatialGate | 40.54 ± 1.45 | 21.47 | 24.11 ± 1.86 | 27.37 | 20.85 | 27.65 | 30.42 | — | −0.10 |
| H05 BlockDrop | 38.02 ± 1.66 | 23.42 | 29.84 ± 1.95 | 26.92 | 32.77 | 27.40 | 29.48 | — | −0.06 |
| H07 Kol N | 41.50 ± 0.61 | 19.09 | 18.68 ± 1.60 | 17.13 | 20.23 | — | — | — | −0.49 |
| H07 Kol D | 40.90 ± 0.61 | 24.65 | 29.02 ± 0.35 | 30.27 | 27.78 | — | — | — | −0.26 |
| H07 tanı (RGB COCO) | 38.22 ± 2.88 | 19.90 | 21.17 ± 1.13 | 19.11 | 23.22 | — | — | — | −1.00 |
| CFT taban | 45.25 ± 0.32 | 22.23 | 23.30 ± 0.57 | 21.91 | 24.70 | — | — | — | −0.72 |
| H04 Kol A | 45.49 ± 0.86 | 26.91 | 31.53 ± 0.13 | 32.53 | 30.53 | 33.13 | 35.18 | — | −0.38 |
| H04 Kol B | 45.80 ± 1.59 | 22.47 | 23.74 ± 1.11 | 21.66 | 25.82 | 31.17 | 33.51 | — | −0.69 |

DAMSDet segment-ayrık değerleri hesaplanmadı (`[K5] damsdet.ortak_segayrik` = null; tek koşumun preds'i segment ayrımına bağlanmamış). Açık iş değil, yalnız kapsam notu.

### 1.4 Doğrulama kümesi (karşılaştırma için) — `[K5] val.<model>`

| model | temiz | mPC | DDIL | karartma | paket sıfır |
|---|---|---|---|---|---|
| taban dual | 32.67 ± 0.52 | 15.28 | 15.16 ± 0.44 | 14.32 | 15.99 |
| RGB-only | 25.88 ± 1.75 | 12.98 | 12.96 ± 1.29 | 12.94 | 12.97 |
| IR-only | 31.83 ± 0.89 | 15.40 | 17.36 ± 0.49 | 15.92 | 18.81 |
| H01 ModDrop | 35.03 ± 1.38 | 21.12 | 24.17 ± 0.39 | 26.72 | 21.62 |
| H02 SpatialGate | 35.59 ± 1.11 | 21.06 | 23.85 ± 1.65 | 26.94 | 20.76 |
| H05 BlockDrop | 35.36 ± 0.98 | 23.28 | 28.61 ± 0.74 | 26.23 | 31.00 |
| H07 Kol N | 38.22 ± 1.45 | 19.05 | 18.30 ± 1.52 | 16.95 | 19.65 |
| H07 Kol D | 38.20 ± 1.38 | 24.33 | 28.48 ± 0.33 | 30.43 | 26.53 |
| H07 tanı (RGB COCO) | 35.33 ± 0.68 | 18.82 | 19.30 ± 0.10 | 17.67 | 20.93 |
| CFT taban | 41.70 ± 1.24 | 21.10 | 21.33 ± 0.38 | 21.11 | 21.55 |
| H04 Kol A | 40.45 ± 1.47 | 24.84 | 28.57 ± 0.98 | 30.87 | 26.27 |
| H04 Kol B | 39.34 ± 1.00 | 20.39 | 20.69 ± 1.03 | 19.80 | 21.58 |

---

## 2. Holm aileleri (finalist §5) — `[K5] holm.T1`, `holm.T2`, `bootstrap.*`

Doğrulama koşulu (önceden): Holm-düzeltilmiş p < 0.05 **ve** blok-bootstrap GA 0'ı dışlar.

| aile | hipotez | test Δ̄ ± sd (k/3) | ham p | Holm p | GA (preds nokta) | segment + | seg456 (preds, GA) | val | sonuç |
|---|---|---|---|---|---|---|---|---|---|
| T1 | H01 − dual, DDIL | +13.34 ± 0.35 (3/3) | 0.00023 | **0.0009** | [+10.49, +17.15] (+14.00) | 24/24 | +9.38 [+7.48, +11.58] | +9.02 | ✓ |
| T1 | Kol A − Kol B, DDIL | +11.38 ± 0.56 (3/3) | 0.0008 | **0.0024** | [+8.97, +13.73] (+11.57) | 23/24 | +8.45 [+6.84, +10.18] | +7.88 | ✓ |
| T1 | H07 ΔD = D̄(Kol N) − D̄(taban) (Welch) | −0.579 (Kol N D<0: 3/3) | 0.0056 | **0.0113** | [−0.68, −0.42] (−0.57) | 22/24 negatif (1 sıfır, 1 pozitif) | −0.53 [−0.76, −0.36] | −0.535 | ✓ |
| T1 | H11 D_G = Δ_sıfır − Δ_gri (Δ = H01 − dual, paket) | +1.51 ± 1.77 (2/3) | 0.278 | 0.278 | [+0.42, +2.68] (+1.43) | 21/24 | +1.90 [+0.70, +4.03] | +2.22 | ✗ |
| T2 | LLVIP H01 − dual, DDIL | +9.96 ± 2.91 (3/3) | 0.027 | **0.027** | [+7.96, +10.42]; koşu-düzeyi [+5.98, +12.32] | — | — | — | ✓ |
| T2 | FLIR H01 − dual, DDIL | +12.49 ± 0.40 (3/3) | 0.00035 | **0.001** | [+11.73, +13.24]; koşu [+11.72, +13.28] | — | — | — | ✓ |
| T2 | LLVIP Kol A − Kol B, DDIL | +28.35 ± 1.08 (3/3) | 0.00048 | **0.001** | [+26.82, +28.95]; koşu [+24.80, +30.20] | — | — | — | ✓ |
| T2 | FLIR Kol A − Kol B, DDIL | +13.84 ± 0.33 (3/3) | 0.00019 | **0.0008** | [+12.28, +15.17]; koşu [+12.16, +15.30] | — | — | — | ✓ |

Ham p ve Δ̄: `[K5] fark.h01-dual.tam.ddil`, `fark.kolA-kolB.tam.ddil`, `fark.H07.dD_kart(KolN-taban)`, `fark.H11.D_G`, `fark.<llvip|flir>:*.ddil`.
val sütunu: `[K5] fark.*.val.ddil`, H07 `tahlil-H07.md` §0 satır 28, H11 D_G val `k5-finalistler.md` §5.
**T1: 3/4, T2: 4/4.** T1.4'te GA 0'ı dışlıyor ama Holm p geçmiyor: iki koşullu kural gereği "doğrulanmadı". Öz'de "sıfır dolgu ModDrop kazancını
abartır (gri)" cümlesi **kurulamaz** (ONCELIK K.1 Özet şartı).

---

## 3. Eşli farklar — `[K5] fark.*` (tohum-eşli, n = 3)

### 3.1 Ana farklar dört alt kümede

| fark | alt küme | temiz | mPC | DDIL (p, k/3) | karartma | paket sıfır | gri | satır | zaman |
|---|---|---|---|---|---|---|---|---|---|
| H01 − dual | tam | +3.14 | +8.88 | +13.34 ± 0.35 (p 0.0002, 3/3) | +18.73 | +7.94 | +6.44 | +4.09 | +3.13 |
| H01 − dual | seg456 | +2.68 | +6.59 | +9.01 ± 0.55 (p 0.0012, 3/3) | +12.16 | +5.86 | +3.68 | +2.95 | +3.01 |
| H01 − dual | seg340 | +2.67 | +7.07 | +9.68 ± 1.77 (p 0.0109, 3/3) | +13.99 | +5.36 | +3.21 | +1.78 | +2.94 |
| H01 − dual | val | +2.37 | +5.84 | +9.02 ± 0.81 (p 0.0026, 3/3) | +12.40 | +5.64 | — | — | — |
| Kol A − Kol B | tam | +0.54 | +6.20 | +11.38 ± 0.56 (p 0.0008, 3/3) | +17.11 | +5.65 | +2.83 | +1.92 | — |
| Kol A − Kol B | seg456 | −0.25 | +4.66 | +8.34 ± 0.95 (p 0.0043, 3/3) | +12.00 | +4.67 | +2.23 | +1.66 | — |
| Kol A − Kol B | seg340 | −0.32 | +4.45 | +7.79 ± 0.99 (p 0.0053, 3/3) | +10.86 | +4.71 | +1.96 | +1.67 | — |
| Kol A − Kol B | val | +1.11 | +4.45 | +7.88 ± 1.15 (p 0.0071, 3/3) | +11.07 | +4.69 | — | — | — |
| H02 − H01 | tam | −0.26 | −0.67 | −1.70 ± 1.54 (p 0.197, 1/3) | −1.67 | −1.73 | −1.52 | −0.16 | — |
| H02 − H01 | val | +0.56 | −0.06 | −0.32 ± 2.03 (p 0.809, 1/3) | +0.22 | −0.87 | — | — | — |
| Kol B − CFT taban | tam | −0.14 | −0.16 | +0.07 ± 0.30 (p 0.732, 2/3) | −0.08 | +0.22 | — | — | — |
| Kol B − CFT taban | val | −2.37 | −0.71 | −0.64 ± 1.26 (p 0.472, 1/3) | −1.31 | +0.03 | — | — | — |
| H07 Kol D − Kol N | tam | +0.63 | +7.66 | +13.96 ± 2.89 (p 0.014, 3/3) | +18.05 | +9.87 | — | — | — |
| H07 Kol D − H01 | tam | +2.41 | +3.77 | +4.56 ± 1.85 (p 0.051, 3/3) | +2.50 | +6.61 | — | — | — |

H01 − dual temiz: tam p 0.073, seg456 p 0.055 (ikisi de 3/3); bootstrap temiz +3.11 [+2.26, +5.54], 17/24 (`bootstrap."H01-dual temiz"`).
Kol A − Kol B temiz +0.54 (p 0.124), bootstrap +0.45 [−0.63, +2.00] → temiz bedel/kazanç yok.
**H02 (önerilen SpatialGate) testte de H01'i geçmiyor** (−1.70, 1/3 tohum): kart ÖLDÜR kararı (val) testte de tutarlı.

### 3.2 Dolgu merdiveni: H01 − dual ve korunan pay R — `[K5] fark.h01-dual.tam`, `fark.H11`, `kodek.h01-dual`

| dolgu | sıfır | gri | önceki satır | zamansal kopya | kodek-uzamsal U (GTX) |
|---|---|---|---|---|---|
| Δ (H01 − dual), test | +7.94 | +6.44 | +4.09 | +3.13 | +4.63 (p 0.0036, 3/3) |
| bootstrap (preds) | +7.83 [+5.85, +10.14] 24/24 | +6.41 [+4.31, +8.78] 23/24 | +4.07 [+2.89, +5.78] 22/24 | +3.14 [+2.09, +5.45] 19/24 | — |
| R = Δ / Δ_sıfır | 1 | 0.81 (val 0.61) | 0.51 | 0.39 | 0.58 (kodek-içi sıfıra göre; val 0.43) |
| D_f = Δ_sıfır − Δ_f | — | D_G +1.51 (p 0.278) | D_S +3.85 (p 0.014, 3/3) | D_T +4.81 (p 0.011, 3/3) | — |

D_S / D_T betimleyici (T-ailesi dışı). Kodek R `[K5] kodek.R_U_sifir_bozulma` 0.583; val R_U 0.431 (`tahlil-H15.md` satır 28, 142).
CFT çifti: `[K5] fark.H11_cft` D_G +2.82 (p 0.074, 3/3), R_G 0.50; D_S +3.73 (p 0.076), R_S 0.34.

### 3.3 H05 BlockDrop − H01 dolgu boyunca (sıralama yanılması) — `[K5] fark.h05-h01`, `bootstrap."H05-H01 paket *"`

| alt küme | paket sıfır | gri | satır | DDIL | karartma | temiz |
|---|---|---|---|---|---|---|
| tam | **+11.53 ± 0.36 (p 0.0003, 3/3)**; boot +11.77 [+8.75, +13.93] 24/24 | −0.15 (p 0.887); boot −0.18 [−1.45, +0.89] | −0.03 (p 0.960); boot −0.06 [−1.43, +0.70] | +5.10 (p 0.0009) | −1.32 (p 0.010, 0/3) | −1.35 |
| seg456 | +9.79 | +0.15 | +0.29 | +4.47 | −0.86 | −1.22 |
| seg340 | +11.47 | +1.25 | +1.56 | +5.37 | −0.73 | −0.26 |
| val | +9.37 | (val H11: +0.90) | (+0.25) | +4.44 | −0.49 | +0.32 |

val gri/satır `tahlil-H05b.md` / `h11_dolgu.json` (taslak dipnotu [^h11dolgu]). Kodek U: H05 s0 40.57 − H01 s0 41.96 = **−1.39** (n = 1;
`[K5] kodek.h05.paket_U`, `kodek.h01.paket_U.seed[0]`; val −1.43 `tahlil-H15.md` satır 111).
Sonuç: sıfır dolgudaki büyük BlockDrop üstünlüğü gri ve önceki satırda kayboluyor; desen val ve testte aynı, segment-ayrık alt kümelerde de aynı yönde.
BlockDrop'un DDIL ortalamasındaki +5.10 üstünlüğü tümüyle paket-sıfır ayağından geliyor; karartmada H01'in altında.

### 3.4 Geç füzyon (GF ∪+NMS) karşılaştırmaları — homojen preds hattı, `[K5] bootstrap."H01-GF *"`, `"KolA-GF *"`, `"H05-GF *"` (betimleyici)

| fark | temiz | DDIL | karartma | paket sıfır | gri | satır | zaman |
|---|---|---|---|---|---|---|---|
| H01 − GF | +4.65 [+2.67, +7.19] | **−1.69 [−3.24, −0.56]** 6/24 | +0.10 [−1.34, +0.88] | −3.47 [−5.58, −1.08] | −1.06 [−2.41, +1.27] | +0.28 [−0.99, +2.65] | **+4.71 [+3.28, +6.56]** 22/24 |
| H05 − GF | — | — | — | +8.30 [+5.54, +10.33] | −1.24 [−2.55, +0.48] | +0.22 [−0.93, +2.01] | — |
| Kol A − GF | — | +6.66 [+3.72, +8.32] 17/24 | +6.85 [+3.89, +8.89] | +6.46 [+3.04, +8.13] | — | — | — |

val karşılığı: H01 − GF DDIL −3.46 (GA [−9.17, −0.61]; `tahlil-tur1.md` satır 168–169), zaman +2.55 (`tahlil-H14-a0.md` I-2).
Okuma: ModDrop'lu küçük ağ DDIL ortalamasında GF'nin altında kalıyor; fark tam karartmada kapanıyor (+0.10) ve paket ayağında dolguya göre
işaret değiştiriyor. Yani "GF-ALTI" etiketi büyük ölçüde sıfır dolgulu paket ayağına bağlı. CFT + ModDrop (Kol A) GF'nin üstünde.

---

## 4. Baskınlık deneyi (H07) testte — `[K5] fark.H07`

| ölçü | test | val | not |
|---|---|---|---|
| D(taban dual) | +0.116 / −0.031 / +0.056 (ort +0.05) | +0.319 | **testte taban IR-baskın değil** |
| D(Kol N) | −0.407 / −0.667 / −0.523 | −0.215 | 3/3 < 0 |
| ΔD = D̄(Kol N) − D̄(taban) (kart tanımı) | **−0.579**, Welch p 0.0056, eşli p 0.0031 | −0.535 (p 0.016) | T1.3 ✓ |
| K (sıfırdan / RGB-COCO) | −0.106 / −0.009 / −0.071 ; −0.070 / +0.235 / −0.099 | +0.317 / −0.003 | sıfırdan hücrede K testte pozitif değil |
| ΔK (birincil keşif ölçüsü) | **+0.084, Welch p 0.519** | −0.321 (p 0.070) | **tekrarlanmadı** |
| (finalist metnindeki ΔD = D̄(Kol D) − D̄(Kol N)) | +0.346, Welch p 0.029 | — | tanım notu §10.7 |

Okuma: manipülasyon (RGB dalını COCO ile başlatmak baskınlığı RGB'ye kaydırır) testte tekrarlandı; ama taban testte nötr olduğundan bu "dönme"
değil "kayma". Kartın asıl keşif iddiası (dropout'un kapanma asimetrisi baskınlıkla birlikte döner) testte tekrarlanmadı → H07 makalede
keşifsel ve val ile sınırlı kalmalı.

---

## 5. Veri-dışı kümeler (eğitimsiz aktarım) — `[K5] ood.<llvip|flir>.<model>.tam`, `fark.<llvip|flir>:*`

### 5.1 LLVIP (3.463 kare)

| model | temiz | mPC | DDIL | karartma | paket | RGB-kar. | IR-kar. | D | FPPI |
|---|---|---|---|---|---|---|---|---|---|
| taban dual | 34.92 ± 5.50 | 19.63 | 16.47 ± 3.88 | 18.14 | 14.79 | 35.56 | 0.72 | +1.00 | 1.30 |
| RGB-only | 30.20 ± 3.75 | 15.75 | 15.56 ± 1.86 | 15.10 | 16.02 | 0.00 | 30.20 | −1.00 | 0.60 |
| IR-only | 32.68 ± 6.37 | 17.86 | 16.45 ± 2.71 | 16.34 | 16.55 | 32.68 | 0.00 | +1.00 | 0.30 |
| H01 ModDrop | 48.11 ± 0.25 | 26.65 | 26.42 ± 1.58 | 29.30 | 23.55 | 33.10 | 25.49 | +0.16 | 0.36 |
| CFT taban | 63.93 ± 3.11 | 25.39 | 14.41 ± 2.59 | 13.33 | 15.50 | 5.94 | 20.72 | −0.24 | 1.26 |
| H04 Kol A | 70.38 ± 0.88 | 41.20 | 40.26 ± 0.91 | 47.45 | 33.07 | 40.96 | 53.95 | −0.18 | 0.66 |
| H04 Kol B | 66.58 ± 1.44 | 25.23 | 11.91 ± 0.56 | 8.79 | 15.02 | 4.71 | 12.88 | −0.12 | 0.94 |
| GF (preds) | 41.72 | — | 29.88 | — | — | — | — | — | — |
| DAMSDet (n = 1) | 89.78 | 72.44 | 64.43 | 59.31 | 69.56 | 81.51 | 37.11 | +0.50 | 0.55 |

| fark | temiz | mPC | DDIL (p, k/3) | karartma | paket |
|---|---|---|---|---|---|
| H01 − dual | +13.19 | +7.02 | +9.96 ± 2.91 (p 0.027, 3/3) | +11.15 | +8.76 |
| Kol A − Kol B | +3.80 | +15.96 | +28.35 ± 1.08 (p 0.0005, 3/3) | +38.66 | +18.04 |
| dual − IR-only | +2.24 | +1.76 | +0.02 ± 1.54 (p 0.984, 2/3) | +1.80 | −1.76 |
| Kol B − CFT taban | +2.65 | −0.16 | −2.50 ± 3.15 (p 0.303, 1/3) | −4.54 | −0.47 |
| H01 − GF (preds) | — | — | −4.51 [−5.19, −3.75] | — | — |
| Kol A − GF (preds) | — | — | +9.22 [+7.77, +10.85] | — | — |

### 5.2 LLVIP CFT kontrol kolu (Kol B) tutma oranları [ek-okuma] — `metrics.json → test_tutma__<senaryo>`, tohum 0/1/2

| model | RGB-kar. | IR-kar. | p30 (sıfır) | p50 (sıfır) | DDIL senaryoları aralığı |
|---|---|---|---|---|---|
| Kol B (CFT kontrol) | 0.072 / 0.096 / 0.043 | 0.266 / 0.133 / 0.182 | 0.281 / 0.318 / 0.319 | 0.131 / 0.137 / 0.168 | **0.04–0.32** (karartma 0.04–0.27) |
| CFT taban | 0.050 / 0.171 / 0.050 | 0.329 / 0.190 / 0.464 | 0.252 / 0.380 / 0.339 | 0.109 / 0.184 / 0.182 | 0.05–0.46 |
| Kol A (CFT + ModDrop) | 0.541 / 0.613 / 0.592 | 0.752 / 0.790 / 0.758 | 0.525 / 0.523 / 0.514 | 0.447 / 0.403 / 0.407 | 0.40–0.79 |
| taban dual | 1.059 / 1.036 / 0.951 | 0.024 / 0.002 / 0.033 | 0.524 / 0.485 / 0.377 | 0.430 / 0.383 / 0.319 | 0.00–1.06 |

Okuma: LLVIP'teki +28.35'in büyük kısmı dropout'suz CFT'nin (taban ve Kol B birlikte) kayıp senaryolarında çökmesinden geliyor; Kol B'ye özgü
değil (Kol B − CFT taban DDIL −2.50, p 0.30). **Taslak-3 düzeltmesi:** "kontrol kolunun kayıp senaryolarındaki tutması 0.04–0.27" yalnız karartma için
doğru; paket dahil DDIL senaryolarında aralık **0.04–0.32** (§11).

### 5.3 FLIR (1.013 kare, align_validation)

| model | temiz | mPC | DDIL | karartma | paket | RGB-kar. | IR-kar. | D | FPPI |
|---|---|---|---|---|---|---|---|---|---|
| taban dual | 39.26 ± 1.72 | 12.71 | 10.70 ± 1.17 | 14.10 | 7.30 | 17.35 | 10.85 | +0.16 | 0.35 |
| RGB-only | 40.91 ± 0.27 | 19.82 | 20.94 ± 0.73 | 20.45 | 21.43 | 0.00 | 40.91 | −1.00 | 1.41 |
| IR-only | 33.52 ± 1.89 | 16.55 | 17.73 ± 1.08 | 16.76 | 18.71 | 33.52 | 0.00 | +1.00 | 0.65 |
| H01 ModDrop | 47.00 ± 2.06 | 22.34 | 23.20 ± 1.56 | 32.73 | 13.67 | 30.29 | 35.17 | −0.10 | 0.41 |
| CFT taban | 58.70 ± 1.05 | 26.55 | 25.29 ± 1.31 | 23.11 | 27.48 | 10.00 | 36.21 | −0.45 | 1.86 |
| H04 Kol A | 66.06 ± 1.78 | 36.68 | 38.66 ± 0.31 | 43.38 | 33.93 | 31.77 | 55.00 | −0.35 | 1.74 |
| H04 Kol B | 60.48 ± 2.86 | 26.93 | 24.82 ± 0.08 | 22.55 | 27.09 | 10.15 | 34.94 | −0.41 | 1.80 |
| GF (preds) | 52.41 | — | 36.24 | — | — | — | — | — | — |
| DAMSDet (n = 1) | 79.59 | 61.09 | 59.98 | 57.34 | 62.63 | 55.21 | 59.46 | −0.05 | 5.55 |

| fark | temiz | mPC | DDIL (p, k/3) | karartma | paket |
|---|---|---|---|---|---|
| H01 − dual | +7.74 | +9.63 | +12.49 ± 0.40 (p 0.0003, 3/3) | +18.63 | +6.36 |
| Kol A − Kol B | +5.58 | +9.75 | +13.84 ± 0.33 (p 0.0002, 3/3) | +20.84 | +6.85 |
| dual − RGB-only | −1.65 | −7.11 | **−10.24 ± 1.37 (p 0.006, 0/3)** | −6.35 | −14.12 |
| dual − IR-only | +5.74 | −3.84 | −7.03 ± 0.10 (p 0.0001, 0/3) | −2.66 | −11.41 |
| H01 − GF (preds) | — | — | **−14.25 [−15.20, −13.36]** | — | — |
| Kol A − GF (preds) | — | — | +1.04 [−0.58, +2.72] (ns) | — | — |

Duyarlılık satırları (`ood.flir.<model>.cikar|bustruck_car`): DDIL değerleri ana satırdan en çok 0.3 puan sapıyor (ör. H01 23.13 / 22.95; Kol A 38.57 / 38.49) → sınıf eşlemesi sonucu değiştirmiyor.
**FLIR notu (D-grubu, arıza değil):** YOLOv8n füzyon modelleri FLIR'de kayıp senaryolarında tek-kamera modellerinin altında: taban dual DDIL'de RGB-only'nin 10.24 altında;
H01 DDIL'de RGB-only'yi yalnız +2.26 geçiyor, paket ortalamasında altında kalıyor (13.67'ye karşı 21.43). T2 iddiası ("ModDrop tabanı geçer") doğru, ama FLIR'de
mutlak sıralama tek-kamera ve GF lehine. Temiz skorlar makul (dual 39.26 ≈ RGB-only 40.91), çöküş yalnız tek-modalite bozulmasında → alan kaymasıyla füzyonun
kırılganlığı, hat hatası işareti yok. Makalede T2 cümlesinin yanına bu satır konmalı (§10 I-grubu).

---

## 6. Gerçek kodek (H.264 + FFmpeg gizlemesi) — GTX 1650 tablosu, `[K5] kodek.*`

| model | kodek-temiz | paket U (uzamsal) | paket Z (zamansal, Z-a) | paket kS (kodek-içi sıfır) | D_U = U − L4 sıfır |
|---|---|---|---|---|---|
| taban dual | 48.11 ± 0.56 | 37.60 ± 0.30 | 39.48 ± 0.07 | 24.90 ± 0.52 | 12.57 |
| RGB-only | 41.23 ± 0.46 | 31.02 ± 0.61 | 32.48 ± 0.53 | 22.56 ± 0.91 | 8.24 |
| IR-only | 39.01 ± 2.67 | 29.03 ± 1.38 | 31.21 ± 1.27 | 21.72 ± 1.46 | 7.08 |
| H01 ModDrop | 50.84 ± 0.89 | 42.23 ± 0.60 | 43.61 ± 0.13 | 32.86 ± 1.26 | 9.26 |
| H05 BlockDrop (s0, n = 1) | 48.32 | 40.57 | 41.50 | 43.21 | — |
| H01 + kâhin K0 | — | 44.48 ± 0.49 | 44.78 ± 0.22 | 40.55 ± 1.01 | — |
| DAMSDet (n = 1) | 79.03 | p30 71.15 / p50 63.55 | p30 72.08 / p50 64.61 | p30 67.33 / p50 57.28 | — |

| fark | U | Z | kS |
|---|---|---|---|
| H01 − dual | **+4.63 ± 0.48 (p 0.0036, 3/3)** | +4.14 ± 0.07 (p < 0.001, 3/3) | +7.95 ± 1.21 (p 0.008, 3/3) |
| kâhin K0 − H01 | **+2.26 ± 0.33 (p 0.007, 3/3)** | +1.17 ± 0.35 (p 0.028, 3/3) | +7.70 ± 0.62 (p 0.002, 3/3) |

Hat denetimleri (`[K5] kodek.kS_eksi_sifir(model)`, `temiz_eksi_L4temiz(model)`): kodek-içi sıfır − L4 sıfır −0.11 ile −0.23 arası (kodek hattı sıfır dolguyu
yeniden üretiyor); kodek-temiz − L4 temiz −0.39 ile +0.16 (sıkıştırma + cihaz; val'deki −0.8…+0.1 bandının içinde, `tahlil-H15.md`).
**Kapsam notu:** CFT kollarının (taban, Kol A, Kol B) kodek değerlendirmesi **yalnız doğrulama kümesinde** var (`tahlil-H15.md`, `h15_kodek.json`); testte koşulmadı
(finalist §2 "CFT taban kodekte YOK (süre)"; Kol A kodek koşumu 142630 yetim, dışlandı). Testte kodek satırları yalnız YOLOv8n ailesi + H05 s0 + DAMSDet.

---

## 7. Kâhin K0 (kayıp konumu yan bilgisi) — `[K5] kahin.*` (L4) ve `kodek."K0-noop(h01)"` (GTX)

| dolgu | H01: K0 − noop (test) | H01 val | dual: K0 − noop (test) | dual val |
|---|---|---|---|---|
| sıfır | **+7.64 ± 0.57** (40.60 − 32.97; p 0.002, 3/3) | +5.61 | +4.18 ± 0.65 (p 0.008, 3/3) | — |
| gri | +5.27 ± 0.39 (p 0.002, 3/3) | +3.82 | +0.95 ± 0.95 (p 0.225, 2/3) | +1.71 |
| önceki satır | +4.28 ± 0.38 (p 0.003, 3/3) | +2.19 | −0.87 ± 0.87 (p 0.226, 1/3) | +0.31 |
| kodek U | **+2.26 ± 0.33** (tohum +2.06 / +2.07 / +2.64; p 0.007) | **+0.42** (+0.97 / +0.46 / −0.19) | — | — |
| kodek Z | +1.17 ± 0.35 (p 0.028, 3/3) | −0.65 | — | — |
| kodek-içi sıfır | +7.70 ± 0.62 | +5.64 | — | — |

val değerleri `tahlil-H15.md` satır 85 (K0 satırı) ve `tahlil-H13.md` (dual + K0). noop ↔ model koşumu tutarlılığı L4'te bit düzeyinde (`[K5] kahin.noop_tutarlilik` = 0 / 0 / 0).
Okuma: merdiven iki kümede de aynı sırayla iniyor; kodek ucu testte val'den belirgin yüksek → §10.3. Dropout'suz tabanda kâhin gerçekçi dolguda kazandırmıyor (iki kümede de).

---

## 8. DAMSDet (dış rakip, yayımlı ağırlık, n = 1) — `[K5] damsdet.*`

| satır | temiz | mPC | DDIL | karartma | paket sıfır / gri / satır / zaman | RGB-kar. | IR-kar. | mAP50:95 | FPPI |
|---|---|---|---|---|---|---|---|---|---|
| ortak geometri (karşılaştırma) | 79.65 | 57.60 | 54.86 | 46.24 | 63.49 / 63.05 / 64.68 / 68.27 | 25.32 | 67.15 | 52.48 | 3.02 |
| resmî geometri (replikasyon) | **80.16** | 58.95 | 54.56 | 46.24 | 62.88 / — / — / — | 25.24 | 67.24 | 52.90 | 3.28 |
| LLVIP | 89.78 | 72.44 | 64.43 | 59.31 | 69.56 | 81.51 | 37.11 | 59.33 | 0.55 |
| FLIR | 79.59 | 61.09 | 59.98 | 57.34 | 62.63 | 55.21 | 59.46 | 44.28 | 5.55 |

Replikasyon: literatür 80.2 ± 2.0 ([guo_2024_damsdet] Tablo 1; `notlar/literatur-cipa.md` satır 78) → **YEŞİL** (80.16; ortak geometriyle 79.65, fark 0.51).
Ağırlık, yayımcısının doğrulama kümesine (= bizim test kümemiz) göre seçildi → mutlak değerler iyimser olabilir (finalist §1, "val'de KULLANILMAZ").
Kodek: paket U > kodek-içi sıfır (p30 71.15 > 67.33; p50 63.55 > 57.28) → "siyah dolgu kısmi kaybı abartır" gözlemi güçlü dedektörde de geçerli.
Gri/satır/zaman dolguları DAMSDet'te sıfırdan yalnız −0.4…+4.8 farklı (63.05 / 64.68 / 68.27 vs 63.49) → DAMSDet'in sıfır dolguya duyarlılığı düşük.

---

## 9. Val → test sıra korunumu (Spearman) ve IR-only sıra değişimi [ek-okuma]

12 eğitilmiş modelin (`[K5] val.*` ↔ `test.*.tam|seg456|seg340`) model ortalamaları üzerinde Spearman ρ:

| ölçü | val ↔ tam | val ↔ seg456 | val ↔ seg340 |
|---|---|---|---|
| temiz | 0.937 | 0.965 | 0.937 |
| mPC | 0.937 | 0.902 | 0.909 |
| DDIL | 0.965 | 0.951 | 0.986 |
| karartma | 0.951 | 0.951 | 0.972 |
| paket (sıfır) | 0.951 | 0.951 | 0.951 |

→ Tam testte **0.94–0.97** (taslak-3 §6.6 ifadesi doğru).
Sıra değişimleri (val sırası → tam test sırası, DDIL): IR-only 10 → 12; dual 11 → 10; RGB-only 12 → 11; H05 1 → 2 ve Kol A 2 → 1 (val'de 28.61 / 28.57, eşit);
CFT taban 6 → 7 ve Kol B 7 → 6 (testte 33.47 / 33.54, fark +0.07 ns). Karartma, paket ve mPC'de de en büyük kayma IR-only'nin (10 → 12) inişi; diğerleri komşu
yer değişimleri. **Belirgin tek değişim IR-only**: tam testte taban füzyonun ve RGB-only'nin altına iniyor (dual − IR DDIL tam +2.48, p 0.034;
seg456 +2.07; **seg340 −0.31 ± 0.22, 0/3**; val −2.21 ± 0.38). İki modelin de görmediği 340 karede tablo val'e benziyor; IR-only'nin inişi eğitimle segment
paylaşan karelerden geliyor (`[K5] fark.dual-ir.*`).
Taslak düzeltme önerisi: "Tek değişim IR-only'de" → "komşu yer değişimleri dışında belirgin tek değişim IR-only'de".

---

## 10. Kırmızı bayraklar ve teşhisler

Her bulgu: kural · ölçülen · beklenen · kaynak · yapılacak.

### 10.1 CFT replikasyonu KIRMIZI — teşhis (eğitim eğrisi platosu dahil)

- **Kural:** D-temel çizgi / replikasyon çıpası (`k5-l4` aşama-3 kapısı, tek İHLAL: `sonuclar/_gelen/k5-l4/sonuclar/beklenti-k5-l4-asama3.md` satır 241).
- **Ölçülen:** CFT taban test 61.11 ± 1.10 (tohum 62.38 / 60.51 / 60.45; `[K5] test.cft.tam.temiz`). **Beklenen:** 68.2 ± 2.0 → [66.2, 70.2] ([guo_2024_damsdet] Tablo 1;
  çıpa satırı: "640×640 / 50 ep (DAMSDet'in kendi ayarı; CFT'ninki yazılmamış)", `notlar/literatur-cipa.md` satır 78). Açık −7.1 (alt sınıra −5.1).

| hata hipotezi | ölçülebilir test | sonuç |
|---|---|---|
| H-a değerlendirici / metrik hesabı | Aynı GT ve aynı değerlendiriciyle DAMSDet yayımlı ağırlığı | **Dışlandı.** Bizim değerlendirici 79.65, resmî 80.16, literatür 80.2 (`[K5] damsdet.ortak|resmi`) |
| H-b veri yolu / GT / sınıf eşlemesi | Aynı test kümesinde DAMSDet ve bütün YOLO satırları tutarlı; YOLOv8n K3 replikasyonu YEŞİL (82.5 ∈ [78.1, 82.76], `replikasyon.md`) | **Dışlandı** |
| H-c yetersiz eğitim | CFT val mAP50 eğrisi (`runs/*cft_s{0,1,2}/egitim/results.txt`, repo değerlendiricisi) [ek-okuma] | **Dışlandı.** En iyi epoch 49 / 50 / 90; %95'e ulaşma epoch 36 / 47 / 23; ep 50–59 ort. 39.80 / 40.35 / 37.69, ep 90–99 ort. 39.97 / 39.97 / 39.87. İki tohum ~50. epoch'ta platoda, üçüncü daha yavaş ama ep 90–99'da aynı düzeyde. 100 epoch, çıpanın 50 epoch ayarından uzun |
| H-d eğitim verisi farkı (bizim train 2.948; literatür 3.368 = train + bizim val 420) | DAMSDet − CFT açığının alt kümelere dağılımı `[CFTt] acik_damsdet_eksi_cft`: A (train-segment ortak, 375) 13.70 · B (yalnız val-segment ortak, 116) 23.21 · C (görülmemiş, 340) 26.95 | **Küçük katkı.** Açık, DAMSDet'in eğitimde gördüğü B segmentlerinde C'den büyük değil → val karelerini görmemek açığın ancak küçük kısmı |
| H-e seçim iyimserliği (literatür sahne bölmesinde ağırlık 831 kare üstünde seçiliyor) | Vekil: kendi val eğrimizde en iyi − son epoch = +2.54 / +2.45 / +1.44 (ort. ≈ +2.1) [ek-okuma] | **Kısmi katkı olası** (≤ ~2 puan); test görülmeden doğrudan ölçülemez |
| H-f protokol farkı (çözünürlük, ön-eğitim, hiperparametre) | CFT'nin M3FD ayarı yayımlanmamış (çıpa satırı) | **Ölçülemiyor** |
| H-g beklenti yanlış-kaynaklı | Bağımsız, ayarı yazılı ikinci bir CFT M3FD sahne-bölmesi değeri | **Bulunmadı** → aralık gevşetilmez |

- **Sonuç:** KIRMIZI kalır (replikasyon başarısız, kök neden tekil olarak gösterilemedi). Değerlendirici ve veri hattı dışlandığı için bu bir **yazılım hatası değil,
  mutlak CFT düzeyinin protokol farkı**. Etki sınırı: CFT yalnız aynı hattın eşli farklarında kullanılıyor; Kol B ≈ CFT taban (DDIL +0.07, p 0.73; `[K5] fark.kolB-cft.tam`)
  → kontrol kolu geçerli; T1.2'nin iddiası mutlak düzeye değil farka dayanıyor.
- **Yapılacak:** (1) makalede CFT mutlak skoru literatürle kıyaslanmaz (taslak-3 §5 böyle yazıyor); (2) `replikasyon.md` CFT KIRMIZI + DAMSDet YEŞİL satırlarıyla güncellenir
  (K6 öncesi, şef/kanıt-çıkarıcı); (3) literatür avcısına: ayarı yazılı bağımsız bir CFT M3FD sahne-bölmesi değeri (bulunursa yalnız çıpa açıklaması değişir, sonuç değil);
  (4) kullanıcı kararı (sonuc-tahlili §4.3 (c)): "sınırlılık olarak yazılır".
- **Günlük arıza tablosu satır önerisi:**
  `| 2026-12-09 20:25 | k5-l4 aşama 3 İHLAL: CFT taban test 61.11 ∉ [66.2, 70.2] | değerlendirici · veri/GT · eksik eğitim · eğitim verisi farkı · seçim iyimserliği · protokol farkı · çıpa | DAMSDet aynı GT/değerlendirici (79.65/80.16) · CFT val eğrisi (plato ~ep 50) · alt küme açığı A/B/C 13.7/23.2/27.0 · val eğrisi max−son ≈ 2.1 | Tekil kök neden gösterilemedi; değerlendirici ve eğitim süresi dışlandı; kalan: protokol farkı (CFT ayarı yayımsız) + kısmi seçim iyimserliği | Düzeltme yok (test bir kez). CFT yalnız eşli farklarda; mutlak düzey literatürle kıyaslanmaz; sınırlılık | Hiçbiri geçersiz değil (eşli farklar etkilenmez) |`

### 10.2 H01 kart tavanları (d) ve (e) tam testte aşıldı

- **Kural:** I-aşırı etki. H01 ön-kaydı (`H01.onkayit-kopya.md` satır 16): (d) Δ DDIL > +12, (e) Δ temiz > +3 → KIRMIZI BAYRAK, İNCELE.
- **Ölçülen (tam test):** Δ DDIL **+13.34** (> 12), Δ temiz **+3.14** (> 3; p 0.073). **seg456:** +9.01 / +2.68; **seg340:** +9.68 / +2.67; **val:** +9.02 / +2.37 (`[K5] fark.h01-dual.*`).
- **Teşhis:** Test karelerinin 375'i eğitimle ortak 10 segmentten geliyor (`[CFTt] alt_kume`; R5 kaydı). Bu karelerde bütün modeller belirgin yüksek (taban dual temiz A 58.26,
  segment-ayrık BC_456 35.36; `[CFTt] temiz_map50.dual`). Tam test hem mutlak skoru hem farkı şişiriyor; segment-ayrık iki alt kümede tavanların ikisi de altında ve val'e
  çok yakın. Diğer tavanların test karşılıkları da temiz: (a) IR-kar. 40.83 < RGB-only 41.33 + 2; (b) RGB-kar. 39.83 < IR-only 39.40 + 2; (c) p50 tutma 0.563–0.593 < 0.95
  [ek-okuma]. H04 tavanları (a)–(f) testte aşılmadı (Kol A karartma tutma 0.77; tek karartma tutma en çok 0.936; Δ DDIL +11.38 < 15; Δ temiz +0.54 < 3).
- **Sonuç:** teşhisli kapandı (sızıntı/hata değil, test bileşimi). **Yapılacak:** büyüklük cümleleri seg456 ile kurulur, tam test yön için (taslak-3 §6.6 böyle). Öz'deki
  "+13.3 / +11.4" ifadesi tam test; yanına segment-ayrık değer (+9.0 / +8.3) konmalı ya da Öz'de segment-ayrık değer kullanılmalı (kullanıcı/şef kararı).

### 10.3 Kâhin kodek ucu: val +0.42 → test +2.26 tutarsızlığı

- **Kural:** D-etki / val↔test tutarlılığı. **Ölçülen:** test +2.26 ± 0.33 (3/3); val +0.42 (+0.97 / +0.46 / −0.19), val GA üst ucu 2.06, seed-t üst ucu 1.86 (`tahlil-H15.md` satır 98).
  Test değeri val aralıklarının hemen üstünde; kodek Z de val −0.65 → test +1.17.

| hipotez | ölçülebilir test | durum |
|---|---|---|
| K0 kancası kodek hattında farklı çalışıyor | kodek-içi sıfırda K0 kazancı (GTX) ↔ L4 sıfır K0 kazancı | **Dışlandı:** +7.70 ↔ +7.64 |
| noop referansı ≠ model koşumu | L4'te noop ↔ model bit eşitliği | **Dışlandı (L4):** 0 / 0 / 0; kodek tablosunda ayrı noop yok, aynı kod yolu |
| test kayıp maskesi / kodek önbelleği farklı | kodek-içi sıfır ↔ L4 sıfır (H01) | **Dışlandı:** −0.11 ± 0.15 |
| küme bileşimi (375 train-segment karesi; H01 bu karelerde daha güçlü) | K0 − noop kodek U'yu seg456 / seg340'ta hesapla (mevcut preds, CPU) | **AÇIK** — `k5_tahlil.py` kodek satırları için segment kırılımı üretmiyor |
| val küçük-n gürültüsü (MDE 2.15) | val ve test aralıklarının örtüşmesi | iki değer "küçük pozitif, MDE civarı" bir etkiyle uyumlu |

- **Sonuç:** arıza işareti yok; "kazanç dolguya bağlı, siyah dolgu abartıyor" okuması iki kümede ortak; büyüklük kümeye bağlı. "Gerçek gizlemede kazanç yok" cümlesi
  yalnız val için kurulabilir (taslak-3 §6.5–6.6 böyle). **Yapılacak (K6 öncesi, isteğe bağlı, CPU):** kodek K0 − noop'un seg456/seg340 kırılımı; küçülürse
  "test farkı segment örtüşmesinden" notu eklenir.

### 10.4 LLVIP taban dual RGB-karartma tutma > 1

- **Kural:** H04 tavanı (b)'nin ruhu ("tek modalite kaybında temizden yüksek skor kanal/değerlendirme hatası işareti"); H04 kuralı Kol A için, burada dual'e
  betimleyici uygulandı. **Ölçülen** [ek-okuma]: RGB-kar. tutma 1.059 / 1.036 / 0.951 (2/3 > 1); RGB-kar. − temiz +2.43 / +1.11 / −1.62 (ort. +0.64; temiz sd 5.50).
- **Teşhis:** (i) Kanal sırası ters mi? H01 LLVIP'te IR kaybında daha çok düşüyor (IR-kar. tutma 0.48–0.57 < RGB-kar. 0.66–0.75), Kol A RGB kaybında
  (0.54–0.61 < 0.75–0.79) → M3FD'deki baskınlık desenleriyle uyumlu, ters kanal işareti yok. (ii) Dual LLVIP'te tümüyle IR'ye çökmüş: D +1.00 (0.996), IR-kar. tutma
  0.002–0.033; RGB-kar. 35.56 ≈ IR-only temiz 32.68 (sd 6.37). RGB akışı gece sahnesinde katkı vermiyor; karartması nötr, fark tohum gürültüsü içinde. (iii) FPPI RGB-kar.'da
  düşmüyor, yükseliyor (2.05 / 1.61 / 3.25 vs temiz 1.19 / 1.39 / 1.33) → "RGB yanlış tespitlerini kaldırma" açıklaması desteklenmiyor; etki sıralama düzeyinde ve küçük.
- **Sonuç:** arıza değil, dual'in LLVIP'te IR-only'ye çökmesinin yan etkisi; gürültü içinde. **Yapılacak:** makalede LLVIP tablosuna "dual LLVIP'te IR'ye çöküyor (D ≈ 1)"
  notu; tutma > 1 iddia olarak kullanılmaz.

### 10.5 D5: H04 best.pt ikincil satırı (yalnız val, s0, n = 1) [ek-okuma]

- **Ölçülen:** best.pt (repo-fitness) Kol A − Kol B val DDIL **+2.61** (23.87 − 21.26; `runs/20261210-023219_k5_d5_kolA_best_s0`, `...023709_k5_d5_kolB_best_s0`, GTX 1650);
  birincil last.pt s0 aynı fark +6.69 (n = 3: +6.69 / +8.99 / +7.97; `[K5] val.kolA|kolB.ddil.seed`). best.pt temiz Kol A 40.92, Kol B 39.66.
- **Teşhis:** Kol A s0'ın repo-fitness en iyi epoch'u 2 (`tahlil-H04.md` §3.4): seçilen ağırlık dropout'u neredeyse hiç görmemiş. Kartın beklediği yön (küçülme) gerçekleşti;
  **işaret korunuyor**. Kartın kuralı: iki satır da (val) raporlanır, birincil (last.pt, önceden sabitlenmiş) değişmez.
- **Sonuç:** D5 kanıt maddesi kapandı. **Yapılacak:** Ek'te iki satır; "seçim kuralı etkinin büyüklüğünü değiştiriyor, işaretini değil; son-epoch kuralı önceden sabitlendi" cümlesi.

### 10.6 FLIR'de füzyon tek-kamera altında (I-grubu, §5.3)

- T2 doğru ama eksik okunabilir: FLIR'de H01 DDIL 23.20 vs RGB-only 20.94, paket 13.67 vs 21.43; GF 36.24. **Yapılacak:** T2 cümlesinin yanına FLIR mutlak sırası.

### 10.7 T1.3 tanım tutarsızlığı (finalist metni ↔ kart)

- `k5-finalistler.md` §5 T1(3) "ΔD = D(Kol D) − D(Kol N)" yazıyor, ama yanında verdiği val değeri (−0.535) **yalnız kart tanımıyla** (ΔD = D̄(Kol N) − D̄(taban);
  `H07.onkayit-kopya.md` satır 19, mtime ilk koşumdan önce) uyumlu. Betik kart tanımını kullandı ve finalist metnindeki sürümü ayrıca hesapladı: +0.346, Welch p 0.029
  (`[K5] fark.H07.dD_finalist_metni(KolD-KolN)`). O tanımla Holm sıralamasında üçüncü p (0.029 × 2 = 0.058) geçmezdi.
- **Değerlendirme:** kart bağlayıcı ön-kayıt; finalist metnindeki formül yazım hatası (değer kartla aynı). Kart tanımı doğru seçim. Ama hakeme açık bırakılmamalı.
  **Yapılacak:** Ek B'ye bir cümle: "T1.3 kart tanımıyla (Kol N − taban) test edildi; finalist belgesindeki formül yazım hatasıydı, verdiği val değeri kart tanımına ait."
  H07 zaten keşifsel; ΔK tekrarlanmadığı için Öz'e girmiyor.

### 10.8 Taslak-3 ile tutarlılık denetimi (I-grubu, küçük)

| taslak-3 yeri | ifade | ölçülen | öneri |
|---|---|---|---|
| §6.6 "ModDrop testte doğrulandı" | LLVIP kontrol kolu tutma "0.04–0.27" | karartma 0.04–0.27; paket 0.13–0.32 | "0.04–0.32 (karartmada 0.04–0.27)" |
| §6.6 Spearman paragrafı | "Tek değişim IR-only'de" | komşu yer değişimleri de var (H05↔Kol A, CFT↔Kol B; ikisi de val/test eşitliği içinde) | "belirgin tek değişim" |
| Tablo 10a | GF satırı (preds) metrics satırlarıyla aynı tabloda | aynı hatta H01 DDIL 35.86 (metrics 36.65) | dipnot: "GF satırı tahmin hattında; homojen fark Tablo 10c" |
| Tablo 10b T1.3 | "22/24 negatif" | 22 negatif, 1 sıfır, 1 pozitif | doğru |
| Öz | "+13.3 ve 11.4 puan" | tam test; segment-ayrık +9.0 / +8.3 | §10.2 yapılacak |

---

## 11. Taslak-3 `[^k5d]` dipnotunun bu belgedeki karşılıkları

| `[^k5d]` maddesi | bu belgede |
|---|---|
| val→test Spearman 0.94–0.97 | §9 "Val → test sıra korunumu (Spearman) ve IR-only sıra değişimi" |
| IR-only sıra değişimi, seg340 dual − IR DDIL −0.31 | §9 |
| LLVIP CFT kontrol kolu tutma 0.04–0.27 | §5.2 "LLVIP CFT kontrol kolu (Kol B) tutma oranları" (düzeltme: 0.04–0.32) |
| CFT eğitim eğrisi ~50. epoch platosu | §10.1 "CFT replikasyonu KIRMIZI — teşhis (eğitim eğrisi platosu dahil)", H-c satırı |
| H05 − H01 sıfır p 0.0003 | §3.3 "H05 BlockDrop − H01 dolgu boyunca" |
| kart tavanları (d)/(e) | §10.2 "H01 kart tavanları (d) ve (e) tam testte aşıldı" |

Öneri: taslakta `[^k5d]` kaynağı `sonuclar/tahlil-K5.md` §3.3, §5.2, §9, §10.1, §10.2 olarak değiştirilir.

---

## 12. Açık ölçümler ve sorumlular (K6 öncesi; hiçbiri yeni test koşumu gerektirmez)

1. Kâhin kodek K0 − noop seg456/seg340 kırılımı (mevcut preds, CPU) — deney-tahlilci / şef; isteğe bağlı (§10.3).
2. `replikasyon.md`'ye K5 satırları (DAMSDet YEŞİL, CFT KIRMIZI + §10.1 teşhisi) — şef / kanıt-çıkarıcı.
3. `ablasyon.csv` mevcut değil; mevcut JSON'lardan derlenmeli (H07 2×2, H04 A/B/taban, H11 dolgu merdiveni, H13 K0/KR/Kp, D5) — kanıt-çıkarıcı.
4. Günlük arıza tablosuna §10.1 satırı — şef.
5. Taslak-3 küçük düzeltmeleri (§10.8) ve Ek B T1.3 tanım cümlesi (§10.7) — taslak yazarı.
