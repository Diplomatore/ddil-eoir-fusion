# Beklenti Kapısı — kuyruk `k4-h02` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-08 06:17* · metrik `val_map50_ddil_ort` (max) · beklenti: `k4-h02.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_kapi | 1 | 22.34 | 22.34 | 3528.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🔴 İHLAL | aralik | yolov8_dual_kapi: ort 22.34 ∉ [24.957919, 32.457919] (ALT: H02.md s0 kapısı Δ_s0(DDIL) ≥ +0.5 → H01 s0 24.457919 + 0.5 (gerekçe kartta: tek-seed DDIL farkı σ ≈ 0.62; etki +2 ise geçme ≈ %99, etki yoksa ≈ %21). ÜST: tavan (c) Δ DDIL > +8 → H01 s0 + 8 (n=1'de s0-eşli; literatürdeki en büyük kapı kazancı +5.1/+6.3 × ~1.5)) |
| 🔴 İHLAL | ikincil_aralik | yolov8_dual_kapi/s0 val_map50_paket_ort=18.18 ∉ [22.2969,100.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 val_map50=35.01 ∈ [33.284362,38.284362] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 val_tutma__paket_kaybi_p50=0.4716 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 val_tutma__paket_kaybi_p30=0.5671 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 val_map50__ir_karartma=21 ∈ [0.0,27.88] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 val_map50__rgb_karartma=31.98 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 epoch_sure_sn=31.86 ∈ [1,46.11] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 param_sayisi=4.492e+06 ∈ [4491608,4491608] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s0 kapi_ozdeslik_maks_fark=0 ∈ [0.0,0.0] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
