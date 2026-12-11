# Beklenti Kapısı — kuyruk `k4-h05` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-08 10:56* · metrik `val_map50_paket_ort` (max) · beklenti: `k4-h05.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_md_dilim | 1 | 30.45 | 30.45 | 3393.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🔴 İHLAL | aralik | yolov8_dual_md_dilim: ort 30.45 ∉ [23.09686045140174, 30.296860451401738] (ALT: H05.md s0 kapısı Δ_s0(paket ort.) ≥ +0.8 → H01 s0 22.296860 + 0.8 (kart: tek-seed paket farkı σ ≈ 1.0; etki +2.5 ise geçme ≈ %96, sıfırsa ≈ %21). ÜST: tavan (b) Δ paket > +8.0 (n=1'de s0-eşli; GF paket açığı 4.90 × 1.6; HA-MLPD en büyük göreli etki ≈ +7.6)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_map50_karartma_ort=25.69 ∈ [23.61897761490173,100.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_map50=34.28 ∈ [33.28436204496438,38.28436204496438] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_map50_ddil_ort=28.07 ∈ [0.0,29.457919033151732] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_map50_paket_p30_eksi_p50=1.303 ∈ [-100.0,4.961990777927134] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_tutma__paket_kaybi_p30=0.9072 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_tutma__paket_kaybi_p50=0.8692 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_map50__ir_karartma=21 ∈ [0.0,27.88] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 val_map50__rgb_karartma=30.38 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 epoch_sure_sn=30.64 ∈ [1,38.425] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_oran_rgb_tam=0.07539 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_oran_rgb_blok=0.07533 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_oran_ir_tam=0.07516 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_oran_ir_blok=0.07482 ∈ [0.065,0.085] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_ikisi_birden=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_blok_piksel_orani_ort=0.4006 ∈ [0.38,0.42] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_oran_temiz=0.6993 ∈ [0.68,0.72] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md_dilim/s0 md_tam_genislik_bant_orani=0.002395 ∈ [0.0,0.01] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
