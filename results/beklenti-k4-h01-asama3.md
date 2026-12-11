# Beklenti Kapısı — kuyruk `k4-h01` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-07 07:39* · metrik `val_map50_karartma_ort` (max) · beklenti: `k4-h01.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_md | 2 | 26.77 | 26.55, 26.98 | 3410.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | yolov8_dual_md: seed'ler farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | yolov8_dual_md: ort 26.77 ∈ [0.0, 30.855] (kart tavanları (a)+(b) ortalaması (bileşenler aşağıda); alt sınır yok — karar tahlilcide) |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s1 val_map50__ir_karartma=22.07 ∈ [0.0,27.88] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s2 val_map50__ir_karartma=22.57 ∈ [0.0,27.88] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s1 val_map50__rgb_karartma=31.04 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s2 val_map50__rgb_karartma=31.39 ∈ [0.0,33.83] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s1 val_tutma__paket_kaybi_p50=0.5501 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s2 val_tutma__paket_kaybi_p50=0.6067 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s1 val_map50_ddil_ort=23.72 ∈ [0.0,27.1553] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s2 val_map50_ddil_ort=24.33 ∈ [0.0,27.1553] |
| 🔴 İHLAL | ikincil_aralik | yolov8_dual_md/s1 val_map50=36.27 ∉ [0.0,35.6685] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s2 val_map50=33.55 ∈ [0.0,35.6685] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s1 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s2 param_sayisi=4.362e+06 ∈ [4362434,4362434] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s1 epoch_sure_sn=30.84 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_dual_md/s2 epoch_sure_sn=31.05 ∈ [1,75] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
