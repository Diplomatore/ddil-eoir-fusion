# Replikasyon Kapısı — YEŞİL
*2026-12-06 15:39* · metrik `val_map50` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 79.7 – 81.16 |
| Kaynak | Ning vd. 2025 Sensors T3/6 (79.7); Wan vd. 2025 YOLOv11-RGBT T11 (81.16); 8:2 3360/840, YOLOv8n orta-füzyon 640/300ep, cache=False, close_mosaic=0 |
| Tolerans (mutlak) | ±1.6 → kabul aralığı [78.1, 82.76] |
| Bizim baseline (yolov8_dual_kalib_v2) | **82.5 ± 0** (n=1 seed: 0) |
| Seed değerleri | 82.5 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
