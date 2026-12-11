# Beklenti Kapısı — kuyruk `k4-h02b` aşama 3 → **GEÇTİ**
*2026-12-08 14:10* · metrik `val_map50_ddil_ort` (max) · beklenti: `k4-h02b.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| yolov8_dual_kapi | 2 | 24.6 | 25.6, 23.6 | 3542.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | yolov8_dual_kapi: seed'ler farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | yolov8_dual_kapi: ort 24.6 ∈ [0.0, 100.0] (mekanik (metrik tanımı, yüzde)) |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s1 param_sayisi=4.492e+06 ∈ [4491608,4491608] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s2 param_sayisi=4.492e+06 ∈ [4491608,4491608] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s1 kapi_ozdeslik_maks_fark=0 ∈ [0.0,0.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s2 kapi_ozdeslik_maks_fark=0 ∈ [0.0,0.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s1 val_kapi_orani_p3__paket_kaybi_p50=0.9499 ∈ [0.0,2.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s2 val_kapi_orani_p3__paket_kaybi_p50=0.8782 ∈ [0.0,2.0] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s1 epoch_sure_sn=31.97 ∈ [1,75] |
| 🟢 OK | ikincil_aralik | yolov8_dual_kapi/s2 epoch_sure_sn=31.86 ∈ [1,75] |
