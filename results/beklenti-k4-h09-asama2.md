# Beklenti Kapısı — kuyruk `k4-h09` aşama 2 → **GEÇTİ**
*2026-12-08 13:19* · metrik `val_map50__paket_kaybi_p50` (max) · beklenti: `k4-h09.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h09_kapi_C0 | 1 | 16.51 | 16.51 | 429.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h09_kapi_C0: ort 16.51 ∈ [16.46099792149009, 16.56099792149009] (H09.md tavan (a): C0 (yerel) ile Colab metrics.json p50 farkı > 0.05 → KIRMIZI BAYRAK (H01'de cihazdan bağımsızlık 36.270/36.271); H02 s0 p50 16.510998 ± 0.05) |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s0 h09_colab_fark__val_map50=-0.0004187 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s0 h09_colab_fark__val_map50__paket_kaybi_p50=0.00011 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s0 val_kapi_orani_k21__paket_kaybi_p50=0.9882 ∈ [0.978,0.998] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s0 h09_kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s0 param_sayisi=4.492e+06 ∈ [4491608,4491608] |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
