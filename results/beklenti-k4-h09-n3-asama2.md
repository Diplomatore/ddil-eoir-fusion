# Beklenti Kapısı — kuyruk `k4-h09-n3` aşama 2 → **GEÇTİ**
*2026-12-09 00:15* · metrik `param_sayisi` (max) · beklenti: `k4-h09-n3.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h09_kapi_C0 | 2 | 4.492e+06 | 4.492e+06, 4.492e+06 | 159.8 |
| h09_h01_ref | 2 | 4.362e+06 | 4.362e+06, 4.362e+06 | 183.7 |
| h09b_C0 | 2 | 4.492e+06 | 4.492e+06, 4.492e+06 | 101.3 |
| h09b_h01_noop | 2 | 4.362e+06 | 4.362e+06, 4.362e+06 | 90.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s1 h09_colab_fark__val_map50=0.01963 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s1 h09_colab_fark__val_map50=-0.001109 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s2 h09_colab_fark__val_map50=0.006245 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s2 h09_colab_fark__val_map50=-0.003182 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s1 h09_colab_fark__val_map50__paket_kaybi_p50=0.001494 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s1 h09_colab_fark__val_map50__paket_kaybi_p50=0.001181 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s2 h09_colab_fark__val_map50__paket_kaybi_p50=-0.006651 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s2 h09_colab_fark__val_map50__paket_kaybi_p50=0.009205 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s1 h09_colab_fark__val_map50__paket_kaybi_p30=-0.0005484 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s1 h09_colab_fark__val_map50__paket_kaybi_p30=0.009186 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s2 h09_colab_fark__val_map50__paket_kaybi_p30=0.0002263 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s2 h09_colab_fark__val_map50__paket_kaybi_p30=0.003968 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s1 h09_colab_fark__val_map50__ir_karartma=0.007219 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s1 h09_colab_fark__val_map50__ir_karartma=0.003206 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s2 h09_colab_fark__val_map50__ir_karartma=0.003892 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s2 h09_colab_fark__val_map50__ir_karartma=0.003358 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s1 h09_colab_fark__val_map50__rgb_karartma=0.00347 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s1 h09_colab_fark__val_map50__rgb_karartma=-0.007884 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s2 h09_colab_fark__val_map50__rgb_karartma=0.01203 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09_h01_ref/s2 h09_colab_fark__val_map50__rgb_karartma=0.002375 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_C0/s1 h09b_ref_fark__val_map50__rgb_karartma=0.00347 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_C0/s2 h09b_ref_fark__val_map50__rgb_karartma=0.01203 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_C0/s1 h09b_ref_fark__val_map50__ir_karartma=0.007219 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_C0/s2 h09b_ref_fark__val_map50__ir_karartma=0.003892 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s1 h09b_ref_fark__val_map50__paket_kaybi_p30=0.009186 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s2 h09b_ref_fark__val_map50__paket_kaybi_p30=0.003968 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_C0/s1 h09b_ref_fark__val_map50__paket_kaybi_p50=0.001494 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s1 h09b_ref_fark__val_map50__paket_kaybi_p50=0.001181 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_C0/s2 h09b_ref_fark__val_map50__paket_kaybi_p50=-0.006651 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s2 h09b_ref_fark__val_map50__paket_kaybi_p50=0.009205 ∈ [-0.05,0.05] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s1 h09b_degisen_hucre_toplam=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s2 h09b_degisen_hucre_toplam=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h09b_C0/s1 h09b_kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s1 h09b_kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09b_C0/s2 h09b_kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s2 h09b_kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s1 val_kapi_orani_k21__paket_kaybi_p50=0.9499 ∈ [0.8682305506453372,0.9599223298852874] |
| 🟢 OK | ikincil_aralik | h09_kapi_C0/s2 val_kapi_orani_k21__paket_kaybi_p50=0.8782 ∈ [0.8682305506453372,0.9599223298852874] |
