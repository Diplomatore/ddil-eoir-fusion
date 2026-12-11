# Beklenti Kapısı — kuyruk `k5-l4` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-09 20:25* · metrik `k5_map50` (max) · beklenti: `k5-l4.beklenti.json` · 90 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| k5_dual-test | 3 | 47.94 | 48.43, 47.41, 47.99 | 581.3 |
| k5_rgb-test | 3 | 41.33 | 40.67, 41.69, 41.64 | 571.1 |
| k5_ir-test | 3 | 39.4 | 40.45, 36.26, 41.5 | 527.9 |
| k5_h01-test | 3 | 51.09 | 50.23, 50.78, 52.26 | 618.1 |
| k5_kolA-test | 3 | 61.51 | 61.33, 62.1, 61.11 | 1281.5 |
| k5_kolB-test | 3 | 60.98 | 61.2, 61.26, 60.47 | 1225.5 |
| k5_cft-test | 3 | 61.11 | 62.38, 60.51, 60.45 | 830.0 |
| k5_kahin_h01_noop-test | 3 | 29.5 | 28.94, 28.58, 30.99 | 422.8 |
| k5_kahin_h01_K0-test | 3 | 38.49 | 37.44, 38.34, 39.68 | 424.8 |
| k5_kahin_dual_noop-test | 3 | 19.84 | 20.62, 19.49, 19.42 | 389.7 |
| k5_kahin_dual_K0-test | 3 | 24.94 | 25.12, 25.41, 24.28 | 409.3 |
| k5_h07N-test | 3 | 52.87 | 52.42, 53.05, 53.14 | 334.2 |
| k5_h07D-test | 3 | 53.5 | 53.94, 53.52, 53.04 | 371.7 |
| k5_h07tani-test | 3 | 48.81 | 49.07, 48.06, 49.3 | 311.4 |
| k5_h02-test | 3 | 50.83 | 50.14, 51.59, 50.75 | 524.7 |
| k5_h05-test | 3 | 49.74 | 48.22, 49.02, 51.98 | 505.8 |
| k5_ood_flir_dual-test | 3 | 39.26 | 40.71, 37.35, 39.71 | 347.7 |
| k5_ood_flir_rgb-test | 3 | 40.91 | 40.6, 41.01, 41.1 | 405.4 |
| k5_ood_flir_ir-test | 3 | 33.52 | 32.64, 32.22, 35.69 | 325.9 |
| k5_ood_flir_h01-test | 3 | 47 | 48.61, 44.68, 47.71 | 406.6 |
| k5_ood_flir_cft-test | 3 | 58.7 | 58.69, 59.76, 57.66 | 890.4 |
| k5_ood_flir_kolA-test | 3 | 66.06 | 67.25, 66.92, 64.02 | 1005.5 |
| k5_ood_flir_kolB-test | 3 | 60.48 | 60.71, 63.22, 57.51 | 861.7 |
| k5_ood_llvip_dual-test | 3 | 34.92 | 41.09, 30.54, 33.13 | 1154.3 |
| k5_ood_llvip_rgb-test | 3 | 30.2 | 32.91, 25.93, 31.77 | 950.4 |
| k5_ood_llvip_ir-test | 3 | 32.68 | 39.91, 27.93, 30.18 | 855.4 |
| k5_ood_llvip_h01-test | 3 | 48.11 | 48.17, 48.33, 47.83 | 1141.7 |
| k5_ood_llvip_cft-test | 3 | 63.93 | 61.79, 67.5, 62.5 | 3262.2 |
| k5_ood_llvip_kolA-test | 3 | 70.38 | 71, 70.76, 69.37 | 3301.4 |
| k5_ood_llvip_kolB-test | 3 | 66.58 | 67, 67.77, 64.97 | 2934.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | k5_dual-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_rgb-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ir-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_h01-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_kolA-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_kolB-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_cft-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_kahin_h01_noop-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_kahin_h01_K0-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_kahin_dual_noop-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_kahin_dual_K0-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_h07N-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_h07D-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_h07tani-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_h02-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_h05-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_flir_dual-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_flir_rgb-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_flir_ir-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_flir_h01-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_flir_cft-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_flir_kolA-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_flir_kolB-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_llvip_dual-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_llvip_rgb-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_llvip_ir-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_llvip_h01-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_llvip_cft-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_llvip_kolA-test: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | k5_ood_llvip_kolB-test: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | k5_dual-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_dual-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_dual-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_rgb-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_rgb-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_rgb-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ir-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ir-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ir-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h01-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h01-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h01-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_kolA-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_kolA-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_kolA-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_kolB-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_kolB-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_kolB-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_cft-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_cft-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_cft-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07N-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07N-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07N-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07D-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07D-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07D-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07tani-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07tani-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h07tani-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h02-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h02-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h02-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h05-test/s0 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h05-test/s1 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_h05-test/s2 k5_n_goruntu=831 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_dual-test/s0 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_dual-test/s1 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_dual-test/s2 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_rgb-test/s0 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_rgb-test/s1 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_rgb-test/s2 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_ir-test/s0 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_ir-test/s1 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_ir-test/s2 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_h01-test/s0 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_h01-test/s1 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_h01-test/s2 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_cft-test/s0 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_cft-test/s1 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_cft-test/s2 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolA-test/s0 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolA-test/s1 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolA-test/s2 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolB-test/s0 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolB-test/s1 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolB-test/s2 k5_n_goruntu=1013 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_dual-test/s0 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_dual-test/s1 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_dual-test/s2 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_rgb-test/s0 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_rgb-test/s1 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_rgb-test/s2 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_ir-test/s0 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_ir-test/s1 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_ir-test/s2 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_h01-test/s0 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_h01-test/s1 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_h01-test/s2 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_cft-test/s0 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_cft-test/s1 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_cft-test/s2 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolA-test/s0 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolA-test/s1 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolA-test/s2 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolB-test/s0 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolB-test/s1 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolB-test/s2 k5_n_goruntu=3463 ∈ [831,3463] |
| 🟢 OK | ikincil_aralik | k5_dual-test/s0 test_tutma__paket_kaybi_p50=0.4258 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_dual-test/s2 test_tutma__paket_kaybi_p50=0.4096 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_dual-test/s1 test_tutma__paket_kaybi_p50=0.406 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_rgb-test/s0 test_tutma__paket_kaybi_p50=0.4839 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_rgb-test/s1 test_tutma__paket_kaybi_p50=0.5054 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_rgb-test/s2 test_tutma__paket_kaybi_p50=0.4934 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ir-test/s0 test_tutma__paket_kaybi_p50=0.519 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ir-test/s1 test_tutma__paket_kaybi_p50=0.5175 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ir-test/s2 test_tutma__paket_kaybi_p50=0.5177 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h01-test/s0 test_tutma__paket_kaybi_p50=0.5762 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h01-test/s1 test_tutma__paket_kaybi_p50=0.5629 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h01-test/s2 test_tutma__paket_kaybi_p50=0.593 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_kolA-test/s0 test_tutma__paket_kaybi_p50=0.6062 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_kolA-test/s1 test_tutma__paket_kaybi_p50=0.619 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_kolA-test/s2 test_tutma__paket_kaybi_p50=0.6645 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_kolB-test/s0 test_tutma__paket_kaybi_p50=0.4821 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_kolB-test/s1 test_tutma__paket_kaybi_p50=0.5354 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_kolB-test/s2 test_tutma__paket_kaybi_p50=0.5453 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_cft-test/s0 test_tutma__paket_kaybi_p50=0.4713 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_cft-test/s1 test_tutma__paket_kaybi_p50=0.5214 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_cft-test/s2 test_tutma__paket_kaybi_p50=0.5512 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07N-test/s0 test_tutma__paket_kaybi_p50=0.4305 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07N-test/s1 test_tutma__paket_kaybi_p50=0.4661 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07N-test/s2 test_tutma__paket_kaybi_p50=0.515 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07D-test/s0 test_tutma__paket_kaybi_p50=0.73 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07D-test/s1 test_tutma__paket_kaybi_p50=0.6602 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07D-test/s2 test_tutma__paket_kaybi_p50=0.6584 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07tani-test/s0 test_tutma__paket_kaybi_p50=0.5705 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07tani-test/s1 test_tutma__paket_kaybi_p50=0.5819 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h07tani-test/s2 test_tutma__paket_kaybi_p50=0.5678 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h02-test/s0 test_tutma__paket_kaybi_p50=0.5048 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h02-test/s1 test_tutma__paket_kaybi_p50=0.5475 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h02-test/s2 test_tutma__paket_kaybi_p50=0.5548 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h05-test/s0 test_tutma__paket_kaybi_p50=0.8617 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h05-test/s1 test_tutma__paket_kaybi_p50=0.8537 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_h05-test/s2 test_tutma__paket_kaybi_p50=0.8587 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_dual-test/s0 test_tutma__paket_kaybi_p50=0.1171 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_dual-test/s1 test_tutma__paket_kaybi_p50=0.1147 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_dual-test/s2 test_tutma__paket_kaybi_p50=0.1061 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_rgb-test/s0 test_tutma__paket_kaybi_p50=0.4705 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_rgb-test/s1 test_tutma__paket_kaybi_p50=0.5276 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_rgb-test/s2 test_tutma__paket_kaybi_p50=0.4862 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_ir-test/s0 test_tutma__paket_kaybi_p50=0.5136 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_ir-test/s1 test_tutma__paket_kaybi_p50=0.5253 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_ir-test/s2 test_tutma__paket_kaybi_p50=0.526 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_h01-test/s0 test_tutma__paket_kaybi_p50=0.1822 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_h01-test/s1 test_tutma__paket_kaybi_p50=0.2207 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_h01-test/s2 test_tutma__paket_kaybi_p50=0.2804 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_cft-test/s0 test_tutma__paket_kaybi_p50=0.3481 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_cft-test/s1 test_tutma__paket_kaybi_p50=0.3802 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_cft-test/s2 test_tutma__paket_kaybi_p50=0.4339 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolA-test/s0 test_tutma__paket_kaybi_p50=0.4404 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolA-test/s1 test_tutma__paket_kaybi_p50=0.4334 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolA-test/s2 test_tutma__paket_kaybi_p50=0.4793 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolB-test/s0 test_tutma__paket_kaybi_p50=0.3432 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolB-test/s1 test_tutma__paket_kaybi_p50=0.3595 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_flir_kolB-test/s2 test_tutma__paket_kaybi_p50=0.4063 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_dual-test/s0 test_tutma__paket_kaybi_p50=0.4296 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_dual-test/s1 test_tutma__paket_kaybi_p50=0.383 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_dual-test/s2 test_tutma__paket_kaybi_p50=0.3188 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_rgb-test/s0 test_tutma__paket_kaybi_p50=0.5037 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_rgb-test/s1 test_tutma__paket_kaybi_p50=0.5186 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_rgb-test/s2 test_tutma__paket_kaybi_p50=0.524 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_ir-test/s0 test_tutma__paket_kaybi_p50=0.4422 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_ir-test/s1 test_tutma__paket_kaybi_p50=0.4926 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_ir-test/s2 test_tutma__paket_kaybi_p50=0.4975 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_h01-test/s0 test_tutma__paket_kaybi_p50=0.4691 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_h01-test/s1 test_tutma__paket_kaybi_p50=0.4293 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_h01-test/s2 test_tutma__paket_kaybi_p50=0.4546 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_cft-test/s0 test_tutma__paket_kaybi_p50=0.1086 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_cft-test/s1 test_tutma__paket_kaybi_p50=0.1844 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_cft-test/s2 test_tutma__paket_kaybi_p50=0.1821 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolA-test/s0 test_tutma__paket_kaybi_p50=0.447 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolA-test/s1 test_tutma__paket_kaybi_p50=0.4027 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolA-test/s2 test_tutma__paket_kaybi_p50=0.4068 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolB-test/s0 test_tutma__paket_kaybi_p50=0.131 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolB-test/s1 test_tutma__paket_kaybi_p50=0.1371 ∈ [0.0,1.0] |
| 🟢 OK | ikincil_aralik | k5_ood_llvip_kolB-test/s2 test_tutma__paket_kaybi_p50=0.168 ∈ [0.0,1.0] |
| 🟢 OK | min_kosum | 90 başarılı koşum (en az 88) |
| 🟢 OK | aralik | k5_dual-test: ort 47.94 ∈ [24.67, 82.5] (alt = val temiz ort 32.67 (n=3; runs 20261206-145017, 20261206-170559, 20261206-192142) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_rgb-test: ort 41.33 ∈ [17.88, 82.5] (alt = val temiz ort 25.88 (n=3; runs 20261206-133058, 20261206-154644, 20261206-180202) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_ir-test: ort 39.4 ∈ [23.83, 82.5] (alt = val temiz ort 31.83 (n=3; runs 20261206-141059, 20261206-162645, 20261206-184217) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_h01-test: ort 51.09 ∈ [27.03, 82.5] (alt = val temiz ort 35.03 (n=3; runs 20261207-044840, 20261207-054530, 20261207-064208) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_kolA-test: ort 61.51 ∈ [32.45, 80.2] (alt = val temiz ort 40.45 (n=3; runs 20261207-220321, 20261208-000219, 20261208-020110) − 8 (3 × blok-bootstrap SD 2.6); üst 80.2 = DAMSDet M3FD mAP50 (Guo vd. 2024 T1, SOTA) — CFT ailesi bunu aşamaz) |
| 🟢 OK | aralik | k5_kolB-test: ort 60.98 ∈ [31.34, 80.2] (alt = val temiz ort 39.34 (n=3; runs 20261207-230312, 20261208-010208, 20261208-030047) − 8 (3 × blok-bootstrap SD 2.6); üst 80.2 = DAMSDet M3FD mAP50 (Guo vd. 2024 T1, SOTA) — CFT ailesi bunu aşamaz) |
| 🟢 OK | aralik | k5_cft-test: ort 61.11 ∈ [33.7, 80.2] (alt = val temiz ort 41.70 (n=3; runs 20261207-081613, 20261207-124014, 20261207-170535) − 8 (3 × blok-bootstrap SD 2.6); üst 80.2 = DAMSDet M3FD mAP50 (Guo vd. 2024 T1, SOTA) — CFT ailesi bunu aşamaz) |
| 🟢 OK | aralik | k5_h07N-test: ort 52.87 ∈ [30.22, 82.5] (alt = val temiz ort 38.22 (n=3; runs 20261208-210145, 20261208-215730, 20261208-225228) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_h07D-test: ort 53.5 ∈ [30.2, 82.5] (alt = val temiz ort 38.20 (n=3; runs 20261209-014541, 20261209-043907, 20261209-053808) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_h07tani-test: ort 48.81 ∈ [27.33, 82.5] (alt = val temiz ort 35.33 (n=3; runs 20261208-234737, 20261209-002655, 20261209-010612) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_h02-test: ort 50.83 ∈ [27.59, 82.5] (alt = val temiz ort 35.59 (n=3; runs 20261208-051836, 20261208-121144, 20261208-131106) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_h05-test: ort 49.74 ∈ [26.28, 82.5] (alt = val temiz ort 34.28 (n=1; runs 20261208-100019) − 8 (3 × blok-bootstrap SD 2.6); üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🔴 İHLAL | aralik | k5_cft-test: ort 61.11 ∉ [66.2, 70.2] (CFT replikasyon çıpası: Qingyun vd. CFT M3FD sahne testi mAP50 68.2 (DAMSDet T1 aktarımı) ± 2.0 (literatur-cipa §3)) |
| 🟢 OK | aralik | k5_kahin_h01_noop-test: ort 29.5 ∈ [12.55, 82.5] (k5_map50 = p50 mAP50; val ort 20.55 (n=3, runs *_h13_h01_noop_s*) − 8; üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_kahin_h01_K0-test: ort 38.49 ∈ [18.72, 82.5] (k5_map50 = p50 mAP50; val ort 26.72 (n=3, runs *_h13_h01_K0_s*) − 8; üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_kahin_dual_noop-test: ort 19.84 ∈ [5.38, 82.5] (k5_map50 = p50 mAP50; val ort 13.38 (n=3, runs *_h13_dual_noop_s*) − 8; üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_kahin_dual_K0-test: ort 24.94 ∈ [10.16, 82.5] (k5_map50 = p50 mAP50; val ort 18.16 (n=3, runs *_h13_dual_K0_s*) − 8; üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz) |
| 🟢 OK | aralik | k5_ood_flir_dual-test: ort 39.26 ∈ [0.5, 80.0] (sıfır-atış; M3FD→flir aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_flir_rgb-test: ort 40.91 ∈ [0.5, 80.0] (sıfır-atış; M3FD→flir aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_flir_ir-test: ort 33.52 ∈ [0.5, 80.0] (sıfır-atış; M3FD→flir aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_flir_h01-test: ort 47 ∈ [0.5, 80.0] (sıfır-atış; M3FD→flir aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_flir_cft-test: ort 58.7 ∈ [0.5, 80.0] (sıfır-atış; M3FD→flir aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_flir_kolA-test: ort 66.06 ∈ [0.5, 80.0] (sıfır-atış; M3FD→flir aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_flir_kolB-test: ort 60.48 ∈ [0.5, 80.0] (sıfır-atış; M3FD→flir aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_llvip_dual-test: ort 34.92 ∈ [0.5, 97.6] (sıfır-atış; M3FD→llvip aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_llvip_rgb-test: ort 30.2 ∈ [0.5, 97.6] (sıfır-atış; M3FD→llvip aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_llvip_ir-test: ort 32.68 ∈ [0.5, 97.6] (sıfır-atış; M3FD→llvip aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_llvip_h01-test: ort 48.11 ∈ [0.5, 97.6] (sıfır-atış; M3FD→llvip aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_llvip_cft-test: ort 63.93 ∈ [0.5, 97.6] (sıfır-atış; M3FD→llvip aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_llvip_kolA-test: ort 70.38 ∈ [0.5, 97.6] (sıfır-atış; M3FD→llvip aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz) |
| 🟢 OK | aralik | k5_ood_llvip_kolB-test: ort 66.58 ∈ [0.5, 97.6] (sıfır-atış; M3FD→llvip aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
