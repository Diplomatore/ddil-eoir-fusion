# Beklenti Kapısı — kuyruk `k4-h15-v2` aşama 1 → **GEÇTİ**
*2026-12-09 10:01* · metrik `h15_ana` (max) · beklenti: `k4-h15-v2.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h15_dogrula_yolo | 1 | 1 | 1 | 0.6 |
| h15_hazirla_cft | 1 | 1 | 1 | 245.0 |
| h15_oztest_cft | 1 | 1 | 1 | 165.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h15_dogrula_yolo: ort 1 ∈ [1, 1] (hipotezler/H15.md geçerlilik kapısı aşama 1; h15_ana = v2 yapısal kapı (ŞEF KARARI 2026-12-09 (İNCELE kapandı; model değerlendirmesi görülmeden, araç sağlaması ölçümleriyle))) |
| 🟢 OK | aralik | h15_hazirla_cft: ort 1 ∈ [1, 1] (hipotezler/H15.md geçerlilik kapısı aşama 1; h15_ana = v2 yapısal kapı (ŞEF KARARI 2026-12-09 (İNCELE kapandı; model değerlendirmesi görülmeden, araç sağlaması ölçümleriyle))) |
| 🟢 OK | aralik | h15_oztest_cft: ort 1 ∈ [1, 1] (hipotezler/H15.md geçerlilik kapısı aşama 1; h15_ana = v2 yapısal kapı (ŞEF KARARI 2026-12-09 (İNCELE kapandı; model değerlendirmesi görülmeden, araç sağlaması ölçümleriyle))) |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_bayrak_b=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_bayrak_b=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_bayrak_c_yapisal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_bayrak_c_yapisal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_c_deblok_kapali_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_c_deblok_kapali_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_bayrak_c_dis16=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_bayrak_c_dis16=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_ikinci_calisma_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_ikinci_calisma_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_onbellek_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_hazirla_cft/s0 h15_onbellek_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_onbellek_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_bayrak_e_v2=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_bayrak_e_v2=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_sizinti_U_dokulu_maks=0.1864 ∈ [0.0,0.3] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_sizinti_U_dokulu_maks=0.1877 ∈ [0.0,0.3] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_sizinti_Z_dokulu_maks=0.266 ∈ [0.0,0.3] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_sizinti_Z_dokulu_maks=0.2693 ∈ [0.0,0.3] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_bayrak_d_psnr=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_bayrak_d_psnr=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_psnr_y_min=42.96 ∈ [32.0,99.0] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_psnr_y_min=43.13 ∈ [32.0,99.0] |
| 🟢 OK | ikincil_aralik | h15_dogrula_yolo/s0 h15_kol_z_beklentiyle_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h15_hazirla_cft/s0 h15_kol_z_beklentiyle_ayni=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h15_oztest_cft/s0 h15_kol_z_beklentiyle_ayni=1 ∈ [1,1] |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
