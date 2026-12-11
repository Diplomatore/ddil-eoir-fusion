# Beklenti Kapısı — kuyruk `k4-h13b` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-09 04:00* · metrik `h13b_ana` (max) · beklenti: `k4-h13b.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h13b_h01_Kpters | 1 | 15.16 | 15.16 | 189.7 |
| h13b_h01_Kpikisi | 1 | 14.57 | 14.57 | 180.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_f_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_olcek_sapma_maks=1.703e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_olcek_sapma_maks=1.703e-08 ∈ [0.0,1e-06] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_phat_fark_maks=0 ∈ [0.0,1e-12] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_phat_fark_maks=0 ∈ [0.0,1e-12] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_phat_ref_eksik=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_phat_ref_eksik=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_ref_eksik=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_ref_eksik=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13_esleme_denetlenen=1680 ∈ [1680,1680] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13_esleme_denetlenen=1680 ∈ [1680,1680] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_noop_esit_senaryo=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_noop_esit_senaryo=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_Kp_esit_senaryo=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_Kp_esit_senaryo=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13b_h01_Kpters/s0 h13b_tespit_orani_min=0.3246 ∈ [0.3,1000000000.0] |
| 🔴 İHLAL | ikincil_aralik | h13b_h01_Kpikisi/s0 h13b_tespit_orani_min=0.08606 ∉ [0.3,1000000000.0] |
| 🟢 OK | sure_orani | h13b_h01_Kpikisi/h13b_h01_Kpters süre oranı 0.95 ≤ 3.0 |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
