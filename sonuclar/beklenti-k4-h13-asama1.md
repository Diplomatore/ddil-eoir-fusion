# Beklenti Kapısı — kuyruk `k4-h13` aşama 1 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-09 00:43* · metrik `h13_ana` (max) · beklenti: `k4-h13.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h13_birim | 1 | 1 | 1 | 45.1 |
| h13_duman_K0kay | 1 | 61.63 | 61.63 | 43.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h13_birim: ort 1 ∈ [1, 1] (hipotezler/H13.md geçerlilik kapısı (1): birim testi geçti = 1) |
| 🟢 OK | aralik | h13_duman_K0kay: ort 61.63 ∈ [0.0, 100.0] (mAP50 tanımı (duman: yalnız kod yolu)) |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_f_ihlal=0 ∈ [0,0] |
| 🔴 İHLAL | ikincil_aralik | h13_duman_K0kay/s0 h13_kay_f_ihlal=15 ∉ [0,0] |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_maske_hash_esit=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_esleme_ihlal=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | h13_duman_K0kay/s0 h13_tp_tutarsiz=0 ∈ [0,0] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
