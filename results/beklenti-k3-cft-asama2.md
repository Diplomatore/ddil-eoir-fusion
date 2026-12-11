# Beklenti Kapısı — kuyruk `k3-cft` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-12-06 22:26* · metrik `val_map50` (max) · beklenti: `k3-cft.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| cft_onucus | 2 | 20.88 | 21, 20.75 | 1445.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | cft_onucus: seed'ler farklı |
| 🟢 OK | aralik | cft_onucus: ort 20.88 ∈ [5.0, 80.2] (Üst: DAMSDet 80.2 (sahne bölmesi SOTA, Guo vd. 2024 T1). Alt: tam koşum çıpası CFT 68.2 (DAMSDet T1); 6/100 epoch ve ısınma içinde → 5'e gevşetildi (yalnız öğrenme kanıtı; COCO ön-eğitimli omurga ilk epoch'larda >0 üretir)) |
| 🟢 OK | ikincil_aralik | cft_onucus/s0 val_tutma__paket_kaybi_p50=0.6165 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | cft_onucus/s1 val_tutma__paket_kaybi_p50=0.3729 ∈ [0.0,0.95] |
| 🔴 İHLAL | ikincil_aralik | cft_onucus/s0 epoch_sure_sn=157.1 ∉ [1,156] |
| 🔴 İHLAL | ikincil_aralik | cft_onucus/s1 epoch_sure_sn=156.3 ∉ [1,156] |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
