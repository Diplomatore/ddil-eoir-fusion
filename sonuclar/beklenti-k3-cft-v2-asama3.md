# Beklenti Kapısı — kuyruk `k3-cft-v2` aşama 3 → **GEÇTİ**
*2026-12-07 21:32* · metrik `val_map50` (max) · beklenti: `k3-cft-v2.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| cft | 3 | 41.7 | 41.51, 43.03, 40.58 | 15892.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | cft: seed'ler farklı |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | ikincil_aralik | cft/s0 val_tutma__paket_kaybi_p50=0.4018 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | cft/s1 val_tutma__paket_kaybi_p50=0.3989 ∈ [0.0,0.95] |
| 🟢 OK | ikincil_aralik | cft/s2 val_tutma__paket_kaybi_p50=0.4937 ∈ [0.0,0.95] |
| 🟢 OK | aralik | cft: ort 41.7 ∈ [5.0, 80.2] (KULLANICI KARARI 2026-12-07 (koşumdan ÖNCE; k3-cft hiç başlatılmadı): val segment-ayrık (0/10 ortak segment) → test-türevli 68.2±2 aralığı val'e uygulanamaz (sonuclar/teshis-sahne-val-2026-12-07.md). Üst: DAMSDet 80.2 sahne SOTA (sızıntı tavanı; val testten zor olduğu için tutucu). Alt: yalnız patoloji ('öğreniyor'; aşama 2 ile aynı). CFT replikasyonu (68.2 ±2.0, Guo vd. 2024 T1) K5'te kilitli testte BİR KEZ okunur.) |
