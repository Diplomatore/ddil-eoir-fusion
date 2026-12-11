# Beklenti Kapısı — kuyruk `k4-h09b` aşama 2 → **GEÇTİ**
*2026-12-08 13:57* · metrik `h09b_ana` (max) · beklenti: `k4-h09b.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| h09b_C0 | 1 | 21.01 | 21.01 | 91.8 |
| h09b_h01_noop | 1 | 21.32 | 21.32 | 62.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | h09b_C0: ort 21.01 ∈ [20.99712551409135, 21.017125514091354] (H09b.md tavan (a): C0 yeniden değerlendirmesi ↔ H09 C0 (20261208-131227) IR karartma 21.007126 ± 0.01) |
| 🟢 OK | aralik | h09b_h01_noop: ort 21.32 ∈ [21.31096990904642, 21.33096990904642] (H09b.md tavan (b): H01-noop ↔ H09 H01 ref (20261208-133011) p50 21.320970 ± 0.01) |
| 🟢 OK | ikincil_aralik | h09b_C0/s0 h09b_ref_fark__val_map50__rgb_karartma=0 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h09b_C0/s0 h09b_ref_fark__val_map50__ir_karartma=0 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s0 h09b_ref_fark__val_map50__paket_kaybi_p30=0 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h09b_C0/s0 h09b_ref_fark__val_map50__paket_kaybi_p50=0 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s0 h09b_ref_fark__val_map50__paket_kaybi_p50=0 ∈ [-0.01,0.01] |
| 🟢 OK | ikincil_aralik | h09b_C0/s0 h09b_kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s0 h09b_kanca_katman_sayisi=3 ∈ [3,3] |
| 🟢 OK | ikincil_aralik | h09b_h01_noop/s0 h09b_degisen_hucre_toplam=0 ∈ [0,0] |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
