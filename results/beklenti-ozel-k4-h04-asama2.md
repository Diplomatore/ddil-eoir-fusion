# Özel Beklenti Kapısı (§6 tavan) — k4-h04,k3-cft-v2 aşama 2 → **GEÇTİ**
*2026-12-08 03:59* · beklenti `k4-h04.beklenti.json` · varyantlar: cft(n=3), cft_ft20(n=3), cft_ft20_duman(n=1), cft_ft20_md(n=3), cft_ft20_md_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_karartma_ort − cft_ft20.val_map50_karartma_ort) = +8.222 (n=1; s0 +8.22) ∈ [2.0, +∞] | hypotheses/H04.md s0 kapısı ETKİ: Δ_s0(karartma ort.) ≥ +2.0 → tutmazsa DUR, ÖLDÜR (n=1) |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50 − cft_ft20.val_map50) = -1.569 (n=1; s0 -1.57) ∈ [-2.0, +∞] | hypotheses/H04.md s0 kapısı ETKİ: Δ_s0(temiz) ≥ −2.0 |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_ddil_ort − cft_ft20.val_map50_ddil_ort) = +6.687 (n=1; s0 +6.69) ∈ [-∞, 15.0] | hypotheses/H04.md tavan (d): Δ(DDIL) > +15 (n=1'de s0-eşli; kart 's0 kapısı: tavan bayrağı yok') |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50 − cft_ft20.val_map50) = -1.569 (n=1; s0 -1.57) ∈ [-∞, 3.0] | hypotheses/H04.md tavan (e): Δ(temiz) > +3 (s0-eşli) |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_karartma_ort − cft_ft20.val_map50_karartma_ort) = +8.222 (n=1; s0 +8.22) ∈ [-∞, 20.0] | hypotheses/H04.md tavan (f): Δ(karartma ort.) > +20 (s0-eşli) |
| OK | seed_aralik | cft_ft20_md.val_tutma_karartma_ort her seed [0.0, 0.92]: s0=0.7654 | hypotheses/H04.md tavan (a): Kol A karartma ort./temiz > 0.92 (FlexibleFusion 0.87; GF 0.88) |
| OK | seed_aralik | cft_ft20.val_map50 her seed [38.509787, +∞]: s0=40.35 | hypotheses/H04.md s0 GEÇERLİLİK: temiz(B_s0) ≥ temiz(CFT taban s0) − 3.0 = 41.5098 − 3.0 (taban 20261207-081613_cft_s0) → tutmazsa DUR, İNCELE (H04b otomatik açılmaz) |
| OK | esli_oran | cft_ft20_md.epoch_sure_sn / cft_ft20.epoch_sure_sn = 154.7/154.1 = 1.004 (n=1) ∈ [-∞, 1.5] | hypotheses/H04.md s0 GEÇERLİLİK: epoch_sure_sn(A_s0) ≤ 1.5 × B_s0 |
| OK | seed_aralik | cft_ft20_md.md_oran_rgb her seed [0.14, 0.16]: s0=0.1521 | hypotheses/H04.md 'Değişen tek şey': RGB %15 (2948 × 20 = 58.960 örnek, binom σ ≈ 0.0015 → ±0.01 ≈ 6.8σ) |
| OK | seed_aralik | cft_ft20_md.md_oran_ir her seed [0.14, 0.16]: s0=0.151 | hypotheses/H04.md 'Değişen tek şey': IR %15 |
| OK | seed_aralik | cft_ft20.md_oran_toplam her seed [0.0, 0.0]: s0=0 | hypotheses/H04.md: Kol B p_d = 0 (aynı betik) |
