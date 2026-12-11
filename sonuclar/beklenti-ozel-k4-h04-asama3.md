# Özel Beklenti Kapısı (§6 tavan) — k4-h04,k3-cft-v2 aşama 3 → **GEÇTİ**
*2026-12-08 03:59* · beklenti `k4-h04.beklenti.json` · varyantlar: cft(n=3), cft_ft20(n=3), cft_ft20_duman(n=1), cft_ft20_md(n=3), cft_ft20_md_duman(n=1)

| seviye | kural | bulgu | kaynak |
|---|---|---|---|
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_ddil_ort − cft_ft20.val_map50_ddil_ort) = +7.881 (n=3; s0 +6.69, s1 +8.99, s2 +7.97) ∈ [-∞, 15.0] | hipotezler/H04.md tavan (d): Δ̄(A−B, DDIL) > +15 |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50 − cft_ft20.val_map50) = +1.111 (n=3; s0 -1.57, s1 +3.17, s2 +1.73) ∈ [-∞, 3.0] | hipotezler/H04.md tavan (e): Δ̄(A−B, temiz) > +3 — tek seed farkı tetiklemez (tur-1 dersi) |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_karartma_ort − cft_ft20.val_map50_karartma_ort) = +11.070 (n=3; s0 +8.22, s1 +12.92, s2 +12.06) ∈ [-∞, 20.0] | hipotezler/H04.md tavan (f): Δ̄(A−B, karartma ort.) > +20 |
| OK | seed_aralik | cft_ft20_md.val_tutma_karartma_ort her seed [0.0, 0.92]: s0=0.7654, s1=0.754, s2=0.7704 | hipotezler/H04.md tavan (a): HERHANGİ bir seed'de Kol A karartma ort./temiz > 0.92 |
| OK | seed_aralik | cft_ft20_md.md_oran_rgb her seed [0.14, 0.16]: s0=0.1521, s1=0.1502, s2=0.1507 | hipotezler/H04.md 'Değişen tek şey' (her seed) |
| OK | seed_aralik | cft_ft20_md.md_oran_ir her seed [0.14, 0.16]: s0=0.151, s1=0.1501, s2=0.1472 | hipotezler/H04.md 'Değişen tek şey' (her seed) |
| OK | seed_aralik | cft_ft20.md_oran_toplam her seed [0.0, 0.0]: s0=0, s1=0, s2=0 | hipotezler/H04.md: Kol B p_d = 0 (her seed) |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_karartma_ort − cft_ft20.val_map50_karartma_ort) = +11.070 (n=3; s0 +8.22, s1 +12.92, s2 +12.06) ∈ [3.0, +∞] | hipotezler/H04.md ÖLDÜR (i): Δ̄(karartma ort.) < +3.0 |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_ddil_ort − cft_ft20.val_map50_ddil_ort) = +7.881 (n=3; s0 +6.69, s1 +8.99, s2 +7.97) ∈ [1.3, +∞] | hipotezler/H04.md ÖLDÜR (ii) / TUT: Δ̄(DDIL) < MDE_DDIL^CFT = 1.3000 (formül taban.MDE_DDIL) |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50 − cft_ft20.val_map50) = +1.111 (n=3; s0 -1.57, s1 +3.17, s2 +1.73) ∈ [-1.0, +∞] | hipotezler/H04.md ÖLDÜR (iii): Δ̄(temiz) < −1.0 (temiz koruma) |
| OK | esli_fark | Δ̄(cft_ft20_md.val_map50_bozulma_ort − cft_ft20.val_map50_bozulma_ort) = +4.446 (n=3; s0 +3.36, s1 +5.76, s2 +4.22) ∈ [0.0, +∞] | hipotezler/H04.md TUT koşulu: Δ̄(mPC) ≥ 0 |
| OK | esli_fark | Δ̄(cft_ft20.val_map50 − cft.val_map50) = -2.367 (n=3; s0 -1.16, s1 -4.68, s2 -1.26) ∈ [-3.0, +∞] | hipotezler/H04.md TUT koşulu 'Kol B geçerli': Δ̄(temiz, B − CFT taban) ≥ −3.0 (değilse İNCELE dalı); referans k3-cft-v2 |
| OK | esli_fark | Δ̄(cft_ft20.val_map50_ddil_ort − cft.val_map50_ddil_ort) = -0.641 (n=3; s0 -0.01, s1 -2.10, s2 +0.18) ∈ [-3.0, 3.0] | hipotezler/H04.md ince ayar tanısı: |Δ̄(DDIL, B − taban)| > 3 → 'ince ayar kendi başına dayanıklılığı değiştiriyor' notu (karar vermez) |
| OK | esli_oran | cft_ft20_md.epoch_sure_sn / cft_ft20.epoch_sure_sn = 155.3/154.1 = 1.008 (n=3) ∈ [-∞, 1.25] | hipotezler/H04.md 'Yan etkiler': epoch_sure_sn > 1.25 × B ise uyarı |
| OK | esli_oran | cft_ft20_md.gecikme_ms / cft_ft20.gecikme_ms = 38.47/38.53 = 0.998 (n=3) ∈ [0.8, 1.25] | hipotezler/H04.md 'Yan etkiler': gecikme_ms değişmemeli (aynı mimari; ölçüm gürültüsü payı ±%25) |
