Uygulayan: yardımcı ajan (Antigravity yerine)

# EK-SON ek işler raporu (2026-12-10)

## İş 1 — özet betikleri
1. `h15_codec.py ozet --help` → rc=0. Argümanlar: --kok, --bootstrap (vars. 2000), --rng (vars. 0), --gf-yok, --cikti.
2. `h15_codec.py ozet` (varsayılanlar) → **TAMAMLANMADI**. CPU'da ~15 dk (10 dk sınırı aşıldı; kural gereği durduruldu, süreç sonlandırıldı, rc=127 = sonlandırma). Süre blok_bootstrap (2000 örnek × AP) adımında geçiyor. `results/analysis/h15_codec.json` GÜNCELLENMEDİ (110766 B, 2026-12-09 13:56). H05|H01 n değeri bu koşumdan alınamadı.
   - Not: `--bootstrap` düşürmek veya `--gf-yok` varsayılan dışı olduğundan denenmedi; şef kararı gerekir.
3. `h14_gf_T.py` → rc=0. Çıktı: `results/analysis/h14_gf_T.json` (12442 B, 2026-12-10 10:39; önceki 10816 B). Dual T hücresi (`dual_T_betimleyici`, betik çıktısından):
   - koşumlar: s0 20261210-021932_h14a0_dual_noop_s0, s1 20261210-022716_..._s1, s2 20261210-022908_..._s2; eksik: yok
   - dual_paket_T = [28.711, 28.556, 28.408]; h01_paket_T = [31.449, 32.127, 30.601]
   - delta_T_seed = [2.737, 3.572, 2.193]; ort/sd = 2.834 / 0.694; delta_T_pozitif = 3
   - delta_0_ort = 5.645; delta_G_ort = 3.432; delta_S_ort = 2.945
   - R (gri/satır/zaman) = 0.608 / 0.522 / 0.502; D_T_dual_seed = [12.021, 12.230, 13.472]
   - tavan_bilgi: R_T_gt_1_3 = false; delta_T_gt_delta_0_arti_2 = false
   - Tablo hücreleri (zaman): dual (28.56, 0.15), h01 (31.39, 0.76), gf_nms (28.36, 1.57), gf_wbf (29.65, 1.44)
   - H01-GF zaman = [4.89, 3.08, 1.13] ort 3.03; homojen H01-GF zaman = [4.45, 2.45, 0.75] ort 2.55

## İş 2 — hero figürü
- `hero_figur.py sec` rc=0 (uygun 185/420; hero rgb=540, ir=537; toplu 40).
- `hero_figur.py cikar --cihaz cpu` rc=0 (40/40 kare, 227.8 s).
- `hero_figur.py ciz`: 1. deneme rc=1, 2. deneme rc=1, 3. deneme rc=0.
- Yedek: `variants/k4_final_extra/backup/hero_figur.py.1044.bak`.
- Hata (her iki denemede aynı tür; son satırı): `ValueError: unsupported format character 'O' (0x4f) at index 2`
  - Kök neden: `"% Otomatik ... %d" % gid` biçiminde başta "% O" Python % biçimlendirmesince biçim karakteri sanıldı.
  - Düzeltme 1 (satır 362): `["% Otomatik üretildi: scripts/analysis/hero_figur.py ciz ...` → `["%% Otomatik üretildi: ...`
  - Düzeltme 2 (satır 409): `["% Otomatik üretildi: hero_figur.py ciz ...` → `["%% Otomatik üretildi: ...`
  - Etki: yalnız LaTeX yorum satırının başı; çıktıda tek "%" olarak yazıldı. Seçim kuralı/eşik/seed/senaryoya dokunulmadı.
- Seçilen kareler (`kare_secimi.json`): hero rgb = 540, hero ir = 537; toplu 40 kare (rgb düşen 20: 540,547,551,552,554,556,558,562,567,572,574,577,582,591,595,598,600,601,602,606; ir düşen 20: 537,538,541,542,545,549,553,555,559,565,568,573,579,580,581,584,586,596,597,599).
- Üretilen (`results/figures/hero/`): kare_secimi.json, hero_kare_{537,540}.json/.npz, hero_toplu.json, hero_537.tex, hero_540.tex, hero_profil.tex, hero_profil.dat, hero_ana.tex, panel/ (44 PNG), hero_onizleme_537.png, hero_onizleme_540.png (ikisi de VAR).
- LaTeX yerelde yok; .tex derlemesi Overleaf'te doğrulanmalı.

DURUM: DURDU — İş 1'de h15_codec.py ozet varsayılan bootstrap=2000 ile 10 dk sınırını aştı (durduruldu, çıktı yazılmadı); h14_gf_T ve hero (İş 2) TAMAM
