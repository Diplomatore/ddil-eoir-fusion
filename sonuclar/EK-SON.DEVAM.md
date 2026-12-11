# EK-SON devam notu (deney-yürütücü, 2026-12-09; şef isteğiyle güvenli noktada durdu)

## Tamamlanan
- Kuyruk **k4-ek-son** YAZILDI (başlatılmadı): `kuyruk/k4-ek-son.jsonl` (6 satır) + `kuyruk/k4-ek-son.beklenti.json` (satırlardan ÖNCE yazıldı; H15/H14 kart tavanları, yerel GTX ref kuralı).
  - a1 `ek_son_onkontrol` (CPU) · a2 `h15_h05` s1 + `h14a0_dual_noop` s0 (GPU) · a3 `h15_h05` s2 + `h14a0_dual_noop` s1/s2 (GPU). Tahmini ≈ 22 dk GPU.
  - Başlatma (şef, k5-yerel-cft bitince): `SK/kuyruk.py --kok WS kos k4-ek-son --kademeli`
- Üretici/sarmalayıcı: `varyantlar/k4_ek_son/kuyruk_uret.py`, `kos.py` (metrik `ek_son_ana` ekler), `on_kontrol.py` (foreground koştu: GEÇTİ, 0 ihlal; H05 s1/s2 sha yerel = Drive = agirliklar.json).
- Kod değişiklikleri (yedek + SHA: `varyantlar/k4_ek_son/yedek/`): `scripts/analiz/h14_asama0.py` (`degerlendir --model dual`, yalnız noop; H01 yolu aynı), `scripts/analiz/h14_gf_T.py` (dual × T hücresi + `dual_T_betimleyici`: Δ_T, R_T yerel GTX paydası; `main(cikti, kok_dual)`).
- CPU dumanları (val DIŞI 12 kare, scratch): h15_h05_s1 7 senaryo + kos.py → OK; dual × T noop + kos.py → OK; test_ anahtarı yok.
- Özet kuru testi: `varyantlar/k4_ek_son/ozet_kuru_test.py --tam` → 11/11 (H05|H01 n = 3; dual T hücresi dolu; dual dışı hücreler mevcut h14_gf_T.json ile aynı).

## Kalan (sırayla)
1. `varyantlar/k4_ek_son/README.md` (ebeveynden fark + nasıl koşulur) — yazılmadı.
2. Hero figürü: `scripts/analiz/hero_figur.py` YAZILDI, HİÇ KOŞULMADI. Sıra: `hero_figur.py sec` → `cikar --cihaz cpu` (40 kare × 2 model × 6 girdi, tahmini 2–4 dk CPU) → `ciz`. Çıktı `sonuclar/figur/hero/`. Kare seçim kuralı betik başlığında (GT + RNG; model çıktısı yok). İlk koşumda hata ayıklama beklenir (hiç çalıştırılmadı).
3. Kuyruk bitince: `h15_kodek.py ozet`, `h14_gf_T.py`; H15/H14 kart Sonuç notu (tahlilci).

## Açık riskler
- H05|H01 çifti h15 ozet'te ad metni "n=1 tanısal" kalır (n = 3 hesaplanır, etiket betimleyici).
- Dual T `h13_c_oran_fark_maks` yalnız val'de hesaplanır (dumanda yoktu; h13 dual noop koşumlarında 0.0).
- LaTeX yerelde yok → TikZ çıktısı Overleaf'te derlenerek doğrulanmalı.
