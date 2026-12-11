# Görev (Antigravity ajanı) — DDIL ek işler, 2026-12-10

Çalışma klasörü: `deney_workspace/DDIL-eoir-guvenilirlik-fuzyon` (aşağıda WS). Tüm komutlar WS kökünden.
Python: `env/.venv/Scripts/python.exe` (başka Python KULLANMA; sistem Python bozuk). Her komutta `PYTHONUTF8=1`.
Dil: Türkçe. Rapor dosyası: `results/EK-SON-antigravity-rapor.md`.

## Yasaklar (kesin)
- TEST kümesine dokunma; `DDIL_TEST_KILIDI` ortam değişkenini AYARLAMA; `queues/K5_TEST_KILIDI.json`'a dokunma.
- `baselines/`, `data/`, `runs/`, `queues/`, `hypotheses/` altında hiçbir dosyayı değiştirme/silme.
- Eşik, seçim kuralı, seed, senaryo değiştirme. Sayı uydurma; yalnız betiklerin yazdığı çıktıları raporla.
- Eğitim başlatma. Bu işlerin hepsi CPU'da, birkaç dakikalık.

## İş 1 — özet betikleri
1. `env/.venv/Scripts/python.exe scripts/analysis/h15_codec.py ozet --help` ile argümanları gör, varsayılanlarla `ozet` koş.
2. `env/.venv/Scripts/python.exe scripts/analysis/h14_gf_T.py` koş (dual × T hücresi; çıktı yolu betikte).
3. Rapora: komut, rc, üretilen/değişen dosyalar (yol + boyut), H05|H01 n ve dual T hücresi değerleri (betik çıktısından kopya).

## İş 2 — hero figürü (hiç çalışmamış kod; hata çıkması beklenir)
Sırayla: `scripts/analysis/hero_figur.py sec` → `cikar --cihaz cpu` → `ciz`. Çıktı `results/figures/hero/`.
- Hata çıkarsa: yalnız hatanın kendisini düzelten EN KÜÇÜK değişikliği yap. Önce dosyanın yedeğini
  `variants/k4_final_extra/backup/hero_figur.py.<saat>.bak` olarak al. Kare seçim kuralına (betik başlığı) ASLA dokunma.
- Her düzeltmeyi rapora yaz: hata mesajı (son 5 satır), kök neden, değiştirilen satırlar (önce/sonra).
- 3 denemede çözülmeyen hata olursa DUR ve raporla.
- Bitince rapora: `kare_secimi.json`'daki seçilen kare kimlikleri, üretilen dosya listesi, `hero_onizleme_*.png` var mı.

## Bitiş
Raporun en sonuna tek satır: `DURUM: TAMAM` ya da `DURUM: DURDU — <neden>`.
