# H14 — kör kayıp kestiricisi (kart `hypotheses/H14.md`) · DURUM: AŞAMA 0 KAPISINDA AÇILMADI (eğitim yok)

**Ebeveynden farkı (tek cümle):** Kol M = H01 + H05 blok modu (dolgu rastgele) + P3'te modalite başına maske kestirim başı ve
w = 1 − sg(m̂) kancası; Kol K = aynı, başsız. **Bu kollar UYGULANMADI:** kartın ön-kayıtlı açılma koşulu adım 3 (yerel aşama 0)
tutmadı → eğitim açılmaz, Colab paketi/defteri üretilmedi.

## Aşama 0 (yerel, 0 L4) — kuyruk `k4-h14-a0`
| adım | dosya / koşum | sonuç |
|---|---|---|
| komşu eşlemesi | `scripts/analysis/h14_asama0.py komsu` → `data/splits/m3fd_sahne_val_komsu.json` (DONDURULDU, sha256 `1d9a620e47ce…`) + `results/analysis/h14_komsu_istatistik.json` | 420 kare, 10 segment; komşu ≠ kendisi, aynı segment, aynı boyut, bloklar bölme meta'sıyla aynı. pHash (64 bit) komşu medyan 8 (vis ve IR), q10–q90 2–18, özdeş pay %9.8 / %9.0; rastgele val çifti medyan 30 |
| T yaması + bayt testi | `scripts/bozulma.py` (EK v2: `paket_kaybi_p{30,50}_zaman`), `scripts/rakip_degerlendir.py` (`--komsu-esleme`, `hepsi` = H11'in 4'ü), `runs/20261209-085818_h14a0_bayt_s0` | 420 kare: 9 ana + 4 H11 ek eski↔yeni bayt-aynı (3780 + 1680 karşılaştırma, 0 fark); T 840 kare-senaryo 0 ihlal (şerit = komşu konumdaş, şerit dışı = ana, öteki modalite aynı); `dolgu.py` ↔ yerel bozulma 0 fark; T şerit piksellerinin %87'si özgünden farklı (komşu özdeş değil) |
| H01 + noop / K0 × T × s0–s2 | `h14_asama0.py degerlendir` (H13 makinesi aynen) | **Δ_kâhin(T) = +0.19 / −0.34 / −1.37 → Δ̄ = −0.51 (sd 0.79), 1/3 pozitif** |
| GF tek-modalite × T | `h11_padding.py degerlendir --model {rgb,ir}_s{0,1,2} --kume ek --senaryolar T` | betimleyici (GF ∪+NMS T satırı tahlilde) |
| kapı | `h14_asama0.py ozet` → `results/analysis/h14_asama0.json` | **AÇILMAZ** (Δ̄_kâhin(T) −0.51 < 2.15; payda koruması 1.0'ın da altında) |

## Dosyalar
| dosya | ne |
|---|---|
| `dolgu.py` | sıfır/gri/satır/zaman dolgusu yalnız ANA senaryonun RNG'si üzerinden (Colab'da pinli k4b `bozulma.py` ile maske kalitesi ölçmek için yazıldı; yerel `bozulma.py` ile bayt-aynı sınandı). Eğitim açılmadığı için yalnız bayt testinde kullanıldı |
| `beklenti_uret_a0.py` | `queues/k4-h14-a0.jsonl` + `.beklenti.json` ön-kayıt üreticisi (kart mtime'ından sonra, koşumdan önce) |
| `backup/` | değişiklik öncesi `bozulma.py`, `rakip_degerlendir.py`, `DEGRADATION.md`, `paket_hazirla.py`, `defter_uret.py` + `SHA256.txt` |

## Nasıl koşulur
```
env/.venv/Scripts/python.exe scripts/analysis/h14_asama0.py komsu          # eşleme dondurulmuşsa yalnız doğrular
env/.venv/Scripts/python.exe scripts/analysis/h14_asama0.py bayt [--n 15]
env/.venv/Scripts/python.exe scripts/analysis/h14_asama0.py degerlendir --seed 0 --kol K0 --run-dir <RUN>
env/.venv/Scripts/python.exe scripts/analysis/h14_asama0.py ozet
env/.venv/Scripts/python.exe scripts/bozulma.py --oztest                 # ana + 6 ek senaryo
```
Not: aşama 0 satırları kuyruk dosyasından tek tek `kosum.py --kuyruk k4-h14-a0 --asama k` ile (her biri ≤ 2.5 dk) koşuldu; aşama
kapıları `beklenti_kontrol.py` ile elle (kuyruk.py `kos` kullanılmadı → `runs/kuyruklar/k4-h14-a0.KUYRUK.done` yok).
