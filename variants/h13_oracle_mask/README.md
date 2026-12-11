# H13 — kâhin kayıp maskesi × dolgu (yerel, 0 L4)

**Ebeveynden farkı (tek cümle):** Yeniden eğitim yok. H01 (ve tanı için taban dual) sabit ağırlıklarında, H09b'nin `Concat` 21–23
kancasına bozulma kaydından gelen kayıp maskesi M_m verilir (noop / K0 / KR / Kp / K0-kay) ve val'de `paket_kaybi_p30/p50` sıfır,
gri ve önceki-satır dolgularıyla değerlendirilir. Kart: `hypotheses/H13.md`.

## Dosyalar
| dosya | ne |
|---|---|
| `scripts/analysis/h13_kahin_dolgu.py` | `birim` · `degerlendir --model h01\|dual --seed k --kol noop\|K0\|KR\|Kp\|K0kay` · `ozet` → `results/analysis/h13_kahin_dolgu.json`. `h09_gate_intervention` (maske üreticisi), `h09b_decomposition` (Concat kancası, K0 referansı), `h11_padding` (dolgu senaryoları, mekanizma sayacı, kosum_bul), `bozulma.py`, `rakip_degerlendir.py` **içe aktarılır, değiştirilmez** |
| `beklenti_uret.py` | `queues/k4-h13.beklenti.json` ön-kayıt üreticisi (dosya ya da h13 koşumu varsa DURUR) |
| `ozet_kuru_test.py` | sahte koşumlarla (geçici kök) etiket / alt not / H14 / tavan (a)(c)(f)(g) mantığı, 12 durum |

Rakip koduna, `bozulma.py`'ye, H09/H09b/H11 betiklerine dokunulmadı.

## Uygulama ayrıntıları (kartın bıraktığı boşluklar)
- **Maske:** `kayip_seritler(h1, ANA senaryo, id, 0)` (H02) ve `H11.kayip_seritleri` iki bağımsız yeniden üretim, eşit olmalı (assert) ve `boz()` bilgisiyle (düşen modalite, şerit sayısı) eşleşmeli. Hücre maskesi `H9.Mudahale.hucre_maske` (ortalama havuz, ≥ 0.5). Her kolda (noop dahil) hesaplanır, kare başına sha256 (piksel maskesi + 3 katman hücre maskesi) → (c) üç dolguda karşılaştırılır.
- **KR:** ayakta kalan × (1 + M_m) (2'nin kuvveti, tam). **Kp:** p̂ = Σ kayıp satır / h1 (bozulma kaydı), düşen × float32(1 − p̂), bütün hücreler. Model FP32 (`.float()`), sapma ≈ 1e-8.
- **K0-kay tohumu:** kart `random.Random(hash(id, seed, "h13kay"))`. Python `hash()` str'de süreç başına tuzlu olduğundan tohum = `sha256("<id>|<bozulma_seed>|h13kay")` ilk 8 bayt. Anlam aynı, süreçler arası deterministik. Kaydırma kare başına sabit (p30/p50 ve üç dolguda aynı).
- **K0-kay ve (f):** şerit sayısı, kayıp piksel sayısı ve k21/k22 (stride 8/16) hücre sayısı kare başına **tam** eşit (`h13_kay_f_ihlal`). **k23 (stride 32)** hücresi iki 16-satır şeridini kapsar (val'de üst dolgu 16 px). Tek sayılı kaydırma şerit eşleşmesini değiştirdiği için k23 maskeli hücre sayısı kare başına değişir (duman: p30 +0.034, p50 −0.051 oran farkı). Bu fark (f) bayrağına girmez, `h13_kay_k23_hucre_farkli_kare` ve `h13_kay_hucre_orani_fark__*__k23` olarak betimleyici yazılır.
- **Tavan (a)** referansı YEREL H11 koşumları: s0 `20261208-145450_h11_h01_ref_s0` (sıfır) / `20261208-145928_h11_h01_s0` (gri/satır), s1/s2 ve dual için `kosum_bul(h11_<m>_ref | h11_<m>)` (koşum anında, değerler fark metriği olarak yazılır: `h13_a_fark__*`, `h13_a_fark_maks`).
- **Tavan (b):** H01 K0 sıfır ↔ `20261208-140003_h09b_h01_K0_s0` (s0 zorunlu), s1/s2 `h09b_h01_K0` (k4-h09-n3) varsa. **(c)** oran referansı H09b K0 s0 koşumu (maske modelden bağımsız).
- **Tavan (d)** kartta "p50_f > temiz − 1.0" (H11'deki +1.0 değil), yalnız kâhin kollarında (K0, KR, Kp, K0-kay). Temiz = modelin kendi metrics.json `val_map50`'si (H11 ile aynı).
- **Bootstrap (karar dışı):** 10 sahne bloğu × 2.000, rng 0. Aynı blok örneği üç seed'e uygulanır, seed-ortalama Δ'lardan R_G, R_S, L_0 (preds düzeyi mAP50).

## Koşumlar
| adım | koşum | durum |
|---|---|---|
| birim testi (CPU, kuyruk dışı, scratchpad) | 3 eğitim görüntüsü × 6 senaryo, H01 s0 + dual s0 | 32/32 kontrol geçti (≈ 52 s) |
| duman (CPU, kuyruk dışı, scratchpad) | m3fd_duman/train ilk 6 görüntü × 6 senaryo, H01 5 kol + dual K0 | 6/6 rc 0, f ihlal 0, maske hash eşit, eşleme ihlali 0 |
| ozet kuru testi | `ozet_kuru_test.py` | 12/12 |
| k4-h13 aşama 1 (GPU) | `runs/20261209-004213_h13_duman_K0kay_s0`: `h13_kay_f_ihlal` = 15 (piksel 9 + k21 6) → KUYRUK-DURDU | Neden: m3fd_duman/train'de model-girdi yüksekliği 16'nın katı olmayan 2 kare (280×440 → h1 408, 520×880 → h1 379; kısmi son şerit). Dairesel şerit kaydırması kısmi şeridi taşıyınca piksel/k21 sayısı değişir (3 kare × 3 dolgu). Modelsiz sayım: val (420 kare, h1 480/448) × 2 senaryo = 840 karede piksel/k21/k22 farkı **0**. Kod hatası değil, (f) tanımı değişmedi |
| **k4-h13-v2** | `queues/k4-h13-v2.jsonl` (23 satır, yalnız duman `--bolum-dir variants/h13_oracle_mask/duman_h16` = smoke/train'in tam-şeritli 62 karesi; `coco.json` süzülmüş, `images_*` junction → `data/m3fd_duman/train`) + `k4-h13-v2.beklenti.json` (v1 ile bayt-aynı). CPU doğrulaması: kay f ihlal 0, kısmi-şeritli kare 0. Kırılım metrikleri eklendi (`h13_kay_{serit,piksel}_farkli`, `h13_kay_hucre_farkli_k21/k22`, `h13_kay_kismi_serit_kare`), stdout artık kay ihlalini de basar | şef başlatır |
| ~~kuyruk~~ (v1, aşama 1'de durdu) | `queues/k4-h13.jsonl` 23 satır: a1 birim (GPU+CPU) + duman · a2 H01 s0 × 5 kol · a3 H01 s1/s2 × 5 kol + dual s0–s2 × {noop, K0} | şef başlatır (k4-h09-n3'ten sonra), ≈ 80 dk |

## Nasıl koşulur
```
# şef (kosum.py torch'u içe aktarır → env/.venv Python'u)
env/.venv/Scripts/python.exe SK/kuyruk.py --kok WS kos k4-h13 --kademeli --paralel 1
# son aşama bilgi kuralları (kuyruk son aşamadan sonra kapı koşmaz)
env/.venv/Scripts/python.exe SK/beklenti_kontrol.py --kok WS --kuyruk k4-h13 --asama 3
env/.venv/Scripts/python.exe scripts/beklenti_ozel.py --kok WS --beklenti queues/k4-h13.beklenti.json --kuyruklar k4-h13 --asama 3
# etiketler + tavanlar + bootstrap → results/analysis/h13_kahin_dolgu.json
env/.venv/Scripts/python.exe scripts/analysis/h13_kahin_dolgu.py ozet --seedler 0,1,2
# testler
env/.venv/Scripts/python.exe scripts/analysis/h13_kahin_dolgu.py birim --cihaz cpu --n 3
env/.venv/Scripts/python.exe variants/h13_oracle_mask/ozet_kuru_test.py
```
