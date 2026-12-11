# H13b — Kp-ters / Kp-ikisi (yerel, 0 L4, eğitimsiz)

**Ebeveynden farkı (tek cümle):** H01 + Kp'den tek fark ölçeklenen akıştır: Kp-ters'te yalnız ayakta kalan, Kp-ikisi'nde iki
akış `Concat` 21–23 girdilerinde bütün hücrelerde × float32(1 − p̂) (p̂ = düşen modalitenin kayıp-satır oranı, bozulma kaydı).
Kart: `hypotheses/H13b.md` (ön-kayıt kopyası `results/analysis/H13b.onkayit-kopya.md`, sha256 `3f79f1c8…`, mtime korundu).

## Dosyalar
| dosya | ne |
|---|---|
| `scripts/analysis/h13b_kp_control.py` | `birim` · `degerlendir --seed k --kol Kpters\|Kpikisi` (Kp yalnız tanı) · `ozet` → `results/analysis/h13b_kp_control.json` |
| `beklenti_uret.py` | `queues/k4-h13b.beklenti.json` ön-kayıt üreticisi (dosya ya da h13b koşumu varsa DURUR) |
| `ozet_kuru_test.py` | sahte koşumlarla (geçici kök) etiket / alt not / tavan (a)–(e) mantığı, 22 kontrol |

**`h13_kahin_dolgu.py` DEĞİŞTİRİLMEDİ** (sha256 `2f46d934…`, her birim/değerlendirme koşumunda `h13_betik_sha256` olarak yazılır).
Yeni kollar alt sınıfla (`MudahaleH13b(H13.MudahaleH13)`) eklendi: taban sınıfın noop yolu (kare kaydı, maske hash'i, ist)
aynen koşar, ölçek üstüne uygulanır. `degerlendir` H13'ün `cmd_degerlendir` yolunu çağırır; yalnız bu süreçte
`H13.MudahaleH13 / MODEL_KOLLARI / KART` yamalanır. Bu yüzden yedek (.ONCEKI) gerekmedi.

## Uygulama ayrıntıları
- **Ölçek:** `c = torch.tensor(1 − p̂, float32)`, H13 Kp ile aynı işlem (`x * c`). Kp-ters: ayakta kalan = düşenin tümleyeni
  (bozulma kaydı `dusen`). Denetim (`h13b_f_ihlal`): katman başına dilim kimliği + |c − (1 − p̂)| ≤ 1e-6, koşum sonunda
  ölçeklenen akış kare sayıları ↔ H13 `n__<s>__<d>_dustu` (`h13b_akis_kimlik_ihlal`).
- **Birim (kart (a)):** val'den 20 görüntü (`random.Random(12345)`), p30 + p50, GPU + CPU: noop ≡ kancasız; Kp ≡ H13
  `MudahaleH13("Kp")` (model çıktısı + Concat çıktısı bit-eşit); Kp-ters düşen dilim bit-eşit, kalan `== K0·c` ve float64'te
  K0·(1 − p̂)'den göreli ≤ 1e-6; Kp-ikisi iki dilim aynı; p̂ özeti (420 val karesi × 6 senaryo, modelsiz) ↔ H13 Kp s0/s1/s2
  `h13_ayar.json phat_ozet` ± 1e-12; referans koşum kimlikleri ↔ `h13_kahin_dolgu.json`.
- **Referanslar:** noop/Kp/K0 kartın koşum kimliklerinden (yeniden koşulmaz). Değerlendirmede seed-eşli fark metrikleri:
  `h13b_delta__f`, `h13b_eksi_Kp__f`, `h13b_eksi_K0__f`, `h13b_tespit_orani_min` ((e)), `h13b_c_p50_maks/tutma_maks` ((c)),
  `h13b_delta_maks` ((d)), `h13b_noop_esit_senaryo` / `h13b_Kp_esit_senaryo` (plasebo yakalayıcı).
- **Kapı:** aşama 1–2'de yalnız (a) ve (e) durdurur (kart geçerlilik kapısı). (b)(c)(d) `ozel_kurallar` (aşama 2 UYARI,
  aşama 3 İHLAL = İNCELE) ve `ozet` etiket düşürmesi.
- **Özet:** etiket (gri birincil, sıfır ikincil, satır payda koruması → betimleyici), alt notlar, eşiğe < 0.05 notları, kart bantları
  (betimleyici), mekanizma (sıfır + gri, p30 + p50, noop'a göre), okuma bağı, karar dışı blok-bootstrap (10 blok × 2.000, rng 0:
  I_G, I_0, J_G, Q_ters(G), Δ'lar), Özet şartı.

## Koşumlar
| adım | koşum | durum |
|---|---|---|
| ozet kuru testi | `ozet_kuru_test.py` | 22/22 |
| birim (GPU + CPU, kuyruk dışı, scratchpad, n = 3) | — | 40/40 kontrol, 12.5 s; p̂ farkı 0.0 |
| duman (GPU, kuyruk dışı, scratchpad) | duman_h16 Kpters + Kpikisi × 6 senaryo; Kp ↔ H13 Kp × 2 senaryo | f ihlal 0, kimlik ihlali 0; Kp preds.json.gz H13 Kp ile **bayt-aynı**, 36 metrik eşit |
| **k4-h13b** | `queues/k4-h13b.jsonl` 9 satır: a1 birim + duman × 2 · a2 s0 × {Kpters, Kpikisi} · a3 s1/s2 × 2 | şef başlatır, ≈ 24 dk (birim ≈ 1.5 dk, duman ≈ 1.5 dk, 6 val koşumu × ≈ 3.5 dk) |

## Nasıl koşulur
```
# şef (env/.venv Python, PYTHONUTF8=1)
env/.venv/Scripts/python.exe SK/kuyruk.py --kok WS kos k4-h13b --kademeli --paralel 1
env/.venv/Scripts/python.exe SK/beklenti_kontrol.py --kok WS --kuyruk k4-h13b --asama 3
env/.venv/Scripts/python.exe scripts/beklenti_ozel.py --kok WS --beklenti queues/k4-h13b.beklenti.json --kuyruklar k4-h13b --asama 3
env/.venv/Scripts/python.exe scripts/analysis/h13b_kp_control.py ozet --seedler 0,1,2
# testler
env/.venv/Scripts/python.exe scripts/analysis/h13b_kp_control.py birim --cihaz cuda:0 --n 20
env/.venv/Scripts/python.exe variants/h13b_kp_control/ozet_kuru_test.py
```
