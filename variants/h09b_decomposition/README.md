# H09b — tam karartmada kapı eyleminin ayrıştırılması + kâhin-0 özgüllüğü (yerel, 0 L4)

**Ebeveynden farkı (tek cümle):** Yeniden eğitim yok. Değerlendirmede ya H02 s0'ın `UzamsalKapiConcat` kapısında yalnız **bir**
modalitenin w'si w̄_temiz'e çekilir (C5: karartılan/ölü, C6: ayakta kalan; yalnız rgb/ir_karartma), ya da H01 s0'ın katman 21/22/23
`Concat` girdilerinde düşen modalitenin özniteliği H09 C4 ile aynı maskeli hücrelerde × 0 yapılır (K0; p30/p50).
Kart: `hypotheses/H09b.md`. Kod: `scripts/analysis/h09b_decomposition.py`. Bu betik H09 betiğini (`h09_gate_intervention.py`, değişmedi)
içe aktarır: `Mudahale` (kâhin maske üreticisi `hucre_maske`), `kanca_tak`, w̄ kaydı, değerlendirici yamaları aynı.

## Koşumlar (s0)
| adım | koşum | durum |
|---|---|---|
| kanca birim testi (C5/C6 sabitlenmeyen = C0 bit-eşit, sabitlenen = w̄_temiz (sapma maks 2.3e-8); H01 noop bit-eşit GPU+CPU; K0 yalnız düşen dilim × maskeli hücre = 0; H01 kanal 64/128/256 = H02 c_mod; katman tipleri Concat, f = [6,16]/[8,18]/[10,20]) | `runs/20261208-135115_h09b_birim_s0` | BİTTİ rc=0, geçti |
| yerel duman (m3fd_duman/val, 32 kare): C5, H01-K0 | `runs/20261208-135142_h09b_duman_yerel_C5_s0`, `…135157_h09b_duman_yerel_K0_s0` | BİTTİ rc=0 |
| beklenti/özet kuru testi (geçici kök; 9 senaryo: 3 etiket bileşimi + tavan (a)–(f)) | `beklenti_kuru_test.py` | 9/9 beklendiği gibi |
| a2: C0 kontrolü, H01-noop → (tavan (a), (b) kapısı) → a3: C5, C6, H01-K0 | kuyruk `queues/k4-h09b.jsonl` (+ `.beklenti.json`), YEREL GTX 1650 | şef başlatır |

Ağırlıklar: H02 s0 `runs/20261208-051836_yolov8_dual_kapi_s0/egitim/weights/best.pt` (sha256 `dec2b20c…`), H01 s0
`runs/20261207-044840_yolov8_dual_md_s0/egitim/weights/best.pt` (sha256 `0da73c93…`); yerelde, H09'dan. H01 s1/s2 best.pt
kopyalanmadı (kart: yalnız "yerelde varsa", karar dışı).

## Nasıl koşulur
```
# kuyruk (şef): yerel, GPU, sıralı, kademeli (a2 kapısı tavan (a)/(b))
<uv-python> SK/kuyruk.py --kok WS kos k4-h09b --kademeli --paralel 1
# aşama 3 bilgi kuralları (son aşamadan sonra kuyruk kapı koşmaz)
<uv-python> SK/beklenti_kontrol.py --kok WS --kuyruk k4-h09b --asama 3
# özet + kart etiketleri (tahlil girdisi) → results/analysis/h09b_decomposition.json
env/.venv/Scripts/python.exe scripts/analysis/h09b_decomposition.py ozet --seedler 0
# kuru test (gerçek runs/ ve results/'a yazmaz)
env/.venv/Scripts/python.exe variants/h09b_decomposition/beklenti_kuru_test.py
```
H02 s1/s2 (H02b) gelince: aynı `degerlendir` satırları `--agirlik runs/<H02 s1/s2>/…/best.pt` (w̄ anahtarı H09 `wbar` alt komutuyla
önce üretilmeli) ve H01 s1/s2; `ozet --seedler 0,1,2` (s≠0'da H09 referansları `kosum_bul` ile `h09_kapi_C0/C1/C4`, `h09_h01_ref`).

## Uygulama ayrıntıları (kartın bıraktığı boşluklar)
- C5/C6'da sabitleme, letterbox dolgusu dahil bütün hücrelere (H09 C1 ile aynı). Sabitlenmeyen modalitenin w'si klonla aynen
  kopyalanır; her ileri geçişte `torch.equal` ile denetlenir (`h09b_ayar.json` → `tavan_e_denetim`, metrics `h09b_sabitlenmeyen_bit_esit`).
- K0: `F_düşen × (1 − m)`; maskesiz hücreler × 1.0 (bit-aynı), maskeli × 0 (H02'de w = 0 ⊙ F ile aynı işlem). Maske
  H09 `Mudahale.hucre_maske` (aynı `bozulma.py` RNG'si, `avg_pool2d(stride)`, eşik 0.5). noop: aynı kanca, maske uygulanmaz.
- Ana kapı metriği `h09b_ana` = koşulun kart-birincil ölçüsü (C0/C5/C6: IR karartma; noop/K0: p50); değer ilgili `val_` anahtarının aynısı.
- Δ'lar sabit ebeveyn H09 C0'a (`20261208-131227`) göre; C0 kontrolü yalnız tavan (a) ve betimleyici (özette `C0_kontrol_tabanli`).
- Tavan (e) çapraz-koşum: C5/C6'da sabitlenmeyen modalitenin ortalama uygulanan w'si ↔ C0 kontrolününki özette betimleyici
  (`e_capraz_ort_w_fark_maks`); bayrak kanca içi bit-eşitlik ve 1e-6 sapmadan.
