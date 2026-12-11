# Rakip Yamaları — sürüm uyumu (R2)

*rakip-kurucu · 2026-11-23.* **`baselines/cft/` ve `baselines/yolov11rgbt/` içindeki hiçbir dosya değiştirilmedi**
(`git -C baselines/cft status --porcelain` ve `git -C baselines/yolov11rgbt status --porcelain` boş olmalı; yalnız
çalışma sırasında oluşan `__pycache__/` izlenmeyen dosyalar). Aşağıdaki uyumluluk yamaları **yalnız bellekte**,
sarmalayıcılarda (`scripts/_egit_cft.py`, `scripts/_egit_rgbt.py`, `scripts/rakip_degerlendir.py`) uygulanır.
Hiçbiri algoritmayı, hiperparametreyi veya veri akışını değiştirmez; gerekçe = ortamdaki kütüphane sürümleri
(torch 2.5.1, numpy 2.4.6, setuptools 84) ile 2021-dönemi kodun uyumsuzluğu.

| # | Repo / dosya | Belirti | Yama (eşdeğer diff) | Davranış etkisi |
|---|---|---|---|---|
| Y1 | CFT `utils/datasets.py:589,617,956,975,1032,1055`, `utils/general.py:256,271` | numpy ≥1.24: `AttributeError: np.int` | `np.int = int; np.float = float; np.bool = bool` (yalnız yoksa) | yok — kaldırılmış takma adlar aynı yerleşik tiplerdi |
| Y2 | CFT `utils/loss.py:211` `ComputeLoss.build_targets` | torch ≥1.12: `RuntimeError: result type Float can't be cast to the desired output type long` (yerelde yeniden üretildi) | aşağıdaki diff; fonksiyon kaynağı `inspect` ile alınıp yalnız bu satır değiştirilerek bellekte yeniden derlenir; beklenen satır bulunamazsa sarmalayıcı DURUR | yok — tamsayı ızgara sınırı aynı değer (YOLOv5 upstream düzeltmesiyle özdeş) |
| Y3 | CFT `train.py:493` `init_seeds(2 + rank)` | seed parametresi yok; tek GPU'da her koşum seed=1 → 3 "seed" aynı RNG (R5 ihlali) | `utils.general.init_seeds` → `random/np/torch(.cuda).manual_seed(--seed)`; cudnn ayarı repo'nun bu daldaki varsayılanı (`benchmark=True, deterministic=False`) **korunur** | yalnız RNG tohumu; seed 0'ın repo'da tetikleyeceği "yavaş-deterministik" dal BİLEREK kullanılmadı (seed'ler arası hız/sayısal yol farkı olmasın) |
| Y4 | CFT `utils/general.py:101` `check_requirements()` | `pkg_resources` setuptools ≥81'de yok → ImportError; ayrıca eksik paketi **pip ile kendiliğinden kurar** | no-op | yok — ortam `env/requirements.lock` ile pinli |
| Y5 | CFT `train.py` AMP (`amp.autocast(enabled=cuda)`, `GradScaler`), `test.test(half_precision=True)` | GTX 16xx'te FP16 NaN/yavaşlık riski (yerel duman) | **yalnız `--amp kapali`** ile: autocast/GradScaler `enabled=False`, doğrulama FP32 | L4 tam koşumlarında KULLANILMAZ (repo davranışı: AMP açık) |
| Y6 | CFT `utils/metrics.py:103`, çatal `ultralytics/utils/metrics.py:1214` | numpy ≥2.4: `np.trapz` kaldırıldı (yerelde ilk duman koşumunda `AttributeError`) | `np.trapz = np.trapezoid` (yalnız yoksa) | yok — 2.0'dan beri aynı fonksiyonun takma adı |

## Y2 diff (bellekte)
```diff
--- baselines/cft/utils/loss.py (fb591c9)
+++ [Y2 yamalı, scripts/_egit_cft.py _yamala_build_targets]
@@ ComputeLoss.build_targets @@
-            indices.append((b, a, gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)))  # image, anchor, grid indices
+            indices.append((b, a, gj.clamp_(0, int(gain[3]) - 1), gi.clamp_(0, int(gain[2]) - 1)))  # image, anchor, grid indices
```

## Y1/Y6 diff (bellekte, modül düzeyinde — Windows spawn işçileri de alır)
```diff
+import numpy as np
+if not hasattr(np, "trapz"): np.trapz = np.trapezoid
+for ad, tip in (("int", int), ("float", float), ("bool", bool)):
+    if not hasattr(np, ad): setattr(np, ad, tip)
```

## Y3 diff (bellekte)
```diff
--- baselines/cft/utils/general.py: init_seeds(seed=0) (train.py bunu 2+rank=1 ile çağırır)
+++ scripts/_egit_cft.py init_seeds_bagli
-    random.seed(seed); np.random.seed(seed); init_torch_seeds(seed)   # seed=1 → cudnn.benchmark=True
+    random.seed(S); np.random.seed(S); torch.manual_seed(S); torch.cuda.manual_seed_all(S)  # S = --seed
+    cudnn.benchmark, cudnn.deterministic = True, False                  # repo'nun seed=1 dalıyla aynı
```

## YAMA OLMAYAN ama belgelenen rakip davranışları (aynen korunur)
- **CFT en iyi ağırlık seçimi:** `utils.general.fitness` ağırlıkları `[0, 0, 0.1, 0.9]` · `[P, R, mAP50, mAP75]`
  (CFT `test.test` 8'li sonuç döndürdüğü için 4. eleman mAP75'tir; orijinal YOLOv5'te mAP50:95). `best.pt`
  repo'nun bu ölçütüyle seçilir; biz değiştirmeyiz. `val_map50_ic` bu satırdan okunur.
- **CFT ön-eğitim aktarımı:** `yolov5l.pt` (tek-akış COCO) iki-akışlı modele `intersect_dicts` ile ad+şekil eşleşen
  **207/1445** tensör aktarır (yerel doğrulama). Repo davranışı; README "pre-train" ağırlığı budur.
- **CFT autoanchor:** küçük M3FD nesnelerinde anchor'ları yeniden hesaplar (repo varsayılanı, `--noautoanchor` yok).
- **CFT yolov5l.pt `torch.load`:** pickle'lı tam model; torch ≥2.6'da `weights_only=True` varsayılanı bunu kırar →
  ortam **torch 2.5.1**'e pinlidir (Colab dahil), yama yok.
- **Çatal AMP denetimi:** Ultralytics `check_amp` `yolo11n.pt` indirip sınar; başarısızsa AMP'yi kendiliğinden kapatır
  (yalnız hız etkisi). Gerçek AMP durumu koşum log'unda (`AMP: checks passed`) görülür.

## DAMSDet (K5 dış rakip, 2026-12-08) — KOD YAMASI YOK
`baselines/damsdet` @ `faeed361` içinde hiçbir dosya değişmedi (`git status --porcelain` boş; tek ek dosya `SETUP.md`,
`.git/info/exclude` ile dışlandı). Yalnız ÇALIŞMA ORTAMI ayarları (`scripts/damsdet_degerlendir.py`, algoritmaya etkisiz):
- **E1** Windows'ta CUDA araç takımı yok → venv `nvidia/{cudnn,cublas,cuda_runtime,cuda_nvrtc}/bin` PATH'e +
  `os.add_dll_directory` (paddle import öncesi).
- **E2** `sys.dont_write_bytecode = True` (repo ağacına `__pycache__` yazılmaz); ppdet `pip install -e .` YAPILMAZ, repo `sys.path`'e.
- **E3** `ms_deformable_attn` CUDA op'u derlenmedi → repo'nun kendi try/except geri dönüşü (saf Paddle
  `deformable_attention_core_func`) kullanılır — resmî kod yolu, matematiksel olarak aynı işlem.
Resmî okuyucu (TestReader) ↔ uyarlayıcı çıktı farkı 50 val karesinde 0 (baselines/damsdet/SETUP.md §6).
