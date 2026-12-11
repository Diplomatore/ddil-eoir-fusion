# -*- coding: utf-8 -*-
"""CFT (DocF/multispectral-object-detection @ fb591c9) eğitim SARMALAYICISI — baselines/cft/ içindeki hiçbir dosya değişmez.

Resmî `train.py`, `runpy` ile `__main__` olarak koşturulur; aşağıdaki uyumluluk yamaları yalnız BELLEKTE uygulanır
(gerekçe ve diff: baselines/PATCHES.md):
  Y1  numpy ≥1.24: `np.int`/`np.float`/`np.bool` takma adları kaldırıldı → takma adlar geri eklenir (davranış aynı).
  Y2  torch ≥1.12: utils/loss.py build_targets `gj.clamp_(0, gain[3]-1)` (long tensöre float sınır) RuntimeError →
      sınırlar int'e çevrilir (YOLOv5 upstream düzeltmesiyle aynı anlam).
  Y3  seed: train.py `init_seeds(2 + rank)` sabit (tek GPU'da hep 1) → `--seed` ile bağlanır. cudnn ayarı repo
      varsayılanı (seed≠0 dalı: benchmark=True, deterministic=False) KORUNUR; yalnız RNG tohumu değişir (R5).
  Y4  `check_requirements()` pkg_resources kullanır (setuptools ≥81'de yok) ve eksik paketi pip ile KENDİLİĞİNDEN
      kurar → devre dışı (pinli ortam SETUP.md'de).
  Y5  (yalnız --amp kapali, yerel GTX 16xx duman) autocast/GradScaler ve doğrulamadaki .half() kapatılır; L4'te
      repo davranışı (AMP açık) aynen kalır.

Kullanım (rakip_kos.py çağırır):
  python _egit_cft.py --repo baselines/cft --seed 0 --amp acik -- --weights W --cfg C --data D --hyp H --epochs 100 ...
"""
import argparse
import os
import random
import runpy
import sys

import numpy as np

# Y1 — modül düzeyinde (Windows spawn işçileri de bu modülü __mp_main__ olarak içe aktarır)
# Y1/Y6 (baselines/PATCHES.md): kaldırılmış numpy takma adları (aynı davranış) — np.object yalnız yoksa eklenir
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
for _ad, _tip in (("int", int), ("float", float), ("bool", bool)):
    if not hasattr(np, _ad):
        setattr(np, _ad, _tip)


def _yamala_build_targets(loss_mod):
    import inspect
    import textwrap
    kaynak = textwrap.dedent(inspect.getsource(loss_mod.ComputeLoss.build_targets))
    eski = "indices.append((b, a, gj.clamp_(0, gain[3] - 1), gi.clamp_(0, gain[2] - 1)))"
    yeni = "indices.append((b, a, gj.clamp_(0, int(gain[3]) - 1), gi.clamp_(0, int(gain[2]) - 1)))"
    assert kaynak.count(eski) == 1, "Y2: beklenen satır bulunamadı — rakip kodu sabitlenen commit'ten farklı mı?"
    ns = {}
    exec(compile(kaynak.replace(eski, yeni), loss_mod.__file__ + " [Y2 yamalı]", "exec"), loss_mod.__dict__, ns)
    loss_mod.ComputeLoss.build_targets = ns["build_targets"]


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("kullanım: _egit_cft.py --repo R --seed S [--amp acik|kapali] -- <train.py argümanları>")
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--amp", choices=["acik", "kapali"], default="acik")
    a = ap.parse_args(argv[:i])
    train_argv = argv[i + 1:]

    repo = os.path.abspath(a.repo)
    sys.path.insert(0, repo)  # `import test`, `models`, `utils` repo'dan gelmeli (stdlib `test` değil)
    import torch
    import utils.general as ug
    import utils.loss as ul
    import utils.torch_utils as ut

    # Y3 — seed bağlama
    def init_seeds_bagli(_seed_yok_sayilir=0):
        s = a.seed
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        import torch.backends.cudnn as cudnn
        cudnn.benchmark, cudnn.deterministic = True, False  # repo varsayılanı (init_seeds(1) dalı)
    ug.init_seeds = init_seeds_bagli
    # Y4
    ug.check_requirements = lambda *x, **k: None
    # Y2
    _yamala_build_targets(ul)
    # Y5
    if a.amp == "kapali":
        import torch.cuda.amp as tamp
        _AC, _GS = tamp.autocast, tamp.GradScaler

        class AutocastKapali(_AC):
            def __init__(self, *x, **k):
                k["enabled"] = False
                super().__init__(*x, **k)

        class GradScalerKapali(_GS):
            def __init__(self, *x, **k):
                k["enabled"] = False
                super().__init__(*x, **k)
        tamp.autocast, tamp.GradScaler = AutocastKapali, GradScalerKapali
        import test as cft_test
        _t = cft_test.test

        def test_fp32(*x, **k):
            k["half_precision"] = False
            return _t(*x, **k)
        cft_test.test = test_fp32
    print(f"[_egit_cft] repo={repo} seed={a.seed} amp={a.amp} torch={torch.__version__} numpy={np.__version__} "
          f"cuda={torch.cuda.is_available()} yamalar=Y1,Y2,Y3,Y4{',Y5' if a.amp == 'kapali' else ''}", flush=True)
    _ = ut  # (select_device vb. repo'dan)
    sys.argv = [os.path.join(repo, "train.py")] + train_argv
    t0 = __import__("time").time()
    runpy.run_path(os.path.join(repo, "train.py"), run_name="__main__")
    if torch.cuda.is_available():
        print(f"[_egit_cft] max_bellek_gb={torch.cuda.max_memory_reserved() / 1e9:.2f} sure_sn={__import__('time').time() - t0:.1f}",
              flush=True)


if __name__ == "__main__":
    main()
