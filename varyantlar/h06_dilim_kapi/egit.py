# -*- coding: utf-8 -*-
"""H06 — H05 (dilim/blok modlu modalite-dropout) + H02'nin uzamsal kapısı (kart: hipotezler/H06.md). rakip/ değişmez.

Ebeveyn H05 (`yolov8_dual_md_dilim`) ile TEK fark: orta-füzyon modelinin katman 21/22/23 `Concat`'leri H02'nin
`UzamsalKapiConcat`'iyle değiştirilir (aynı modül, gizli 16, son 1×1 sıfır → w ≡ 1, ağ başlangıçta H05 ile aynı fonksiyon).

Nasıl (tek değişkeni kod düzeyinde garanti eder; iki üst sınıf da KOPYALANMAZ):
  DilimTrainer    = h05.dilimtrainer_sinifi(DetectionTrainer, p_d, pay, duman_dir)   # H05 modülü İÇE AKTARILIR (preprocess_batch)
  DilimKapiTrainer = h02.kapitrainer_sinifi(DilimTrainer, duman_dir)                 # H02 modülü İÇE AKTARILIR (yalnız get_model)
→ preprocess_batch (u çekilişi, blok RNG'si, md_sayim.json) birebir H05'inki; get_model birebir H02'ninki (kapi_tak,
  fork_rng → küresel RNG akışı H05 ile aynı; özdeşlik denemesi tutmazsa eğitim BAŞLAMAZ; kapi_ozdeslik.json).
Eğitim çağrısı `scripts/_egit_rgbt.py` DEĞİŞTİRİLMEDEN aynı süreçte (H01/H02/H05 ile aynı yol). best.pt kapı sınıfını
`varyantlar.h02_uzamsal_kapi.moduller` yoluyla pickle'lar → değerlendirme H02'nin `degerlendir.py` sarmalayıcısıyla
(kapi_ozet.json dahil). Kod bağımsızlığı: eğitim süreci `scripts/bozulma.py`'yi içe aktarmaz (assert).

Duman enstrümanı (yalnız H06_DUMAN_DIR varsa; eğitim davranışını değiştirmez): H05 ve H02 enstrümanları aynı klasöre.

Kullanım (rakip_kos.py --rakip yolov8_dual_md_dilim_kapi bunu çağırır; argümanlar H05 egit.py ile aynı):
  python varyantlar/h06_dilim_kapi/egit.py --modalite-dropout 0.30 --dilim-modu blok --dilim-pay 0.5 --repo rakip/yolov11rgbt --kol dual ...
"""
import argparse
import os
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SCRIPTS = WS / "scripts"
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from varyantlar.h01_modalite_dropout import egit as h01                     # noqa: E402
from varyantlar.h02_uzamsal_kapi import egit as h02                         # noqa: E402  (KapiTrainer.get_model)
from varyantlar.h02_uzamsal_kapi import moduller as M                       # noqa: E402
from varyantlar.h05_dilim_dropout import egit as h05                        # noqa: E402  (DilimTrainer.preprocess_batch)


def dilimkapitrainer_sinifi(DetectionTrainer, p_d=h05.P_D, pay=h05.PAY, duman_dir=None):
    DilimTrainer = h05.dilimtrainer_sinifi(DetectionTrainer, p_d, pay, duman_dir)
    KapiliDilim = h02.kapitrainer_sinifi(DilimTrainer, duman_dir)

    class DilimKapiTrainer(KapiliDilim):          # ad için; hiçbir yöntem ezilmez
        pass

    assert "preprocess_batch" not in DilimKapiTrainer.__dict__ and "preprocess_batch" not in KapiliDilim.__dict__
    assert set(k for k in KapiliDilim.__dict__ if callable(KapiliDilim.__dict__[k])) == {"get_model"}, KapiliDilim.__dict__.keys()
    return DilimKapiTrainer


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--modalite-dropout", type=float, default=h05.P_D)
    ap.add_argument("--dilim-modu", choices=["blok"], default="blok")
    ap.add_argument("--dilim-pay", type=float, default=h05.PAY)
    a, kalan = ap.parse_known_args()
    ap2 = argparse.ArgumentParser(add_help=False)
    ap2.add_argument("--repo", required=True)
    ap2.add_argument("--kol", required=True)
    b, _ = ap2.parse_known_args(kalan)
    if b.kol != "dual":
        raise SystemExit(f"HATA: H06 yalnız dual (RGBT, 4 kanal) kolunda anlamlı; gelen --kol {b.kol}")
    if not (0.0 < a.modalite_dropout <= 1.0) or not (0.0 <= a.dilim_pay <= 1.0):
        raise SystemExit(f"HATA: --modalite-dropout (0,1] ve --dilim-pay [0,1] olmalı: {a.modalite_dropout}, {a.dilim_pay}")
    duman_dir = os.environ.get("H06_DUMAN_DIR") or None

    sys.path.insert(0, str(SCRIPTS))
    import _egit_rgbt
    repo = os.path.abspath(b.repo)
    sys.path.insert(0, repo)
    import ultralytics
    if not os.path.abspath(ultralytics.__file__).startswith(repo):
        raise SystemExit(f"HATA: ultralytics çataldan değil: {ultralytics.__file__} (beklenen {repo})")
    from ultralytics.engine.model import Model
    from ultralytics.models.yolo.detect import DetectionTrainer

    T = dilimkapitrainer_sinifi(DetectionTrainer, a.modalite_dropout, a.dilim_pay, duman_dir)
    if duman_dir:
        h01.dogrulayici_enstrumani(duman_dir)
        print(f"[H06] DUMAN enstrümantasyonu açık → {duman_dir}", flush=True)
    assert "bozulma" not in sys.modules, "H06: eğitim süreci scripts/bozulma.py'yi içe aktarmamalı (H05 kod bağımsızlığı)"

    orij_train = Model.train

    def train(self, trainer=None, **kw):
        assert trainer is None, "H06: beklenmeyen trainer argümanı"
        return orij_train(self, trainer=T, **kw)
    Model.train = train
    print(f"[H06] DilimKapiTrainer MRO: {[f'{c.__module__}.{c.__name__}' for c in T.__mro__[:5]]} · p_d={a.modalite_dropout} "
          f"pay={a.dilim_pay} (H05 preprocess_batch) · UzamsalKapiConcat × {len(M.KAPI_KATMANLARI)} gizli {M.GIZLI} (H02 get_model)",
          flush=True)
    sys.argv = [sys.argv[0]] + kalan
    _egit_rgbt.main()


if __name__ == "__main__":
    main()
