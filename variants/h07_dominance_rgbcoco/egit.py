# -*- coding: utf-8 -*-
"""H07 — baskınlığın nedensel testi: RGB dalını COCO `yolov8n.pt` ile başlatma (kart: hypotheses/H07.md). baselines/ değişmez.

Kollar (rakip_kos.py):
  yolov8_dual_rgbcoco     Kol N  — ebeveyn taban `yolov8_dual`: çatalın DetectionTrainer'ı, dropout YOK
  yolov8_dual_rgbcoco_md  Kol D  — ebeveyn H01 `yolov8_dual_md`: H01'in MDTrainer'ı (modül İÇE AKTARILIR, p_d 0.30, aynı RNG)
  yolov8_rgb_coco         tanı   — ebeveyn `yolov8_rgb`: RGB-only YOLOv8n, Ultralytics'in standart aktarımı (DetectionModel.load)
Değişen TEK şey: `get_model` ezilir. Çatalın `DetectionTrainer.get_model`'i modeli ebeveynle aynı RNG durumunda kurar (yaml'dan,
sıfırdan); SONRA (RNG kullanmadan):
  --h07-mod rgbdal : `yolov8n.pt` `model.{k}.*` → dual `model.{k+2}.*` (k = 0…8; katman 2–10 = RGB dalı; BN istatistikleri ve
                     num_batches_tracked dahil). Şekil/anahtar uyuşmazlığında ya da RGB dalında karşılıksız tensör kalırsa DURUR.
                     COCO'nun k ≥ 9 anahtarları (SPPF, boyun, baş) KULLANILMAZ (rapor: eşleşmeyen anahtar listesi).
  --h07-mod tum    : `model.load(yolov8n)` (intersect_dicts; şekli tutan her tensör; nc 80 ≠ 6 olan sınıf konvları atlanır).
`pretrained` argümanı False kalır (_egit_rgbt.py değişmez). Eğitim klasörüne `h07_yukleme.json` (yüklenen tensör sayısı,
katmanlar, eşleşmeyen anahtarlar, ağırlık sha256). Ağırlık: coco_agirlik.getir() (yerel dosya ya da indirme; sha256 pinli).

Duman enstrümanı (yalnız H07_DUMAN_DIR varsa): h07_yukleme.json kopyası (+ Kol D'de H01 enstrümanları).
Kullanım: python variants/h07_dominance_rgbcoco/egit.py --h07-mod rgbdal [--modalite-dropout 0.30] --repo baselines/yolov11rgbt --kol dual ...
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SCRIPTS = WS / "scripts"
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from variants.h01_modality_dropout import egit as h01                     # noqa: E402
from variants.h07_dominance_rgbcoco import coco_agirlik as CA             # noqa: E402

RGB_DAL = range(2, 11)        # dual yaml katman 2–10 (katman 1 = SilenceChannel [0,3])
COCO_OMURGA = range(0, 9)     # yolov8n.pt model.0–8
KAYMA = 2


def coco_modeli(agirlik=None):
    """yolov8n.pt → FP32 DetectionModel (çatalın yükleyicisi; ultralytics çataldan içe aktarılmış olmalı)."""
    from ultralytics.nn.tasks import attempt_load_one_weight
    yol = CA.getir() if agirlik is None else Path(agirlik)
    m, _ = attempt_load_one_weight(str(yol), device="cpu", inplace=True, fuse=False)
    return m.float().eval(), yol


def _katman(k):
    p = k.split(".")
    return int(p[1]) if len(p) > 2 and p[0] == "model" and p[1].isdigit() else None


def rgb_dalina_yukle(model, coco):
    """COCO model.0–8 → dual model.2–10 (yerinde). Dönüş: rapor."""
    import torch
    csd, hsd = coco.state_dict(), model.state_dict()
    yuk, kullanilmayan = {}, []
    for k, v in csd.items():
        L = _katman(k)
        if L is None or L not in COCO_OMURGA:
            kullanilmayan.append(k); continue
        hk = "model.%d.%s" % (L + KAYMA, k.split(".", 2)[2])
        if hk not in hsd:
            raise SystemExit(f"H07 DUR: dual modelde karşılık yok: {k} → {hk}")
        if hsd[hk].shape != v.shape or hsd[hk].dtype != v.dtype:
            raise SystemExit(f"H07 DUR: şekil/tip uyuşmazlığı {k} {tuple(v.shape)} {v.dtype} → {hk} {tuple(hsd[hk].shape)} {hsd[hk].dtype}")
        yuk[hk] = v
    karsiliksiz = [k for k in hsd if _katman(k) in RGB_DAL and k not in yuk]
    if karsiliksiz:
        raise SystemExit(f"H07 DUR: RGB dalında COCO karşılığı olmayan tensör(ler): {karsiliksiz[:5]}")
    sonuc = model.load_state_dict(yuk, strict=False)
    assert not sonuc.unexpected_keys, sonuc.unexpected_keys
    with torch.no_grad():
        hsd2 = model.state_dict()
        bit = all(torch.equal(hsd2[k], v) for k, v in yuk.items())
    return {"mod": "rgbdal", "yuklenen_tensor": len(yuk), "rgb_dal_tensor": sum(1 for k in hsd if _katman(k) in RGB_DAL),
            "katmanlar": sorted({_katman(k) for k in yuk}), "coco_kullanilmayan_anahtar": len(kullanilmayan),
            "coco_kullanilmayan_katmanlar": sorted({_katman(k) for k in kullanilmayan if _katman(k) is not None}),
            "bit_esit_kopya": bool(bit), "toplam_tensor": len(hsd)}


def standart_yukle(model, coco):
    """Ultralytics standart aktarımı (DetectionModel.load → intersect_dicts)."""
    import torch
    hsd_once = {k: v.clone() for k, v in model.state_dict().items()}
    model.load(coco, verbose=True)
    hsd = model.state_dict()
    csd = coco.state_dict()
    aktarilan = [k for k in hsd if k in csd and csd[k].shape == hsd[k].shape]
    degisen = [k for k in hsd if not torch.equal(hsd[k], hsd_once[k])]
    atlanan = [k for k in hsd if k not in aktarilan]
    return {"mod": "tum", "yuklenen_tensor": len(aktarilan), "toplam_tensor": len(hsd), "degisen_tensor": len(degisen),
            "atlanan_anahtar": atlanan, "katmanlar": sorted({_katman(k) for k in aktarilan if _katman(k) is not None})}


def cocotrainer_sinifi(Taban, mod, duman_dir=None):
    """Taban (çatal DetectionTrainer ya da H01 MDTrainer) → yalnız get_model ezilir."""
    assert mod in ("rgbdal", "tum")

    class RgbCocoTrainer(Taban):
        H07_MOD = mod

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            import torch
            rng_once = torch.random.get_rng_state().clone()
            coco, yol = coco_modeli()
            rapor = rgb_dalina_yukle(model, coco) if self.H07_MOD == "rgbdal" else standart_yukle(model, coco)
            rapor.update({"agirlik": str(yol.name), "agirlik_sha256": CA.sha(yol), "pin": CA.SHA256,
                          "kuresel_rng_degismedi": bool(torch.equal(rng_once, torch.random.get_rng_state())),
                          "trainer_mro": [f"{c.__module__}.{c.__name__}" for c in type(self).__mro__[:3]]})
            print(f"[H07] {self.H07_MOD}: {rapor['yuklenen_tensor']} tensör yüklendi (katman {rapor['katmanlar'][:3]}…"
                  f"{rapor['katmanlar'][-1:]}) · sha {rapor['agirlik_sha256'][:12]} · RNG değişmedi={rapor['kuresel_rng_degismedi']}",
                  flush=True)
            yol_j = Path(self.save_dir) / "h07_yukleme.json"
            h01._atomik_json(yol_j, rapor)
            if duman_dir:
                Path(duman_dir).mkdir(parents=True, exist_ok=True)
                shutil.copy2(yol_j, Path(duman_dir) / "h07_yukleme.json")
            if rapor["agirlik_sha256"] != CA.SHA256 or not rapor["kuresel_rng_degismedi"] \
                    or (self.H07_MOD == "rgbdal" and not rapor["bit_esit_kopya"]):
                raise SystemExit(f"H07 DUR: yükleme denetimi tutmadı: {rapor}")
            return model

    return RgbCocoTrainer


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--h07-mod", choices=["rgbdal", "tum"], required=True)
    ap.add_argument("--modalite-dropout", type=float, default=None)
    a, kalan = ap.parse_known_args()
    ap2 = argparse.ArgumentParser(add_help=False)
    ap2.add_argument("--repo", required=True)
    ap2.add_argument("--kol", required=True)
    b, _ = ap2.parse_known_args(kalan)
    if (a.h07_mod, b.kol) not in (("rgbdal", "dual"), ("tum", "rgb")):
        raise SystemExit(f"HATA: --h07-mod {a.h07_mod} ile --kol {b.kol} uyumsuz (rgbdal↔dual, tum↔rgb)")
    if a.modalite_dropout is not None and (b.kol != "dual" or not (0.0 < a.modalite_dropout <= 1.0)):
        raise SystemExit("HATA: --modalite-dropout yalnız dual kolunda ve (0, 1] aralığında")
    duman_dir = os.environ.get("H07_DUMAN_DIR") or None
    CA.getir()                                     # eğitimden önce ağırlık + sha (yoksa indir)

    sys.path.insert(0, str(SCRIPTS))
    import _egit_rgbt
    repo = os.path.abspath(b.repo)
    sys.path.insert(0, repo)
    import ultralytics
    if not os.path.abspath(ultralytics.__file__).startswith(repo):
        raise SystemExit(f"HATA: ultralytics çataldan değil: {ultralytics.__file__} (beklenen {repo})")
    from ultralytics.engine.model import Model
    from ultralytics.models.yolo.detect import DetectionTrainer

    Taban = h01.mdtrainer_sinifi(DetectionTrainer, a.modalite_dropout, duman_dir) if a.modalite_dropout is not None \
        else DetectionTrainer
    if duman_dir and a.modalite_dropout is not None:
        h01.dogrulayici_enstrumani(duman_dir)
    T = cocotrainer_sinifi(Taban, a.h07_mod, duman_dir)

    orij_train = Model.train

    def train(self, trainer=None, **kw):
        assert trainer is None, "H07: beklenmeyen trainer argümanı"
        return orij_train(self, trainer=T, **kw)
    Model.train = train
    print(f"[H07] mod={a.h07_mod} kol={b.kol} dropout={a.modalite_dropout} · trainer MRO "
          f"{[f'{c.__module__}.{c.__name__}' for c in T.__mro__[:3]]}", flush=True)
    sys.argv = [sys.argv[0]] + kalan
    _egit_rgbt.main()


if __name__ == "__main__":
    main()
