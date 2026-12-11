# -*- coding: utf-8 -*-
"""K5 — CFT replikasyon İHLAL teşhisi (test 61.11 vs DAMSDet T1 68.2 ± 2). YALNIZ mevcut temiz preds; çıkarım YOK.

Ölçülebilir test (H-a, eğitim verisi/segment görme farkı): test 831 = A (375; train ile ortak segment — bütün modeller gördü)
+ B (116; yalnız val ile ortak segment — DAMSDet ve DAMSDet T1'deki CFT train∪val ile eğitildi, bizim modeller GÖRMEDİ)
+ C (340; kimse görmedi). Bizim CFT'nin DAMSDet'e açığı B'de A/C'dekinden belirgin büyükse, açığın bir kısmı eğitim kümesi farkından.
Ek: "B'yi görmüş olsaydı" kaba tahmini = B kümesi A düzeyinde (göreli DAMSDet oranıyla) — yalnız büyüklük mertebesi.
Kullanım: env/.venv/Scripts/python.exe -X utf8 scripts/k5/k5_cft_teshis.py
"""
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts" / "analysis"))
sys.path.insert(0, str(WS / "scripts" / "k5"))
import hata_kirilim as hk  # noqa: E402
from k5_tahlil import bul, preds_yol, L4, LOC  # noqa: E402


def main():
    cg = hk.coco_yukle(WS / "data" / "m3fd" / "sahne" / "test" / "coco.json")
    ad2id = {Path(g["file_name"]).stem: g["id"] for g in cg.dataset["images"]}
    s456 = {ad2id[x] for x in (WS / "data/splits/m3fd_sahne_test_segayrik_train.txt").read_text(encoding="utf-8").split()}
    s340 = {ad2id[x] for x in (WS / "data/splits/m3fd_sahne_test_segayrik_trainval.txt").read_text(encoding="utf-8").split()}
    tum = set(cg.getImgIds())
    A = sorted(tum - s456); B = sorted(s456 - s340); C = sorted(s340)
    assert (len(A), len(B), len(C)) == (375, 116, 340)
    O = {"alt_kume": {"A_train_ortak": len(A), "B_yalniz_val_ortak": len(B), "C_gorulmemis": len(C)}, "temiz_map50": {}}
    modeller = {f"{m}_s{s}": bul(L4, f"k5_{m}-test", s) for m in ("cft", "kolA", "kolB", "dual", "h01") for s in (0, 1, 2)}
    dams = [d for d in LOC.iterdir() if d.name.endswith("_damsdet_ortak-test_s0")]
    assert len(dams) == 1
    modeller["damsdet"] = dams[0]
    for ad, d in modeller.items():
        E = hk.Eslesme(cg, hk.preds_oku(preds_yol(d, "temiz")))
        O["temiz_map50"][ad] = {"tam": E.ap()[0], "A": E.ap(A)[0], "B": E.ap(B)[0], "C": E.ap(C)[0], "BC_456": E.ap(sorted(s456))[0]}
        print(ad, {k: round(v, 2) for k, v in O["temiz_map50"][ad].items()}, flush=True)
    for m in ("cft", "kolA", "kolB", "dual", "h01"):
        O["temiz_map50"][m] = {k: float(np.mean([O["temiz_map50"][f"{m}_s{s}"][k] for s in (0, 1, 2)])) for k in ("tam", "A", "B", "C", "BC_456")}
    dm = O["temiz_map50"]["damsdet"]; cf = O["temiz_map50"]["cft"]
    O["acik_damsdet_eksi_cft"] = {k: dm[k] - cf[k] for k in ("tam", "A", "B", "C")}
    print("açık DAMSDet − CFT:", {k: round(v, 2) for k, v in O["acik_damsdet_eksi_cft"].items()})
    (WS / "results" / "analysis" / "k5_cft_teshis.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
