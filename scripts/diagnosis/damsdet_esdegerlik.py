# -*- coding: utf-8 -*-
"""DAMSDet uyarlayıcı ↔ RESMÎ okuyucu eşdeğerlik denetimi (birim testi; performans metriği HESAPLAMAZ).

Aynı N val karesini (i) resmî yoldan — config `TestDataset` (Multi_ImageFolder) + `TestReader` (ppdet DataLoader,
resmî tools/multi_infer.py'nin kullandığı yol) — ve (ii) bizim uyarlayıcımızdan (`scripts/damsdet_degerlendir.py`,
senaryo 'temiz') geçirir; aynı model nesnesiyle tahminleri karşılaştırır. Eşdeğerse kanal sırası (vis/ir), renk
sırası (RGB), yeniden boyutlama, normalizasyon ve kutu ölçekleme resmî hatla AYNIDIR.

Kullanım: <paddle-python> scripts/diagnosis/damsdet_esdegerlik.py --bolum-dir data/m3fd/sahne/val --n-kare 50 --cikti X.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA.parent))
import damsdet_degerlendir as DD  # noqa: E402  (DLL yolu + uyarlayıcı)
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolum-dir", required=True)
    ap.add_argument("--n-kare", type=int, default=50)
    ap.add_argument("--cihaz", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    bolum = Path(a.bolum_dir).resolve()
    tur, _ = DD.bolum_turu(bolum)
    if tur == "test":
        raise SystemExit("TEST KİLİTLİ: eşdeğerlik denetimi yalnız val'de")
    coco = json.loads((bolum / "coco.json").read_text(encoding="utf-8"))
    imgs = sorted(coco["images"], key=lambda x: x["id"])
    sec = np.linspace(0, len(imgs) - 1, a.n_kare).round().astype(int)
    imgs = [imgs[i] for i in sec]
    vis = [str(bolum / "images_rgb" / g["file_name"]) for g in imgs]
    ir = [str(bolum / "images_ir" / g["file_name"]) for g in imgs]

    U = DD.DamsdetUyarlayici(DD.VARS_REPO, DD.VARS_CONFIG, DD.VARS_AGIRLIK, a.cihaz)
    P = U.paddle
    eski = os.getcwd()
    os.chdir(str(DD.VARS_REPO))
    try:
        from ppdet.core.workspace import create
        ds = create("TestDataset")()
        ds.set_images(vis, ir)
        loader = create("TestReader")(ds, 0)
        resmi = []
        with P.no_grad():
            for data in loader:
                out = U.model(data)
                n = int(out["bbox_num"].numpy()[0])
                resmi.append(out["bbox"].numpy()[:n])
    finally:
        os.chdir(eski)
    assert len(resmi) == len(imgs), (len(resmi), len(imgs))

    farklar = []
    for g, r in zip(imgs, resmi):
        girdi, _ = U.hazirla(bolum / "images_rgb" / g["file_name"], bolum / "images_ir" / g["file_name"], "temiz", g["id"], 0)
        b = U.ileri(girdi)
        # aynı sıra (top-k) beklenir; sıralama küçük sayısal farklarla değişebilir → skor sıralı karşılaştır
        ust = r[:, 1] >= 0.05
        f = {"id": g["id"], "n_resmi": int(len(r)), "n_bizim": int(len(b)),
             "etiket_ayni_ilk20": bool(np.array_equal(r[:20, 0], b[:20, 0])),
             "maks_skor_fark": float(np.abs(np.sort(r[:, 1]) - np.sort(b[:, 1])).max()),
             "maks_kutu_fark_px_ilk20": float(np.abs(r[:20, 2:] - b[:20, 2:]).max()),
             "n_skor_ust_005_resmi": int(ust.sum()), "n_skor_ust_005_bizim": int((b[:, 1] >= 0.05).sum())}
        farklar.append(f)
    ozet = {"n_kare": len(imgs), "bolum": str(bolum), "bolum_turu": tur, "cihaz": a.cihaz,
            "etiket_ayni_ilk20_hepsi": all(f["etiket_ayni_ilk20"] for f in farklar),
            "maks_skor_fark": max(f["maks_skor_fark"] for f in farklar),
            "maks_kutu_fark_px_ilk20": max(f["maks_kutu_fark_px_ilk20"] for f in farklar),
            "kare": farklar}
    ozet["ESDEGER"] = bool(ozet["etiket_ayni_ilk20_hepsi"] and ozet["maks_skor_fark"] < 1e-3 and ozet["maks_kutu_fark_px_ilk20"] < 0.5)
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in ozet.items() if k != "kare"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
