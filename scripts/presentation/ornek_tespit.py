"""Danışman sunumu için açıklayıcı tespit görseli (yalnız VAL kümesi; test kümesine dokunmaz).

Kural (betimleyici, ön-kayıtsız; sunumda "açıklayıcı örnek" diye etiketlenir):
  aday = hero toplu kümesi (40 val kare). Her aday ve senaryo (rgb_karartma, ir_karartma) için taban dual ve H01 (s0)
  koşturulur; GT eşleşmesi H11.eslesme_bayrak (IoU ≥ 0.5). Gösterilen kare = senaryo başına (H01 bulunan − dual bulunan)
  en büyük olan; eşitlikte küçük kimlik. Toplu sayımlar da yazılır (tüm adaylar üzerinden), böylece örnek seçiminin
  genel tabloyu temsil edip etmediği görülür.
Çıktı: results/figures/presentation/ornek_<senaryo>.jpg + ornek_tespit.json
"""
import json
import sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cv2  # noqa: E402
import hero_figur as HF  # noqa: E402
import bozulma as BZ  # noqa: E402
import h11_padding as H11  # noqa: E402
import rakip_degerlendir as RD  # noqa: E402
from modeller import MODELLER as MK  # noqa: E402

CIK = WS / "results" / "figures" / "presentation"
CIK.mkdir(parents=True, exist_ok=True)
SENARYOLAR = ("rgb_karartma", "ir_karartma")


def main():
    import torch
    torch.set_num_threads(4)
    S = json.loads((HF.CIKTI / "kare_secimi.json").read_text(encoding="utf-8"))
    G, ann = HF.coco_yukle()
    gmap = {g["id"]: g for g in G}
    U = {}
    for mk, anahtar, _ in HF.MODELLER:
        yol, _ = H11.agirlik_bul(MK[anahtar]["run"])
        U[mk] = RD.uyarlayici_kur("yolov8_dual", str(HF.REPO), str(yol), "cpu")
    sonuc, toplam = {}, {s: {"gt": 0, "dual": 0, "h01": 0} for s in SENARYOLAR}
    for gid in S["toplu"]:
        g = gmap[gid]
        rgb0 = cv2.imread(str(HF.VAL_DIR / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
        ir0 = cv2.imread(str(HF.VAL_DIR / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
        rgb1, ir1 = HF.RgbtBoyut(rgb0, ir0)
        h1, w1 = rgb1.shape[:2]
        h0, w0 = g["height"], g["width"]
        sekil = RD.val_sekli(h0, w0, HF.IMGSZ, 32)
        dh, dw = (sekil[0] - h1) / 2, (sekil[1] - w1) / 2
        gt = HF.gt_dizi(ann.get(gid, []))
        for sen in SENARYOLAR:
            r2, i2, _ = BZ.boz(rgb1, ir1, sen, gid, 0)
            kayit = {"gt": (gt[:, 1:] * (h1 / h0)).round(1).tolist(), "model": {}}
            for mk in U:
                x, _ = U[mk].girdi(r2, i2, sekil)
                dd = U[mk].ileri(x)
                dd = dd.detach().cpu().numpy().astype(np.float64) if len(dd) else np.zeros((0, 6))
                dm = dd.copy()
                if len(dm):
                    dm[:, [0, 2]] -= dw
                    dm[:, [1, 3]] -= dh
                do = dm.copy()
                if len(do):
                    do[:, [0, 2]] = (do[:, [0, 2]] * (w0 / w1)).clip(0, w0)
                    do[:, [1, 3]] = (do[:, [1, 3]] * (h0 / h1)).clip(0, h0)
                ok, _, _ = H11.eslesme_bayrak(do, gt)
                kayit["model"][mk] = {"gt_ok": np.asarray(ok, bool).tolist(),
                                      "kutu": dm[dm[:, 4] >= HF.FP_GUVEN].round(1).tolist() if len(dm) else []}
                toplam[sen][mk] += int(np.sum(ok))
            toplam[sen]["gt"] += len(gt)
            sonuc[f"{gid}/{sen}"] = kayit
        print(f"[ornek] {gid}", flush=True)
    secim = {}
    for sen in SENARYOLAR:
        aday = [(sum(sonuc[f"{g}/{sen}"]["model"]["h01"]["gt_ok"]) - sum(sonuc[f"{g}/{sen}"]["model"]["dual"]["gt_ok"]), -g, g)
                for g in S["toplu"]]
        _, _, gid = max(aday)
        secim[sen] = gid
        g = gmap[gid]
        rgb0 = cv2.imread(str(HF.VAL_DIR / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
        ir0 = cv2.imread(str(HF.VAL_DIR / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
        rgb1, ir1 = HF.RgbtBoyut(rgb0, ir0)
        kalan = cv2.cvtColor(ir1, cv2.COLOR_GRAY2BGR) if sen == "rgb_karartma" else rgb1.copy()
        cv2.imwrite(str(CIK / f"kare_{gid}_rgb.jpg"), rgb1, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(str(CIK / f"kare_{gid}_ir.jpg"), ir1, [cv2.IMWRITE_JPEG_QUALITY, 85])
        k = sonuc[f"{gid}/{sen}"]
        for mk in ("dual", "h01"):
            im = kalan.copy()
            for b, ok in zip(k["gt"], k["model"][mk]["gt_ok"]):
                x1, y1, x2, y2 = map(int, b)
                renk = (235, 165, 45) if ok else (40, 120, 250)  # bulunan mavi, kaçırılan turuncu (renk körü dostu)
                cv2.rectangle(im, (x1, y1), (x2, y2), renk, 3 if ok else 2, lineType=cv2.LINE_AA)
            cv2.imwrite(str(CIK / f"ornek_{sen}_{mk}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    O = {"kural": __doc__, "kume": "val", "secim": secim, "toplam": toplam,
         "secilen_kare": {sen: {mk: [int(np.sum(sonuc[f"{secim[sen]}/{sen}"]["model"][mk]["gt_ok"])),
                                     len(sonuc[f"{secim[sen]}/{sen}"]["gt"])] for mk in ("dual", "h01")} for sen in SENARYOLAR}}
    (CIK / "ornek_tespit.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: O[k] for k in ("secim", "toplam", "secilen_kare")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
