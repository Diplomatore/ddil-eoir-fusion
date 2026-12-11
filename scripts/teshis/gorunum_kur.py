# Wan test bölmesi (840) ve iki test kümesinin kesişimi (165) için çatal düzeninde görünüm kurar (sabit bağlantı).
# sira=wan → etiket sınıfı 3↔4 takas (Wan: People,Car,Bus,Lamp,Motorcycle,Truck; biz: People,Car,Bus,Motorcycle,Lamp,Truck)
import sys, os, json, shutil
from pathlib import Path
veri, wan, hedef = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
L_te = set(l.strip() for l in open(veri / "splits" / "m3fd_lituyum8020_test.txt") if l.strip())
W_te = [Path(i["file_name"]).stem for i in json.load(open(wan / "M3FD_test.json", encoding="utf-8"))["images"]]
kumeler = {"wan_test": W_te, "ortak165": sorted(set(W_te) & L_te), "lit_test": sorted(L_te)}
def kaynak(i):
    for b in ("test", "train"):
        d = veri / "m3fd" / "lituyum8020" / b
        if (d / "images_rgb" / f"{i}.png").exists(): return d
    raise SystemExit(i)
ADLAR = {"biz": ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"], "wan": ["People", "Car", "Bus", "Lamp", "Motorcycle", "Truck"]}
for ad, ids in kumeler.items():
    for sira in ("biz", "wan"):
        kok = hedef / f"{ad}_{sira}"
        if kok.exists(): shutil.rmtree(kok)
        for mod in ("visible", "infrared"): (kok / mod / "val").mkdir(parents=True)
        for i in ids:
            d = kaynak(i)
            os.link(d / "images_rgb" / f"{i}.png", kok / "visible" / "val" / f"{i}.png")
            os.link(d / "images_ir" / f"{i}.png", kok / "infrared" / "val" / f"{i}.png")
            satir = []
            for ln in (d / "labels" / f"{i}.txt").read_text().splitlines():
                t = ln.split()
                if not t: continue
                c = int(t[0])
                if sira == "wan" and c in (3, 4): c = 7 - c
                satir.append(" ".join([str(c)] + t[1:]))
            for mod in ("visible", "infrared"): (kok / mod / "val" / f"{i}.txt").write_text("\n".join(satir) + "\n")
        for k, mod in (("dual", "visible"), ("rgb", "visible"), ("ir", "infrared")):
            (kok / f"{k}.yaml").write_text(f"path: {kok.as_posix()}\ntrain: {mod}/val\nval: {mod}/val\nnc: 6\nnames: {ADLAR[sira]}\n")
        print(ad, sira, len(ids))
