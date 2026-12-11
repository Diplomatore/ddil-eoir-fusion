# Temiz val karelerinde 16-satırlık şerit sınırlarında tamamen 0 olan şerit var mı? (girdi-türevli maske gerçekleştirilebilirliği; karar dışı)
import sys, numpy as np
from pathlib import Path
from PIL import Image
ws = Path(sys.argv[1])
d = ws / "data/m3fd/sahne/val"
toplam = sifir_rgb = sifir_ir = kare_rgb = kare_ir = 0
for p in sorted((d / "images_rgb").glob("*")):
    q = d / "images_ir" / p.name
    if not q.exists():
        c = list((d / "images_ir").glob(p.stem + ".*")); q = c[0]
    a = np.asarray(Image.open(p).convert("RGB")); b = np.asarray(Image.open(q).convert("L"))
    for x, ad in ((a, "rgb"), (b, "ir")):
        h = x.shape[0]; n = int(np.ceil(h / 16)); z = 0
        for s in range(n):
            if not x[s*16:min(h,(s+1)*16)].any(): z += 1
        if ad == "rgb": sifir_rgb += z; kare_rgb += z > 0
        else: sifir_ir += z; kare_ir += z > 0
    toplam += 1
print({"kare": toplam, "sifir_serit_rgb": sifir_rgb, "kare_rgb": kare_rgb, "sifir_serit_ir": sifir_ir, "kare_ir": kare_ir})
