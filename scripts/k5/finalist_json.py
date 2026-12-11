# -*- coding: utf-8 -*-
"""sonuclar/k5-finalistler.json — k5_modeller.py kaydının makine okur dökümü + ağırlık sha256'ları (test kilidinden ÖNCE).
Ağırlık yerelde yoksa Drive kopyasından hesaplanır (H05 s1/s2: k4-h05b). Köprü (k5_degerlendir.py) test/OOD koşumunda ağırlığın
sha256'sını bu dosyayla karşılaştırır; uyuşmazsa DURUR. Kullanım: env/.venv/Scripts/python.exe scripts/k5/finalist_json.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k5_modeller as KM  # noqa: E402

DRIVE = Path("<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = {"surum": KM.SURUM, "olusturma": time.strftime("%Y-%m-%dT%H:%M:%S"), "modeller": {}, "d5_val": {},
           "senaryo_kumeleri": {k: KM.senaryolar(k) for k in ("ana", "dolgu", "tam")}, "kahin": KM.KAHIN, "kodek": KM.KODEK,
           "damsdet": KM.DAMSDET, "ood_veri": KM.OOD_VERI}
    for tablo, hedef in ((KM.MODELLER, "modeller"), (KM.D5_VAL, "d5_val")):
        for k, M in tablo.items():
            kaynak = "yerel"
            try:
                p, run = KM.agirlik_yolu(M, WS)
                if not p.exists():
                    raise FileNotFoundError
            except (SystemExit, FileNotFoundError):
                p, run = KM.agirlik_yolu(M, DRIVE)
                kaynak = "drive"
            rel = p.relative_to(WS if kaynak == "yerel" else DRIVE).as_posix()
            out[hedef][k] = {**{x: M[x] for x in ("rakip", "model", "seed", "grup", "senaryo_kumesi", "ood", "ek_modul")},
                             "run": run, "agirlik": rel, "agirlik_sha256": sha(p), "sha_kaynagi": kaynak}
            print(f"{k:<14} {run:<48} {out[hedef][k]['agirlik_sha256'][:12]} ({kaynak})", flush=True)
    yol = WS / "sonuclar" / "k5-finalistler.json"
    yol.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", yol, "·", len(out["modeller"]), "model +", len(out["d5_val"]), "D5 (val)")


if __name__ == "__main__":
    main()
