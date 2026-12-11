# -*- coding: utf-8 -*-
"""H11 — ağırlıkları Drive'dan (Drive for desktop) yerel runs/<id>/egitim/weights/ altına kopyalar, sha256 kaydeder.

Hangi dosya: koşumun KENDİ metrics.json'ını üreten ağırlık = runs/<id>/degerlendirme/eval_ozet.json "agirlik" alanının
dosya adı (YOLO kolları ve CFT taban: best.pt; H04 kolları: last.pt). Var olan yerel dosyanın ÜZERİNE YAZILMAZ: varsa
yalnız sha256'sı Drive kopyasıyla karşılaştırılır (farklıysa DUR). Kayıt: variants/h11_padding/agirliklar.json.

Kullanım:
  env/.venv/Scripts/python.exe variants/h11_padding/agirlik_kopyala.py --dalga 1|2|3|4 [--run-dir {RUN_DIR}]
  env/.venv/Scripts/python.exe variants/h11_padding/agirlik_kopyala.py --kosumlar <id>[,<id>...]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
sys.path.insert(0, str(BURADA))
from modeller import DALGALAR, MODELLER  # noqa: E402

DRIVE = Path("<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/runs")
KAYIT = BURADA / "agirliklar.json"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for parca in iter(lambda: f.read(1 << 22), b""):
            h.update(parca)
    return h.hexdigest()


def agirlik_adi(run):
    e = WS / "runs" / run / "degerlendirme" / "eval_ozet.json"
    if not e.exists():
        raise SystemExit(f"DUR: {e} yok (koşumun değerlendirme özeti yerelde değil)")
    return Path(json.loads(e.read_text(encoding="utf-8"))["agirlik"].replace("\\", "/")).name


def kopyala(run, kayit):
    ad = agirlik_adi(run)
    yerel = WS / "runs" / run / "egitim" / "weights" / ad
    uzak = DRIVE / run / "egitim" / "weights" / ad
    t0 = time.time()
    if yerel.exists():
        s = sha256(yerel)
        if uzak.exists() and run not in kayit:
            su = sha256(uzak)
            if su != s:
                raise SystemExit(f"DUR: {run}/{ad} yerel ≠ Drive sha256 ({s[:12]} ≠ {su[:12]})")
        durum = "yerelde vardı (üzerine yazılmadı)"
    else:
        if not uzak.exists():
            raise SystemExit(f"DUR: Drive'da yok: {uzak}")
        yerel.parent.mkdir(parents=True, exist_ok=True)
        tmp = yerel.with_suffix(".pt.kopya")
        shutil.copyfile(uzak, tmp)
        su, s = sha256(uzak), sha256(tmp)
        if su != s:
            tmp.unlink()
            raise SystemExit(f"DUR: kopya sha256 tutmuyor: {run}/{ad}")
        os.replace(tmp, yerel)
        durum = "Drive'dan kopyalandı"
    eski = kayit.get(run)
    if eski and eski["sha256"] != s:
        raise SystemExit(f"DUR: {run} kayıtlı sha256 {eski['sha256'][:12]} ≠ {s[:12]}")
    kayit[run] = {"dosya": str(yerel.relative_to(WS)).replace("\\", "/"), "sha256": s, "boyut": yerel.stat().st_size,
                  "kaynak": str(uzak), "durum": durum, "zaman": datetime.now().isoformat(timespec="seconds")}
    print(f"[agirlik] {run}/{ad}: {durum} · sha256 {s[:16]}… · {time.time() - t0:.0f} s", flush=True)
    return s


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dalga", type=int, default=None)
    ap.add_argument("--kosumlar", default=None)
    ap.add_argument("--run-dir", default=None, help="kuyruk satırıyla koşunca metrics.json buraya")
    a = ap.parse_args()
    if a.kosumlar:
        runs = a.kosumlar.split(",")
    else:
        runs = [MODELLER[m]["run"] for m in DALGALAR[a.dalga]]
    kayit = json.loads(KAYIT.read_text(encoding="utf-8")) if KAYIT.exists() else {}
    t0 = time.time()
    for r in runs:
        kopyala(r, kayit)
        tmp = KAYIT.with_suffix(".tmp")
        tmp.write_text(json.dumps(kayit, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, KAYIT)
    if a.run_dir:
        m = {"h11_ana": float(len(runs)), "h11_agirlik_sayisi": len(runs), "egitim_sure_sn": 0.0, "param_sayisi": 0,
             "cihaz": "cpu", "kopya_sure_sn": round(time.time() - t0, 1), "alt_grup": {}}
        (Path(a.run_dir) / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"[agirlik] {len(runs)} ağırlık hazır · kayıt {KAYIT}")


if __name__ == "__main__":
    main()
