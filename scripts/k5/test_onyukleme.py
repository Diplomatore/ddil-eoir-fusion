# -*- coding: utf-8 -*-
"""Ön-yükleyicinin (k5_degerlendir.OnYukleyici) SONUÇ-NÖTR olduğunun testi: aynı model × bölüm × senaryolar, --onyukleme 0 ve N
ile iki koşum → eval_ozet.json (süre/gecikme alanları hariç) ve bütün preds_<s>.json.gz içerikleri BAYT-AYNI olmalı; metrics.json
(süre hariç) aynı. Ayrıca duvar süreleri raporlanır. Kullanım:
  env/.venv/Scripts/python.exe scripts/k5/test_onyukleme.py --model dual_s0 --senaryolar temiz,gurultu,paket_kaybi_p50_zaman \
      --cihaz cuda:0 --cikti results/analysis/k5_onyukleme_test.json
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
SURE = ("degerlendirme_sure_sn", "gecikme_ms", "gecikme_ucuca_ms", "gecikme_n", "kurulum_sn", "sure_sn")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dual_s0")
    ap.add_argument("--senaryolar", default="temiz,gurultu,paket_kaybi_p50_zaman")
    ap.add_argument("--veri", default="m3fd_val")
    ap.add_argument("--bolum-dir", default=None)
    ap.add_argument("--cihaz", default="cuda:0")
    ap.add_argument("--isci", type=int, default=3)
    ap.add_argument("--gecici", default=str(WS / "runs" / "_k5_onyukleme_test"))
    ap.add_argument("--cikti", default=str(WS / "results" / "analysis" / "k5_onyukleme_test.json"))
    a = ap.parse_args()
    G = Path(a.gecici)
    sure = {}
    for n in (0, a.isci):
        d = G / f"isci{n}"
        d.mkdir(parents=True, exist_ok=True)
        k = [sys.executable, str(WS / "scripts" / "k5" / "k5_degerlendir.py"), "model", "--model", a.model, "--veri", a.veri,
             "--senaryolar", a.senaryolar, "--cihaz", a.cihaz, "--onyukleme", str(n), "--run-dir", str(d)]
        if a.bolum_dir:
            k += ["--bolum-dir", a.bolum_dir]
        t0 = time.time()
        r = subprocess.run(k, cwd=str(WS), env={**os.environ, "PYTHONIOENCODING": "utf-8"}, capture_output=True, text=True,
                           encoding="utf-8")
        sure[n] = round(time.time() - t0, 1)
        if r.returncode:
            raise SystemExit(f"koşum hata (isci {n}): {r.stdout[-800:]}{r.stderr[-800:]}")
    A, B = G / "isci0", G / f"isci{a.isci}"

    def temizle(x):
        if isinstance(x, dict):
            return {k: temizle(v) for k, v in x.items() if k not in SURE and k not in ("onyukleme", "zaman", "cikti", "ilerleme")}
        return x
    fark = []
    ea = temizle(json.loads((A / "degerlendirme" / "eval_ozet.json").read_text(encoding="utf-8")))
    eb = temizle(json.loads((B / "degerlendirme" / "eval_ozet.json").read_text(encoding="utf-8")))
    if ea != eb:
        fark.append("eval_ozet")
    np_ = 0
    for p in sorted((A / "degerlendirme").glob("preds_*.json.gz")):
        q = B / "degerlendirme" / p.name
        np_ += 1
        if gzip.open(p).read() != gzip.open(q).read():
            fark.append(p.name)
    ma = temizle(json.loads((A / "metrics.json").read_text(encoding="utf-8")))
    mb = temizle(json.loads((B / "metrics.json").read_text(encoding="utf-8")))
    if ma != mb:
        fark.append("metrics")
    ay = json.loads((B / "k5_ayar.json").read_text(encoding="utf-8"))["onyukleme"]
    sonuc = {"model": a.model, "senaryolar": a.senaryolar, "cihaz": a.cihaz, "preds_dosya": np_, "fark": fark,
             "GECTI": not fark, "duvar_sn": {"kapali": sure[0], f"isci{a.isci}": sure[a.isci]},
             "hizlanma": round(sure[0] / sure[a.isci], 3), "onyukleme_sayac": ay, "zaman": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False))
    sys.exit(0 if not fark else 1)


if __name__ == "__main__":
    main()
