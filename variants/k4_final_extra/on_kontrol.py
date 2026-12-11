# -*- coding: utf-8 -*-
"""k4-ek-son aşama 1 (CPU, model yok): GPU satırlarından ÖNCE girdi/ref kapısı. Eğitim yok, val'e bakmaz.

Denetler (hepsi tutmalı → ek_son_ana = 1):
  1. H05 s1/s2 ve taban dual s0–s2 ağırlıkları var; sha256 = variants/h11_padding/agirliklar.json kaydı
     (H05 s1/s2 kaynağı k4-h05b, Drive'dan kopya; Drive erişilebilirse Drive dosyasının sha256'sı da eşit olmalı).
  2. variants/h11_padding/modeller.py: h05_s1/h05_s2 koşum kimlikleri k4-h05b koşumlarıyla aynı.
  3. YEREL (GTX 1650) H11 referansları rc 0: h11_{h05,h01,dual}_ref_s0–s2 (sıfır) ve h11_{h05,h01,dual}_s0–s2 (gri/satır).
     R'ler bu yerel ref'lere göre hesaplanır (tahlil-H11-d2 emsali: L4 ↔ GTX farkı; L4 değeri payda olmaz).
  4. H15 YOLO kodek önbelleği: manifest ihlalsiz, kodek_kayit.jsonl sha256 = manifest, Kol Z = Z-a (k4-h15-v2 beklentisi).
  5. H14 komşu eşlemesi sha256 = k4-h14-a0 beklentisindeki dondurulmuş değer.
  6. H01 T satırı (k4-h14-a0, h14a0_h01_noop_s0–s2) rc 0 — dual T'nin eşi.
Kullanım: env/.venv/Scripts/python.exe variants/k4_final_extra/on_kontrol.py [--run-dir {RUN_DIR}]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DRIVE = Path("<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/runs")
H05B = {1: "20261209-071317_yolov8_dual_md_dilim_s1", 2: "20261209-081111_yolov8_dual_md_dilim_s2"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def kosum_bul(varyant, seed):
    son = None
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{seed}")):
        if (d / ".done").exists() and json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") == 0 \
                and (d / "metrics.json").exists():
            son = d
    return son


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    t0 = time.time()
    from modeller import MODELLER
    import h11_padding as H11
    kayit = json.loads((WS / "variants" / "h11_padding" / "agirliklar.json").read_text(encoding="utf-8"))
    H, R = [], {"agirlik": {}, "ref": {}, "drive": {}}
    # 1–2 ağırlıklar
    for k in ("h05_s1", "h05_s2", "dual_s0", "dual_s1", "dual_s2", "h01_s0", "h01_s1", "h01_s2", "h05_s0"):
        run = MODELLER[k]["run"]
        yol, _ = H11.agirlik_bul(run)
        if not yol.exists():
            H.append(f"{k}: ağırlık yok {yol}"); continue
        s = sha256(yol)
        R["agirlik"][k] = {"run": run, "dosya": str(yol.relative_to(WS)).replace("\\", "/"), "sha256": s,
                           "kayit_esit": kayit.get(run, {}).get("sha256") == s}
        if run not in kayit:
            H.append(f"{k}: agirliklar.json kaydı yok ({run})")
        elif kayit[run]["sha256"] != s:
            H.append(f"{k}: sha256 kayıtla uyuşmuyor")
    for sd, run in H05B.items():
        if MODELLER[f"h05_s{sd}"]["run"] != run:
            H.append(f"modeller.py h05_s{sd} = {MODELLER[f'h05_s{sd}']['run']} ≠ k4-h05b {run}")
        dy = DRIVE / run / "egitim" / "weights" / "best.pt"
        if dy.exists():
            ds = sha256(dy)
            R["drive"][f"h05_s{sd}"] = {"yol": str(dy), "sha256": ds, "yerel_esit": ds == R["agirlik"].get(f"h05_s{sd}", {}).get("sha256")}
            if not R["drive"][f"h05_s{sd}"]["yerel_esit"]:
                H.append(f"h05_s{sd}: Drive sha256 yerelden farklı")
        else:
            R["drive"][f"h05_s{sd}"] = "Drive erişilemedi (yerel kayıt sha'sı esas)"
    # 3 yerel H11 ref'leri
    for mo in ("h05", "h01", "dual"):
        for sd in (0, 1, 2):
            for v in (f"h11_{mo}_ref", f"h11_{mo}"):
                d = kosum_bul(v, sd)
                if d is None:
                    H.append(f"yerel ref yok: {v}_s{sd}"); continue
                m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                cih = m.get("cihaz", "")
                R["ref"][f"{v}_s{sd}"] = {"run": d.name, "cihaz": cih}
                if "1650" not in str(cih):
                    H.append(f"{v}_s{sd}: ref cihazı GTX 1650 değil ({cih})")
    # 4 kodek önbelleği
    kok = WS / "data" / "kodek_onbellek" / "yolo"
    man = json.loads((kok / "manifest.json").read_text(encoding="utf-8"))
    ks = sha256(kok / "kodek_kayit.jsonl")
    R["kodek"] = {"ihlal": len(man["ihlal"]), "kayit_sha_esit": ks == man["kodek_kayit_sha256"], "kol_z": man["kol_z"]["secim"]}
    if man["ihlal"] or ks != man["kodek_kayit_sha256"] or man["kol_z"]["secim"] != "Z-a":
        H.append(f"kodek önbelleği: {R['kodek']}")
    # 5 komşu eşlemesi
    bk = json.loads((WS / "queues" / "k4-h14-a0.beklenti.json").read_text(encoding="utf-8"))["komsu_esleme"]["sha256"]
    kms = sha256(WS / "data" / "splits" / "m3fd_sahne_val_komsu.json")
    R["komsu_sha_esit"] = kms == bk
    if kms != bk:
        H.append("komşu eşlemesi sha256 dondurulmuş değerden farklı")
    # 6 H01 T eşi
    for sd in (0, 1, 2):
        d = kosum_bul("h14a0_h01_noop", sd)
        R["ref"][f"h14a0_h01_noop_s{sd}"] = d.name if d else None
        if d is None:
            H.append(f"H01 T eşi yok: h14a0_h01_noop_s{sd}")
    ok = not H
    out = {"ek_son_ana": int(ok), "ek_son_ihlal": len(H), "ek_son_agirlik_n": len(R["agirlik"]),
           "egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu", "alt_grup": {}}
    print(json.dumps({"ihlaller": H, **R}, ensure_ascii=False, indent=1))
    if a.run_dir:
        rd = Path(a.run_dir)
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "on_kontrol.json").write_text(json.dumps({"ihlaller": H, **R, "sure_sn": round(time.time() - t0, 1)},
                                                       ensure_ascii=False, indent=1), encoding="utf-8")
        (rd / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[k4-ek-son ön-kontrol] {'GEÇTİ' if ok else 'İHLAL'} ({len(H)} ihlal, {time.time() - t0:.1f} s)")
    if not ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
