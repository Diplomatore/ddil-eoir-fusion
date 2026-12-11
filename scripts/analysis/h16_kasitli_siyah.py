# -*- coding: utf-8 -*-
"""H16 (kart hypotheses/H16.md, KEŞİFSEL, yalnız val). Eğitim YOK.

  degerlendir --seed S --run-dir D : H05 sS × zamansal kopya T. H14-a0 / H13 değerlendirme makinesi AYNEN
                                     (h13_kahin_dolgu.cmd_degerlendir, kol noop = kancasız) → metrics.json + h16_ana.
  ozet                              : Δ_K, Δ_A ve betimleyiciler → results/analysis/h16_kasitli_siyah.json
"""
import argparse
import json
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

T_SEN = ("paket_kaybi_p30_zaman", "paket_kaybi_p50_zaman")
VAL_DIR = WS / "data" / "m3fd" / "sahne" / "val"
MDE = 2.15


def atomik_json(yol, veri):
    yol = Path(yol); tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8"); tmp.replace(yol)


def cmd_degerlendir(a):
    import h13_kahin_dolgu as H13
    H13.MODEL_KOLLARI.setdefault("h05", ("noop",))     # yalnız kancasız kol; H13'ün h01/dual yolu değişmez
    ns = argparse.Namespace(model="h05", seed=a.seed, kol="noop", senaryolar=",".join(T_SEN), agirlik=None,
                            bolum_dir=str(VAL_DIR), cihaz=a.cihaz, imgsz=a.imgsz, run_dir=a.run_dir)
    H13.cmd_degerlendir(ns)
    rd = Path(a.run_dir)
    m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    p30, p50 = m[f"val_map50__{T_SEN[0]}"], m[f"val_map50__{T_SEN[1]}"]
    m.update({"h16_paket__zaman": (p30 + p50) / 2, "h16_ana": (p30 + p50) / 2, "h16_model": "h05",
              "h16_kesifsel_postHoc": 1})
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    atomik_json(rd / "metrics.json", m)
    print(f"[h16] H05 s{a.seed} noop: paket_T = {(p30 + p50) / 2:.2f} (p30 {p30:.2f} / p50 {p50:.2f})", flush=True)


def son_kosum(varyant, s):
    son = None
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{s}")):
        dn = d / ".done"
        if dn.exists() and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0 and (d / "metrics.json").exists():
            son = d
    return son


def cmd_ozet(a):
    import numpy as np
    from scipy import stats
    kayit = {"h05_0": ("h11_h05_ref", "h11_paket_ort__sifir"), "h05_T": ("h16_h05_zaman", "h16_paket__zaman"),
             "h01_T": ("h14a0_h01_noop", "h14_paket__zaman"), "dual_T": ("h14a0_dual_noop", "h14_paket__zaman")}
    V, run, cihaz = {k: [] for k in kayit}, {k: [] for k in kayit}, set()
    for s in (0, 1, 2):
        for k, (v, an) in kayit.items():
            d = son_kosum(v, s)
            assert d is not None, f"eksik koşum: {v} s{s}"
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            V[k].append(m[an]); run[k].append(d.name); cihaz.add(m.get("cihaz"))
    V = {k: np.array(v) for k, v in V.items()}

    def fark(x, y):
        d = V[x] - V[y]
        p = float(stats.ttest_rel(V[x], V[y]).pvalue)
        return {"ort": float(d.mean()), "sd": float(d.std(ddof=1)), "tohum": d.round(3).tolist(), "p": p,
                "pozitif": int((d > 0).sum())}
    dK, dA = fark("h05_0", "h05_T"), fark("h05_0", "h01_T")
    k_ok = dK["ort"] >= MDE and dK["pozitif"] == 3
    a_ok = dA["ort"] >= MDE and dA["pozitif"] == 3
    karar = ("KASITLI SİYAH ÜSTÜN" if k_ok and a_ok else
             "İMZA DEĞERLİ, ALICI EŞİT" if k_ok and abs(dA["ort"]) < MDE else
             "ÖLDÜR (kopya yeter)" if not k_ok else "ARA (Δ_A ≤ −MDE)")
    out = {"kart": "hypotheses/H16.md", "kesifsel": True, "cihaz": sorted(map(str, cihaz)),
           "ortalama": {k: float(v.mean()) for k, v in V.items()}, "tohum": {k: v.round(3).tolist() for k, v in V.items()},
           "kosumlar": run, "delta_K": dK, "delta_A": dA,
           "betimleyici": {"h05T_eksi_h01T": fark("h05_T", "h01_T"), "h05T_eksi_dualT": fark("h05_T", "dual_T")},
           "karar": karar, "MDE": MDE}
    atomik_json(WS / "results" / "analysis" / "h16_kasitli_siyah.json", out)
    print(json.dumps({"ortalama": out["ortalama"], "delta_K": dK, "delta_A": dA, "karar": karar}, ensure_ascii=False, indent=1))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)
    d = sp.add_parser("degerlendir")
    d.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    d.add_argument("--cihaz", default="cuda:0"); d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--run-dir", required=True)
    sp.add_parser("ozet")
    a = ap.parse_args()
    {"degerlendir": cmd_degerlendir, "ozet": cmd_ozet}[a.komut](a)


if __name__ == "__main__":
    main()
