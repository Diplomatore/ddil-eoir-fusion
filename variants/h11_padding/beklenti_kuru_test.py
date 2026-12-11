# -*- coding: utf-8 -*-
"""H11 beklenti + özet KURU TESTİ — sahte koşumlarla, GEÇİCİ KÖKTE (gerçek runs/ ve results/'a YAZMAZ).

Gerçek `beklenti_kontrol.py` (SK) + `scripts/beklenti_ozel.py` + `scripts/analysis/h11_padding.py ozet` (--bootstrap 0), gerçek
`queues/k4-h11-d1.beklenti.json`'ın kopyasıyla. Senaryolar: ARA / KORUNDU / ÇÖKTÜ / DÜZLÜK / tavan (a), (b), (c), (d), (e) /
plasebo (iki kol bit-aynı) / eksik ek denetim. Her senaryoda kapı dönüş kodları ve özet etiketi beklenenle karşılaştırılır.
Kullanım: env/.venv/Scripts/python.exe variants/h11_padding/beklenti_kuru_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SK = Path("<WS>/tools")
PY = sys.executable
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
KUYRUK = "k4-h11-d1"
REF = {"h05": {"run": "20261208-100019_yolov8_dual_md_dilim_s0", "p30": 31.097800195143204, "p50": 29.794649824203205, "temiz": 34.27794514739113},
       "h01": {"run": "20261207-044840_yolov8_dual_md_s0", "p30": 23.277855840365305, "p50": 21.31586506243817, "temiz": 35.28436204496438}}
SEN = {"sifir": ("paket_kaybi_p30", "paket_kaybi_p50"), "gri": ("paket_kaybi_p30_gri", "paket_kaybi_p50_gri"),
       "satir": ("paket_kaybi_p30_satir", "paket_kaybi_p50_satir")}


def kos(kok, ad, varyant, asama, m, rc=0):
    d = kok / "runs" / f"20261208-15{len(list((kok / 'runs').glob('*'))):04d}_{varyant}_s0"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"run_id": d.name, "varyant": varyant, "seed": "0", "kuyruk": KUYRUK, "asama": asama}), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": rc, "sure_sn": 100.0, "metrics": m, "metrics_var": True}), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    return d


def degerler(paket, ayrik=0.65):
    return paket + ayrik, paket - ayrik


def sahte_kok(tmp, R_G=0.45, R_S=0.35, ref_kayma=0.0, bayt=0, esleme=0, tutma_p50g=None, e_ek=0.0, plasebo=False, denetim=1680):
    kok = Path(tmp)
    (kok / "runs").mkdir(parents=True); (kok / "queues").mkdir(); (kok / "results").mkdir()
    shutil.copy2(WS / "queues" / f"{KUYRUK}.beklenti.json", kok / "queues" / f"{KUYRUK}.beklenti.json")
    kos(kok, "bayt", "h11_bayt", 1, {"h11_ana": float(bayt), "h11_bayt_fark_toplam": bayt, "h11_hash_fark_senaryo": 0, "h11_esleme_ihlal": 0,
                                    "h11_sabit_degisti": 0, "h11_oztest_gecti": 1, "h11_n_goruntu": 420})
    p0 = {k: (REF[k]["p30"] + REF[k]["p50"]) / 2 for k in REF}
    d0 = p0["h05"] - p0["h01"]
    D_h01 = {"gri": -0.5, "satir": -1.0}
    pak = {"h01": {"gri": p0["h01"] + D_h01["gri"], "satir": p0["h01"] + D_h01["satir"]}}
    pak["h05"] = {"gri": pak["h01"]["gri"] + R_G * d0 + e_ek, "satir": pak["h01"]["satir"] + R_S * d0}
    if plasebo:
        pak["h05"] = dict(pak["h01"])
    for mo in ("h05", "h01"):
        m = {}
        for i, s in enumerate(SEN["sifir"]):
            v = REF[mo]["p30" if i == 0 else "p50"] + (ref_kayma if mo == "h05" else 0.0)
            m[f"val_map50__{s}"] = v
            m[f"h11_ref_fark__val_map50__{s}"] = v - REF[mo]["p30" if i == 0 else "p50"]
            m[f"val_tutma__{s}"] = v / REF[mo]["temiz"]
            m[f"h11_temiz_fark__{s}"] = v - REF[mo]["temiz"]
        m["h11_paket_ort__sifir"] = (m["val_map50__paket_kaybi_p30"] + m["val_map50__paket_kaybi_p50"]) / 2
        m.update({"h11_ana": m["h11_paket_ort__sifir"], "h11_ref_temiz": REF[mo]["temiz"], "h11_esleme_ihlal": 0, "h11_tp_tutarsiz": 0})
        kos(kok, "", f"h11_{mo}_ref", 2, m)
        e = {}
        for f in ("gri", "satir"):
            a30, a50 = degerler(pak[mo][f])
            e[f"val_map50__{SEN[f][0]}"], e[f"val_map50__{SEN[f][1]}"] = a30, a50
            e[f"h11_paket_ort__{f}"] = pak[mo][f]
            e[f"h11_D__{f}"] = pak[mo][f] - m["h11_paket_ort__sifir"]
            for s, v in ((SEN[f][0], a30), (SEN[f][1], a50)):
                e[f"val_tutma__{s}"] = v / REF[mo]["temiz"]
                e[f"h11_temiz_fark__{s}"] = v - REF[mo]["temiz"]
        if tutma_p50g is not None and mo == "h05":
            e["val_map50__paket_kaybi_p50_gri"] = tutma_p50g * REF[mo]["temiz"]
            e["val_tutma__paket_kaybi_p50_gri"] = tutma_p50g
        e.update({"h11_ana": (pak[mo]["gri"] + pak[mo]["satir"]) / 2, "h11_esleme_ihlal": esleme, "h11_esleme_denetlenen": denetim,
                  "h11_tp_tutarsiz": 0, "h11_ref_temiz": REF[mo]["temiz"]})
        kos(kok, "", f"h11_{mo}", 3, e)
    return kok


def kapi(kok, asama):
    r = subprocess.run([PY, str(SK / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", KUYRUK, "--asama", str(asama)],
                       capture_output=True, text=True, encoding="utf-8", env=ENV)
    return r.returncode


def ozel(kok):
    r = subprocess.run([PY, str(WS / "scripts" / "beklenti_ozel.py"), "--kok", str(kok), "--beklenti", f"queues/{KUYRUK}.beklenti.json",
                        "--kuyruklar", KUYRUK, "--asama", "3"], capture_output=True, text=True, encoding="utf-8", env=ENV)
    return r.returncode


def ozet(kok):
    c = kok / "results" / "analysis" / "h11_padding.json"
    r = subprocess.run([PY, str(WS / "scripts" / "analysis" / "h11_padding.py"), "ozet", "--kok", str(kok), "--dalga", "1",
                        "--bootstrap", "0", "--cikti", str(c)], capture_output=True, text=True, encoding="utf-8", env=ENV)
    if r.returncode:
        return "HATA: " + r.stderr[-600:]
    return json.loads(c.read_text(encoding="utf-8"))["ciftler"]["H05|H01 (birincil)"]["etiket"]


SENARYOLAR = [
    # ad, sahte_kok argümanları, beklenen (a1, a2, a3 rc kümeleri), etiket öneki, ozel rc kümesi
    ("ARA", {}, ({0, 1}, {0, 1}, {0, 1}), "ARA — n = 1, tanısal", {0, 1}),
    ("KORUNDU", {"R_G": 0.8, "R_S": 0.7}, ({0, 1}, {0, 1}, {0, 1}), "KORUNDU — n = 1, tanısal", {0, 1}),
    ("ÇÖKTÜ", {"R_G": 0.1, "R_S": 0.05}, ({0, 1}, {0, 1}, {0, 1}), "ÇÖKTÜ — n = 1, tanısal", {0, 1}),
    ("DÜZLÜK", {"R_G": 0.7, "R_S": 0.1}, ({0, 1}, {0, 1}, {0, 1}), "ARA — n = 1, tanısal (DÜZLÜK deseni)", {0, 1}),
    ("ters_yon (bilgi)", {"R_G": -0.2, "R_S": -0.3}, ({0, 1}, {0, 1}, {2}), "ÇÖKTÜ — n = 1, tanısal", {0, 1}),
    ("tavan_a", {"ref_kayma": 0.02}, ({0, 1}, {2}, {0, 1}), "KIRMIZI BAYRAK", {0, 1}),
    ("tavan_b", {"bayt": 3}, ({2}, {0, 1}, {0, 1}), "KIRMIZI BAYRAK", {0, 1}),
    ("tavan_c", {"esleme": 2}, ({0, 1}, {0, 1}, {2}), "KIRMIZI BAYRAK", {0, 1}),
    ("tavan_d", {"tutma_p50g": 0.96}, ({0, 1}, {0, 1}, {2}), "KIRMIZI BAYRAK", {0, 1}),
    ("tavan_e", {"R_G": 0.95, "e_ek": 2.5}, ({0, 1}, {0, 1}, {0, 1}), "KIRMIZI BAYRAK", {2}),
    ("plasebo", {"plasebo": True}, ({0, 1}, {0, 1}, {2}), "ÇÖKTÜ — n = 1, tanısal", {0, 1}),
    ("denetim_eksik", {"denetim": 1000}, ({0, 1}, {0, 1}, {2}), "ARA — n = 1, tanısal", {0, 1}),
]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    hepsi = True
    for ad, kw, (b1, b2, b3), et, boz in SENARYOLAR:
        with tempfile.TemporaryDirectory(prefix="h11_kuru_") as tmp:
            kok = sahte_kok(Path(tmp) / "ws", **kw)
            r = (kapi(kok, 1), kapi(kok, 2), kapi(kok, 3))
            o = ozel(kok)
            e = ozet(kok)
            ok = r[0] in b1 and r[1] in b2 and r[2] in b3 and e.startswith(et) and o in boz
            hepsi &= ok
            print(f"[{'OK ' if ok else 'XX '}] {ad:18s} kapı rc a1/a2/a3 = {r} · özel rc {o} · etiket: {e}")
    print("KURU TEST: " + ("9+3 senaryonun hepsi beklendiği gibi" if hepsi else "BEKLENMEYEN SONUÇ VAR"))
    return 0 if hepsi else 3


if __name__ == "__main__":
    sys.exit(main())
