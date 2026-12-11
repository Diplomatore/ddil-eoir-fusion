# H13 tahlili: koşum metrics.json dosyalarından bağımsız yeniden hesap (deney-tahlilci, 2026-12-09; karar dışı, CPU).
# Kullanım: PYTHONUTF8=1 env/.venv/Scripts/python.exe scripts/analysis/h13_tahlil_dogrula.py
import json, glob, os, statistics as st
WS = r"<WS>"
F = {"sifir": "", "gri": "_gri", "satir": "_satir"}
def run(model, kol, s):
    c = sorted(glob.glob(f"{WS}/runs/*_h13_{model}_{kol}_s{s}"))
    assert len(c) == 1, c
    return json.load(open(c[0] + "/metrics.json", encoding="utf-8")), os.path.basename(c[0])
def pk(m, f, p=None):
    a = m[f"val_map50__paket_kaybi_p30{F[f]}"]; b = m[f"val_map50__paket_kaybi_p50{F[f]}"]
    return {"p30": a, "p50": b, None: (a + b) / 2}[p]
res = {}
for model, kollar in (("h01", ["noop", "K0", "KR", "Kp", "K0kay"]), ("dual", ["noop", "K0"])):
    for s in (0, 1, 2):
        for k in kollar:
            m, rid = run(model, k, s)
            for f in F:
                for p in (None, "p30", "p50"):
                    res[(model, k, s, f, p)] = pk(m, f, p)
def D(model, k, s, f, p=None): return res[(model, k, s, f, p)] - res[(model, "noop", s, f, p)]
out = {}
for p in (None, "p30", "p50"):
    tag = p or "paket"
    print("=====", tag)
    for k in ["K0", "KR", "Kp", "K0kay"]:
        for f in F:
            v = [D("h01", k, s, f, p) for s in (0, 1, 2)]
            print(f"H01 Δ_{k}({f}) seeds {[round(x,2) for x in v]} ort {st.mean(v):.3f} sd {st.stdev(v):.3f}")
    d0 = st.mean(D("h01","K0",s,"sifir",p) for s in (0,1,2))
    for f in ("gri","satir"):
        df = st.mean(D("h01","K0",s,f,p) for s in (0,1,2))
        E = st.mean(res[("h01","K0",s,f,p)] - res[("h01","K0",s,"sifir",p)] for s in (0,1,2))
        Dh = st.mean(res[("h01","noop",s,f,p)] - res[("h01","noop",s,"sifir",p)] for s in (0,1,2))
        print(f"R_{f} {df/d0:.4f}  E_{f} {E:.3f}  D_{f} {Dh:.3f}")
    for f in F:
        L = [D("h01","K0",s,f,p) - D("h01","K0kay",s,f,p) for s in (0,1,2)]
        KR = [D("h01","KR",s,f,p) - D("h01","K0",s,f,p) for s in (0,1,2)]
        K0Kp = [D("h01","K0",s,f,p) - D("h01","Kp",s,f,p) for s in (0,1,2)]
        Kpkay = [D("h01","Kp",s,f,p) - D("h01","K0kay",s,f,p) for s in (0,1,2)]
        dd = [D("dual","K0",s,f,p) for s in (0,1,2)]
        Ido = [D("h01","K0",s,f,p) - D("dual","K0",s,f,p) for s in (0,1,2)]
        r = lambda x: [round(y,2) for y in x]
        print(f"[{f}] L {r(L)} {st.mean(L):.2f} | KR-K0 {r(KR)} {st.mean(KR):.2f} | K0-Kp {r(K0Kp)} {st.mean(K0Kp):.2f} | Kp-kay {r(Kpkay)} {st.mean(Kpkay):.2f} | dualΔK0 {r(dd)} {st.mean(dd):.2f} | I_do {r(Ido)} {st.mean(Ido):.2f}")
# mutlak paket tablosu
print("===== mutlak paket ort (n=3)")
for model, kollar in (("h01", ["noop", "K0", "KR", "Kp", "K0kay"]), ("dual", ["noop", "K0"])):
    for k in kollar:
        print(model, k, {f: round(st.mean(res[(model,k,s,f,None)] for s in (0,1,2)),2) for f in F},
              "sd", {f: round(st.stdev(res[(model,k,s,f,None)] for s in (0,1,2)),2) for f in F})
# betimleyici: duyarlılık, fppi, tespit, düşen modalite
print("===== betimleyici (n=3 ort; p30+p50 ort)")
keys = ["h13_duy_kayip","h13_duy_saglam","val_fppi","h13_n_tespit","h13_fp_kayip_serit","h13_fp_saglam_serit"]
for model, kollar in (("h01", ["noop", "K0", "KR", "Kp", "K0kay"]), ("dual", ["noop", "K0"])):
    for k in kollar:
        for f in F:
            row = {}
            for key in keys + ["val_map50@rgb_dustu","val_map50@ir_dustu","h13_duy_saglam@ir_dustu","h13_duy_saglam@rgb_dustu","h13_duy_kayip@ir_dustu","h13_duy_kayip@rgb_dustu","val_ap50_people","val_ap50_car"]:
                vals = []
                for s in (0,1,2):
                    m, _ = run(model, k, s)
                    for pp in ("p30","p50"):
                        if "@" in key:
                            b, alt = key.split("@"); kk = f"{b}__paket_kaybi_{pp}{F[f]}__{alt}"
                        else: kk = f"{key}__paket_kaybi_{pp}{F[f]}"
                        vals.append(m[kk])
                row[key] = round(st.mean(vals), 3)
            print(model, k, f, row)
