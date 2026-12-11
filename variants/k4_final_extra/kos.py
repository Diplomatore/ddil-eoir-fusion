# -*- coding: utf-8 -*-
"""k4-ek-son ince sarmalayıcı: tek kuyrukta iki ayrı betiğin satırları (H15 kodek H05 s1/s2 → `h15_ana`; H14 dual × T →
`h14_ana`) aynı beklenti metriğiyle sınansın diye. Alttaki betiği AYNI süreçte (runpy, __main__) argümanlarıyla AYNEN koşar;
bitince {RUN_DIR}/metrics.json'a yalnız `ek_son_ana` (= --ana anahtarının değeri) ve `ek_son_ana_kaynak` ekler.
Alttaki betiğin hiçbir anahtarı değişmez. Kullanım:
  python variants/k4_final_extra/kos.py --ana h15_ana -- scripts/analysis/h15_codec.py degerlendir --model h05_s1 ... --run-dir {RUN_DIR}
"""
import json
import os
import runpy
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]


def main():
    argv = sys.argv[1:]
    assert "--" in argv and argv[0] == "--ana", "kullanım: kos.py --ana <anahtar> -- <betik> <argümanlar>"
    ana = argv[1]
    alt = argv[argv.index("--") + 1:]
    betik = (WS / alt[0]).resolve() if not Path(alt[0]).is_absolute() else Path(alt[0])
    rd = Path(alt[alt.index("--run-dir") + 1]).resolve()
    for _p in (str(betik.parent), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS), str(WS / "variants" / "h11_padding")):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    os.chdir(WS)
    sys.argv = [str(betik)] + alt[1:]
    try:
        runpy.run_path(str(betik), run_name="__main__")
    except SystemExit as e:
        if e.code not in (None, 0):
            raise
    mp = rd / "metrics.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    assert ana in m, f"alt betik '{ana}' yazmadı → metrik yok (rc 99 beklenir)"
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    m["ek_son_ana"] = m[ana]
    m["ek_son_ana_kaynak"] = ana
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, mp)
    print(f"[k4-ek-son] ek_son_ana = {ana} = {m[ana]:.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
