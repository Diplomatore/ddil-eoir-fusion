# -*- coding: utf-8 -*-
"""H06 duman birim testleri (kart H06.md 'Uygulama notu'): yerel H06 dumanı ↔ yerel H05 dumanı (aynı argümanlar).
 (1) başlangıç özdeşliği: kapi_ozdeslik.json eval/train bit-eşit, maks fark 0 (kapısız = H05 mimarisi)
 (2) preprocess_batch çıktısı H05 ile bayt-aynı: md_sayim.json baytları + train_batch{0,1,2}(.jpg,_ir.jpg) baytları
     (çatal bunları preprocess_batch SONRASI tensörden çizer; küresel RNG akışı da aynı olmalı) + birim_sayim örnek maskeler/u
 (3) md_sayim dört mod oranları H05 dumanıyla birebir aynı (duman n = 128; ≈ 0.075 ölçütü aşama 2/3 kapısında, 640'ta)
 (4) eğitim sürecinde `bozulma` modülü yok (birim_sayim.json bozulma_sys_modules = [])
 (5) kapı parametreleri optimizer ve EMA'da: best.pt (EMA ağırlığı) içinde son 1×1 sıfır başlangıçtan uzaklaşmış
 (6) param_sayisi = 4.491.608 (BN kaynaşık, H02 ile aynı)
Kullanım: env/.venv/Scripts/python.exe varyantlar/h06_dilim_kapi/birim_test.py --run-dir runs/<H06 duman> --h05-run-dir runs/<H05 yerel duman>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
sys.path.insert(0, str(WS))


def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--h05-run-dir", default=str(WS / "runs" / "20261208-110921_yolov8_dual_md_dilim_duman_yerel_s0"))
    ap.add_argument("--h05-duman-dir", default=str(WS / "varyantlar" / "h05_dilim_dropout" / "duman"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    r6, r5 = Path(a.run_dir), Path(a.h05_run_dir)
    d6, d5 = BURADA / "duman", Path(a.h05_duman_dir)
    S = {}
    oz = json.loads((r6 / "egitim" / "kapi_ozdeslik.json").read_text(encoding="utf-8"))["ozdeslik"]
    S["1_ozdeslik"] = bool(oz["gecti"] and oz["eval"]["maks_mutlak_fark"] == 0 and oz["train"]["maks_mutlak_fark"] == 0)
    S["2_md_sayim_bayt"] = h(r6 / "egitim" / "md_sayim.json") == h(r5 / "egitim" / "md_sayim.json") is not None
    resim = {f: (h(r6 / "egitim" / f), h(r5 / "egitim" / f)) for f in
             [f"train_batch{i}{e}.jpg" for i in range(3) for e in ("", "_ir")]}
    S["2_train_batch_bayt"] = all(x == y and x is not None for x, y in resim.values())
    b6 = json.loads((d6 / "birim_sayim.json").read_text(encoding="utf-8"))
    b5 = json.loads((d5 / "birim_sayim.json").read_text(encoding="utf-8"))
    S["2_ornek_maske_u"] = b6["ornek_maske"] == b5["ornek_maske"] and not b6["ihlal"]
    m6 = json.loads((r6 / "metrics.json").read_text(encoding="utf-8"))
    m5 = json.loads((r5 / "metrics.json").read_text(encoding="utf-8"))
    S["3_md_oranlar_h05_ile_ayni"] = all(m6[k] == m5[k] for k in m5 if k.startswith("md_"))
    S["4_bozulma_yok"] = b6.get("bozulma_sys_modules") == []
    import torch
    sys.path.insert(0, str(WS / "rakip" / "yolov11rgbt"))
    import varyantlar.h02_uzamsal_kapi.moduller as M  # noqa: F401  (pickle sınıf yolu)
    ck = torch.load(r6 / "egitim" / "weights" / "best.pt", map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float()
    kapilar = [m for m in model.modules() if isinstance(m, M.UzamsalKapiConcat)]
    son = [float(k.kapi[2].weight.abs().max()) for k in kapilar]
    S["5_kapi_egitildi_ema"] = len(kapilar) == 3 and all(x > 0 for x in son)
    S["5_kapi_son_katman_maks_abs"] = son
    S["6_param"] = m6.get("param_sayisi") == 4491608
    S["gecti"] = all(v for k, v in S.items() if isinstance(v, bool))
    S["karsilastirilan"] = {"h06": r6.name, "h05": r5.name, "train_batch_sha": {k: v[0][:12] if v[0] else None for k, v in resim.items()}}
    (d6 / "birim_test_sonuc.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(S, ensure_ascii=False, indent=1))
    return 0 if S["gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
