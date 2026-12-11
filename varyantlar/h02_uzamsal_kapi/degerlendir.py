# -*- coding: utf-8 -*-
"""H02 değerlendirme sarmalayıcısı — `scripts/rakip_degerlendir.py`'yi DEĞİŞTİRMEDEN aynı süreçte çağırır.

Neden sarmalayıcı (kartın uygulama notundaki "`--ek-modul` bayrağı" bu betikte): best.pt modeli
`varyantlar.h02_uzamsal_kapi.moduller.UzamsalKapiConcat` sınıf yoluyla pickle'lar; ortak değerlendirici bu modül içe
aktarılmadan yükleyemez. Bayrağı doğrudan `rakip_degerlendir.py`'ye eklemek, Colab'da AYNI Drive klasöründen koşan
CFT kuyruğunun (k3-cft-v2) her koşum sonunda çağırdığı dosyayı koşum ortasında değiştirmek olurdu → dosyaya hiç
dokunulmadı; `--ek-modul` burada içe aktarılır, sonra `rakip_degerlendir.main()` aynen koşar (aynı boru hattı,
aynı metrikler, aynı preds dosyaları).

Ek çıktı (mekanizma metriği, kart "Yan etkiler"): `<cikti>/kapi_ozet.json`. Kapı alt modülüne (UzamsalKapiConcat.kapi)
İLERİ KANCA (forward hook) takılır; her karede w = 2·σ(logit) haritası alınır. Paket kaybı senaryolarında kayıp dilimler
`scripts/bozulma.py`'nin KENDİ RNG dizisi ve `_serit_kaybi` fonksiyonuyla yeniden üretilir (deterministik; düşen modalite
`boz()`'un döndürdüğüyle karşılaştırılarak doğrulanır). Harita hücresi (P3'te 8×8 px) tümüyle kayıp satırlardaysa
"kayıp", tümüyle sağlam görüntü satırlarındaysa "sağlam" sayılır; letterbox dolgusu ve karışık hücreler dışarıda.
  oran(d) = ort w_d(kayıp hücreler) / ort w_d(sağlam hücreler), d = düşen modalite — kart: P3'te < 0.5 → mekanizma
  doğrulandı. Düşen modaliteye göre (rgb / ir) ayrı ve birlikte (havuzlanmış) verilir. Her senaryo × katman için
  görüntü içi ortalama w_rgb / w_ir da yazılır (karartmada beklenen: karartılan modalitenin w'si düşük).
Kancanın gecikmeye etkisi: kanca yalnız tensör referansı saklar; harita işleme, zaman ölçüm penceresinden SONRA
çağrılan `fp_say` sarmalayıcısında yapılır (gecikme_ms ve gecikme_ucuca_ms penceresine girmez).

Kullanım (rakip_kos.py --rakip yolov8_dual_kapi bunu çağırır; argümanlar rakip_degerlendir.py ile aynı):
  python varyantlar/h02_uzamsal_kapi/degerlendir.py [--ek-modul varyantlar.h02_uzamsal_kapi.moduller] \
      --rakip yolov8_dual --repo rakip/yolov11rgbt --agirlik best.pt --bolum-dir ... --cikti RUN/degerlendirme
"""
import argparse
import importlib
import json
import math
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
for p in (str(WS), str(WS / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)


def kayip_seritler(h, senaryo, goruntu_id, bozulma_seed=0):
    """Paket kaybı senaryosunda (düşen modalite, kayıp şerit indeksleri, şerit yüksekliği) — scripts/bozulma.py'nin
    KENDİ RNG dizisi ve `_serit_kaybi` fonksiyonuyla (boz() ile aynı çağrı sırası; yalnız görüntü yüksekliği h kullanılır)."""
    import numpy as np
    import bozulma as BZ
    rng = BZ._rng(bozulma_seed, senaryo, goruntu_id)
    dusen = "rgb" if rng.integers(0, 2) == 0 else "ir"
    pr = BZ.PARAM[senaryo]
    _, kayip = BZ._serit_kaybi(np.zeros((h, 1), np.uint8), pr["p"], pr["serit_yukseklik"], rng)
    return dusen, [int(s) for s in kayip], int(pr["serit_yukseklik"])


class KapiOlcer:
    """Senaryo × katman × (düşen modalite) için kayıp/sağlam hücre toplamları."""

    def __init__(self, modul_sinifi):
        self.sinif = modul_sinifi
        self.son = {}          # katman i → son ham logit (detached)
        self.bekleyen = None   # son karenin bilgisi
        self.sekil = None
        self.T = {}            # (senaryo, katman) → toplamlar

    # ---- kanca
    def kur(self, model):
        n = 0
        for m in model.modules():
            if isinstance(m, self.sinif):
                m.kapi.register_forward_hook(lambda mod, inp, out, i=m.i: self.son.__setitem__(i, out.detach()))
                n += 1
        self.katman_sayisi = n
        return n

    # ---- kare bilgisi (boz sarmalayıcısından)
    def kare(self, senaryo, h1, w1, dusen, kayip, serit):
        self.son = {}
        self.bekleyen = {"senaryo": senaryo, "h1": h1, "w1": w1, "dusen": dusen, "kayip": kayip, "serit": serit}

    def isle(self):
        b, self.bekleyen = self.bekleyen, None
        if not b or not self.son or self.sekil is None:
            return
        import numpy as np
        import torch
        sh, sw = self.sekil
        top, left = int(round((sh - b["h1"]) / 2 - 0.1)), int(round((sw - b["w1"]) / 2 - 0.1))  # LetterBox center=True
        satir_kayip = None
        if b["kayip"] is not None:
            satir_kayip = np.zeros(b["h1"], bool)
            for s in b["kayip"]:
                satir_kayip[s * b["serit"]:min(b["h1"], (s + 1) * b["serit"])] = True
        for i, logit in self.son.items():
            w = (2.0 * torch.sigmoid(logit.float()))[0].cpu().numpy()        # 2×Hm×Wm
            Hm, Wm = w.shape[1:]
            st = sh // Hm
            r0 = (np.arange(Hm) * st) - top                                   # hücre satırı → görüntü satırı başı
            c0 = (np.arange(Wm) * st) - left
            r_ic = (r0 >= 0) & (r0 + st <= b["h1"])
            c_ic = (c0 >= 0) & (c0 + st <= b["w1"])
            ic = r_ic[:, None] & c_ic[None, :]
            T = self.T.setdefault((b["senaryo"], i), {"kare": 0, "hucre": 0, "w_rgb_top": 0.0, "w_ir_top": 0.0,
                                                      "stride": int(st), "dusen": {}})
            T["kare"] += 1
            T["hucre"] += int(ic.sum())
            T["w_rgb_top"] += float(w[0][ic].sum()); T["w_ir_top"] += float(w[1][ic].sum())
            if satir_kayip is not None:
                kay = np.array([bool(r_ic[k]) and bool(satir_kayip[r0[k]:r0[k] + st].all()) for k in range(Hm)])
                sag = np.array([bool(r_ic[k]) and not bool(satir_kayip[r0[k]:r0[k] + st].any()) for k in range(Hm)])
                mk, ms = kay[:, None] & c_ic[None, :], sag[:, None] & c_ic[None, :]
                d = b["dusen"]
                D = T["dusen"].setdefault(d, {"kare": 0, "n_kayip": 0, "n_saglam": 0, "wd_kayip": 0.0, "wd_saglam": 0.0,
                                              "wk_kayip": 0.0, "wk_saglam": 0.0})
                di, ki = (0, 1) if d == "rgb" else (1, 0)                   # düşen / kalan modalite kanalı
                D["kare"] += 1; D["n_kayip"] += int(mk.sum()); D["n_saglam"] += int(ms.sum())
                D["wd_kayip"] += float(w[di][mk].sum()); D["wd_saglam"] += float(w[di][ms].sum())
                D["wk_kayip"] += float(w[ki][mk].sum()); D["wk_saglam"] += float(w[ki][ms].sum())

    def ozet(self):
        self.isle()

        def bol(a, b):
            return a / b if b else None
        out = {"tanim": "w = 2·sigmoid(kapı logiti) ∈ (0, 2); w ≡ 1 = Concat. oran = ort w_düşen(kayıp hücre) / "
                        "ort w_düşen(sağlam hücre); kart eşiği (P3 = katman 21, paket_kaybi_p50): < 0.5",
               "katman_sayisi": getattr(self, "katman_sayisi", 0), "senaryo": {}}
        for (s, i), T in sorted(self.T.items()):
            e = {"stride": T["stride"], "kare": T["kare"], "w_rgb_ort": bol(T["w_rgb_top"], T["hucre"]),
                 "w_ir_ort": bol(T["w_ir_top"], T["hucre"])}
            if T["dusen"]:
                hav = {k: sum(D[k] for D in T["dusen"].values()) for k in
                       ("kare", "n_kayip", "n_saglam", "wd_kayip", "wd_saglam", "wk_kayip", "wk_saglam")}
                for ad, D in list(T["dusen"].items()) + [("havuz", hav)]:
                    ort_dk, ort_ds = bol(D["wd_kayip"], D["n_kayip"]), bol(D["wd_saglam"], D["n_saglam"])
                    e[f"dusen_{ad}"] = {"kare": D["kare"], "n_kayip_hucre": D["n_kayip"], "n_saglam_hucre": D["n_saglam"],
                                        "w_dusen_kayip": ort_dk, "w_dusen_saglam": ort_ds,
                                        "w_kalan_kayip": bol(D["wk_kayip"], D["n_kayip"]),
                                        "w_kalan_saglam": bol(D["wk_saglam"], D["n_saglam"]),
                                        "oran": bol(ort_dk, ort_ds) if ort_dk is not None and ort_ds else None}
            out["senaryo"].setdefault(s, {})[str(i)] = e
        p = out["senaryo"].get("paket_kaybi_p50", {}).get("21", {}).get("dusen_havuz", {})
        out["mekanizma_p3_p50"] = {"oran": p.get("oran"), "esik": 0.5,
                                   "dogrulandi": (p.get("oran") is not None and math.isfinite(p["oran"]) and p["oran"] < 0.5)}
        return out


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--ek-modul", default="varyantlar.h02_uzamsal_kapi.moduller")
    ap.add_argument("--kapi-ozet-yok", action="store_true", help="kapi_ozet.json üretme (yalnız yükleme)")
    a, kalan = ap.parse_known_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ek = importlib.import_module(a.ek_modul)                     # pickle sınıf yolu (kart "Yükleme tuzağı")
    import rakip_degerlendir as RD
    cikti = None
    if "--cikti" in kalan:
        cikti = Path(kalan[kalan.index("--cikti") + 1])
    olcer = KapiOlcer(ek.UzamsalKapiConcat) if not a.kapi_ozet_yok else None
    if olcer is not None:
        orij_kur, orij_boz, orij_sekil, orij_fp = RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.fp_say

        def uyarlayici_kur(*x, **k):
            U = orij_kur(*x, **k)
            n = olcer.kur(U.model)
            print(f"[H02-degerlendir] {n} UzamsalKapiConcat bulundu; kapı haritası kancası takıldı", flush=True)
            if n == 0:
                raise SystemExit("HATA: modelde UzamsalKapiConcat yok — yanlış ağırlık?")
            return U

        def boz(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
            r2, i2, bilgi = orij_boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)
            dusen = kayip = serit = None
            if senaryo.startswith("paket_kaybi"):
                dusen, kayip, serit = kayip_seritler(rgb.shape[0], senaryo, goruntu_id, bozulma_seed)
                assert dusen == bilgi["dusen_modalite"] and len(kayip) == bilgi["kayip_serit"], (dusen, bilgi)
            olcer.kare(senaryo, rgb.shape[0], rgb.shape[1], dusen, kayip, serit)
            return r2, i2, bilgi

        def val_sekli(*x, **k):
            s = orij_sekil(*x, **k)
            olcer.sekil = s
            return s

        def fp_say(*x, **k):                                       # ana döngüde zaman penceresinden SONRA çağrılır
            olcer.isle()
            return orij_fp(*x, **k)
        RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.fp_say = uyarlayici_kur, boz, val_sekli, fp_say
    sys.argv = [sys.argv[0]] + kalan
    RD.main()
    if olcer is not None and cikti is not None:
        oz = olcer.ozet()
        oz["ek_modul"] = a.ek_modul
        (cikti / "kapi_ozet.json").write_text(json.dumps(oz, ensure_ascii=False, indent=1), encoding="utf-8")
        m = oz["mekanizma_p3_p50"]
        print(f"[H02-degerlendir] kapi_ozet.json yazıldı · P3 p50 oran = {m['oran']} (eşik < 0.5 → "
              f"{'doğrulandı' if m['dogrulandi'] else 'doğrulanmadı'})", flush=True)


if __name__ == "__main__":
    main()
