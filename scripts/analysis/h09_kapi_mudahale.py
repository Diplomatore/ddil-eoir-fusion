# -*- coding: utf-8 -*-
"""H09 — çıkarım-zamanı kapı müdahalesi (kart: hypotheses/H09.md). Yeniden eğitim YOK; baselines/ ve ortak değerlendirici
(`scripts/rakip_degerlendir.py`) DEĞİŞTİRİLMEZ: değerlendirici aynı süreçte, H02 sarmalayıcısındaki gibi modül düzeyi
yamalarla (uyarlayici_kur / boz / val_sekli / fp_say / coco_degerlendir) koşar → boru hattı, metrikler, preds aynı.

Kanca: her `UzamsalKapiConcat` ÖRNEĞİNİN `forward`'u örnek düzeyinde sarılır (alt sınıf yok, ağırlık değişmez):
    w = 2·σ(kapı(cat(F_rgb, F_ir)))  →  w' = müdahale(w)  →  cat(w'_rgb ⊙ F_rgb, w'_ir ⊙ F_ir)
Koşullar (kart "Değişen tek şey (koşul başına)"):
  C0  w' = w (öğrenilmiş kapı; yerel yeniden değerlendirme, referans; kancasız modelle bit-eşit — birim testi)
  C1  w' ≡ w̄_temiz (katman × modalite sabiti; eğitim kümesinden 300 temiz görüntü, `wbar` alt komutu)
  C2  w' ≡ 1 (kapı nötr)
  C3  kâhin-kar: yalnız paket_kaybi_p30/p50; düşen modalitenin kayıp-şerit piksel maskesi (bozulma.py'nin kendi RNG'siyle
      yeniden üretilir) katman adımına ortalama-havuzla indirilir; oran ≥ 0.5 hücrelerde w'_düşen = w̄_kar (o modalite tamamen
      karartılınca kapının aynı 300 eğitim görüntüsündeki ortalaması, katman başına); diğer hücrelerde öğrenilmiş w
  C4  kâhin-0: C3 ile aynı, w'_düşen = 0
  yok kanca takılmaz (H01 s0 referansının yerel yeniden değerlendirmesi; modelde kapı olmayabilir)

Alt komutlar:
  wbar         w̄_temiz / w̄_kar (results/analysis/h09_wbar.json; anahtar = ağırlığın koşum kimliği). Değerlendirmeden ÖNCE.
  birim        kanca birim testi (C0 bit-eşit, C2 tam 1.0, C1 sabit, C3/C4 maske hizası ve yalnız maskeli hücreler)
  degerlendir  koşul × senaryolar → {RUN_DIR}/degerlendirme/eval_ozet.json + metrics.json (val_ anahtarları; test YOK)
  ozet         k4-h09 koşumlarından R_p50, G_kar, E_IR, O ve kart etiketleri → results/analysis/h09_gate_intervention.json

Aynı betik H06 best.pt'leriyle de çalışır (`--ek-modul variants.h02_spatial_gate.moduller`; kart H06 ablasyon (1)–(2)).
Kullanım: README → variants/h09_gate_intervention/README.md
"""
import argparse
import contextlib
import hashlib
import importlib
import io
import json
import math
import os
import sys
import time
import types
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

KATMANLAR = (21, 22, 23)
KOSULLAR = ("C0", "C1", "C2", "C3", "C4", "yok")
PAKET = ("paket_kaybi_p30", "paket_kaybi_p50")
H09_SENARYOLAR = ("temiz", "rgb_karartma", "ir_karartma", "paket_kaybi_p30", "paket_kaybi_p50")
REPO = WS / "baselines" / "yolov11rgbt"
VAL_DIR = WS / "data" / "m3fd" / "sahne" / "val"
TRAIN_DIR = WS / "data" / "m3fd" / "sahne" / "train"
TEST_DIR = WS / "data" / "m3fd" / "sahne" / "test"
EK_MODUL = "variants.h02_spatial_gate.moduller"
WBAR_VARSAYILAN = WS / "results" / "analysis" / "h09_wbar.json"
MASKE_ESIK = 0.5


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for parca in iter(lambda: f.read(1 << 22), b""):
            h.update(parca)
    return h.hexdigest()


def atomik_json(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def _utf8():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass


# ------------------------------------------------------------------ müdahale durumu + kanca
class Mudahale:
    """Kare durumu (boz/val_sekli sarmalayıcılarından) + koşula göre w → w' dönüşümü + uygulanan-w istatistikleri."""

    def __init__(self, kosul, wbar=None):
        assert kosul in KOSULLAR, kosul
        self.kosul = kosul
        self.wbar = wbar or {}
        self.kare = {}
        self.sekil = None
        self.maske_onbellek = {}
        self.ist = {}          # (senaryo, katman) → istatistik
        self.son_w = {}        # katman → (öğrenilmiş w, uygulanan w) — birim testi için
        self.kayit = False

    # -- kare bilgisi
    def kare_ayarla(self, senaryo, goruntu_id, h1, w1, dusen=None, kayip=None, serit=None):
        self.kare = {"senaryo": senaryo, "id": goruntu_id, "h1": h1, "w1": w1, "dusen": dusen, "kayip": kayip,
                     "serit": serit}
        self.maske_onbellek = {}

    def piksel_maske(self):
        """Letterbox'lı model girdisi koordinatında (sh × sw) kayıp-şerit piksel maskesi (float, 1 = kayıp)."""
        import numpy as np
        k = self.kare
        sh, sw = self.sekil
        top = int(round((sh - k["h1"]) / 2 - 0.1))      # çatal LetterBox(center=True)
        left = int(round((sw - k["w1"]) / 2 - 0.1))
        M = np.zeros((sh, sw), np.float32)
        for s in k["kayip"]:
            r0, r1 = s * k["serit"], min(k["h1"], (s + 1) * k["serit"])
            M[top + r0: top + r1, left: left + k["w1"]] = 1.0
        return M, top, left

    def hucre_maske(self, Hm, Wm, cihaz):
        import torch
        import torch.nn.functional as F
        anahtar = (Hm, Wm)
        if anahtar not in self.maske_onbellek:
            M, _, _ = self.piksel_maske()
            sh, sw = M.shape
            st = sh // Hm
            assert st * Hm == sh and st * Wm == sw, (M.shape, Hm, Wm)
            t = torch.from_numpy(M)[None, None]
            oran = F.avg_pool2d(t, st, st)[0, 0]
            self.maske_onbellek[anahtar] = (oran >= MASKE_ESIK).to(cihaz)
        return self.maske_onbellek[anahtar]

    # -- dönüşüm
    def degistir(self, katman, w):
        import torch
        k = self.kosul
        if k == "C0":
            w2 = w
        elif k == "C1":
            c = self.wbar[str(katman)]["temiz"]
            w2 = torch.empty_like(w)
            w2[:, 0] = float(c["rgb"]); w2[:, 1] = float(c["ir"])
        elif k == "C2":
            w2 = torch.ones_like(w)
        else:   # C3 / C4
            w2 = w
            if self.kare.get("senaryo") in PAKET and self.kare.get("kayip") is not None:
                d = self.kare["dusen"]
                di = 0 if d == "rgb" else 1
                m = self.hucre_maske(w.shape[2], w.shape[3], w.device)
                deger = float(self.wbar[str(katman)]["kar"][d]) if k == "C3" else 0.0
                w2 = w.clone()
                w2[:, di][:, m] = deger
                self._say(katman, "degisen_hucre", int(m.sum()) * w.shape[0])
        self._istat(katman, w2)
        if self.kayit:
            self.son_w[katman] = (w.detach().clone(), w2.detach().clone())
        return w2

    def _say(self, katman, ad, n):
        T = self.ist.setdefault((self.kare.get("senaryo"), katman), {})
        T[ad] = T.get(ad, 0) + n

    def _istat(self, katman, w2):
        T = self.ist.setdefault((self.kare.get("senaryo"), katman), {})
        T["kare"] = T.get("kare", 0) + 1
        T["hucre"] = T.get("hucre", 0) + int(w2[:, 0].numel())
        T["w_rgb_top"] = T.get("w_rgb_top", 0.0) + float(w2[:, 0].sum())
        T["w_ir_top"] = T.get("w_ir_top", 0.0) + float(w2[:, 1].sum())
        T["w_min"] = min(T.get("w_min", math.inf), float(w2.min()))
        T["w_max"] = max(T.get("w_max", -math.inf), float(w2.max()))

    def ozet(self):
        out = {}
        for (s, i), T in sorted(self.ist.items(), key=lambda x: (str(x[0][0]), x[0][1])):
            n = max(1, T.get("hucre", 0))
            out.setdefault(str(s), {})[str(i)] = {
                "kare": T.get("kare", 0), "w_rgb_ort_uygulanan": T.get("w_rgb_top", 0.0) / n,
                "w_ir_ort_uygulanan": T.get("w_ir_top", 0.0) / n, "w_min": T.get("w_min"), "w_max": T.get("w_max"),
                "degisen_hucre": T.get("degisen_hucre", 0), "degisen_hucre_orani": T.get("degisen_hucre", 0) / n}
        return out


def kanca_tak(model, sinif, mud):
    """Her UzamsalKapiConcat örneğinin forward'unu örnek düzeyinde sarar. Dönüş: sarılan katman indeksleri."""
    import torch
    takilan = []
    for m in model.modules():
        if isinstance(m, sinif):
            def ileri(self_m, x, _mud=mud):
                f_rgb, f_ir = x
                w = self_m.agirlik(self_m.kapi(torch.cat((f_rgb, f_ir), 1)))
                w = _mud.degistir(self_m.i, w)
                return torch.cat((w[:, 0:1] * f_rgb, w[:, 1:2] * f_ir), 1)
            m.forward = types.MethodType(ileri, m)
            takilan.append(int(m.i))
    return sorted(takilan)


def kanca_sok(model, sinif):
    for m in model.modules():
        if isinstance(m, sinif) and "forward" in m.__dict__:
            del m.forward


# ------------------------------------------------------------------ ortak yardımcılar
def model_kur(agirlik, ek_modul, cihaz):
    ek = importlib.import_module(ek_modul)
    import rakip_degerlendir as RD
    U = RD.uyarlayici_kur("yolov8_dual", str(REPO), str(agirlik), cihaz)
    return U, ek, RD


def kimlikler(bolum_dir):
    c = json.loads((Path(bolum_dir) / "coco.json").read_text(encoding="utf-8"))
    return {int(g["id"]) for g in c["images"]}, {Path(g["file_name"]).stem for g in c["images"]}, c["images"]


def egitim_ornegi(n, tohum):
    """Eğitim kümesinden (sahne/train) tohumlu n görüntü; val/test kimlikleriyle kesişim boş (assert, kart (d))."""
    import numpy as np
    _, _, ims = kimlikler(TRAIN_DIR)
    ims = sorted(ims, key=lambda g: g["id"])
    sec = np.random.default_rng(tohum).choice(len(ims), size=n, replace=False)
    sec = [ims[int(i)] for i in sorted(sec)]
    vid, vad, _ = kimlikler(VAL_DIR)
    tid, tad, _ = kimlikler(TEST_DIR)
    sid = {int(g["id"]) for g in sec}
    sad = {Path(g["file_name"]).stem for g in sec}
    kes = {"val_id": len(sid & vid), "val_ad": len(sad & vad), "test_id": len(sid & tid), "test_ad": len(sad & tad)}
    assert all(v == 0 for v in kes.values()), f"KIRMIZI BAYRAK (d): w̄ örneğinde val/test kimliği var: {kes}"
    return sec, kes


def goruntu_oku(bolum, g):
    import cv2
    rgb0 = cv2.imread(str(Path(bolum) / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
    ir0 = cv2.imread(str(Path(bolum) / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
    assert rgb0 is not None and ir0 is not None, g["file_name"]
    return rgb0, ir0


def ic_hucre(sh, sw, h1, w1, Hm, Wm):
    """Letterbox dolgusu dışındaki hücreler (H02 KapiOlcer ile aynı tanım)."""
    import numpy as np
    top, left = int(round((sh - h1) / 2 - 0.1)), int(round((sw - w1) / 2 - 0.1))
    st = sh // Hm
    r0 = np.arange(Hm) * st - top
    c0 = np.arange(Wm) * st - left
    return ((r0 >= 0) & (r0 + st <= h1))[:, None] & ((c0 >= 0) & (c0 + st <= w1))[None, :]


# ------------------------------------------------------------------ wbar
def cmd_wbar(a):
    import numpy as np
    import torch
    from bozulma import boz
    t0 = time.time()
    U, ek, RD = model_kur(a.agirlik, a.ek_modul, a.cihaz)
    sec, kes = egitim_ornegi(a.n, a.ornek_seed)
    son = {}
    kapilar = [m for m in U.model.modules() if isinstance(m, ek.UzamsalKapiConcat)]
    assert sorted(int(m.i) for m in kapilar) == list(KATMANLAR), [m.i for m in kapilar]
    for m in kapilar:
        m.kapi.register_forward_hook(lambda mod, inp, out, i=int(m.i): son.__setitem__(i, out.detach()))
    T = {(s, i): {"rgb": 0.0, "ir": 0.0, "n": 0} for s in ("temiz", "rgb_karartma", "ir_karartma") for i in KATMANLAR}
    for g in sec:
        rgb0, ir0 = goruntu_oku(TRAIN_DIR, g)
        h0, w0 = rgb0.shape[:2]
        rgb1, ir1 = U.boyutla(rgb0, ir0, a.imgsz)
        h1, w1 = rgb1.shape[:2]
        sekil = RD.val_sekli(h0, w0, a.imgsz, U.stride)
        for s in ("temiz", "rgb_karartma", "ir_karartma"):
            r2, i2, _ = boz(rgb1, ir1, s, g["id"], 0)
            x, _ = U.girdi(r2, i2, sekil)
            son.clear()
            with torch.no_grad():
                U.model(x)
            for i in KATMANLAR:
                w = (2.0 * torch.sigmoid(son[i].float()))[0].cpu().numpy()
                ic = ic_hucre(sekil[0], sekil[1], h1, w1, w.shape[1], w.shape[2])
                T[(s, i)]["rgb"] += float(w[0][ic].sum()); T[(s, i)]["ir"] += float(w[1][ic].sum())
                T[(s, i)]["n"] += int(ic.sum())
    kat = {}
    for i in KATMANLAR:
        f = lambda s, d: T[(s, i)][d] / T[(s, i)]["n"]   # noqa: E731
        kat[str(i)] = {"temiz": {"rgb": f("temiz", "rgb"), "ir": f("temiz", "ir")},
                       "kar": {"rgb": f("rgb_karartma", "rgb"), "ir": f("ir_karartma", "ir")},
                       "kar_kalan": {"rgb": f("ir_karartma", "rgb"), "ir": f("rgb_karartma", "ir")},
                       "hucre_n": {s: T[(s, i)]["n"] for s in ("temiz", "rgb_karartma", "ir_karartma")}}
    kayit = {"agirlik": str(Path(a.agirlik).resolve().relative_to(WS)) if str(Path(a.agirlik).resolve()).startswith(str(WS)) else str(a.agirlik),
             "agirlik_sha256": sha256(a.agirlik), "ek_modul": a.ek_modul, "n": a.n, "ornek_seed": a.ornek_seed,
             "ornek_kume": "data/m3fd/sahne/train (coco.json, id sıralı; numpy default_rng(ornek_seed).choice, yerine koymasız)",
             "ornek_ids_sha256": hashlib.sha256(",".join(str(g["id"]) for g in sec).encode()).hexdigest(),
             "ornek_ilk10": [g["file_name"] for g in sec[:10]], "kesisim": kes, "imgsz": a.imgsz,
             "tanim": "w = 2·σ(kapı logiti), letterbox dolgusu dışındaki hücrelerin ortalaması (H02 KapiOlcer ile aynı hücre tanımı). "
                      "temiz: senaryo 'temiz'; kar[d]: d modalitesi bozulma.py ile TAMAMEN karartılınca w_d; kar_kalan: aynı karelerde öbür modalitenin w'si",
             "katman": kat, "cihaz": U.torch.cuda.get_device_name(U.cihaz) if U.cihaz.type == "cuda" else "cpu",
             "zaman": simdi(), "sure_sn": round(time.time() - t0, 1)}
    cikti = Path(a.cikti)
    hepsi = json.loads(cikti.read_text(encoding="utf-8")) if cikti.exists() else {}
    if a.anahtar in hepsi and not a.zorla:
        eski = hepsi[a.anahtar]
        assert eski["agirlik_sha256"] == kayit["agirlik_sha256"], "aynı anahtar, farklı ağırlık — DUR"
        raise SystemExit(f"{cikti} içinde '{a.anahtar}' zaten var (üzerine yazılmaz; --zorla)")
    hepsi[a.anahtar] = kayit
    atomik_json(cikti, hepsi)
    print(json.dumps(kat, indent=1))
    if a.run_dir:
        m = {"val_wbar_n": a.n, "wbar_kesisim_toplam": sum(kes.values()), "egitim_sure_sn": 0.0,
             "param_sayisi": U.param, "cihaz": kayit["cihaz"], "degerlendirme_sure_sn": kayit["sure_sn"], "alt_grup": {}}
        for i in KATMANLAR:
            for tur in ("temiz", "kar"):
                for d in ("rgb", "ir"):
                    m[f"wbar_{tur}_{d}_k{i}"] = kat[str(i)][tur][d]
        atomik_json(Path(a.run_dir) / "metrics.json", m)
    print(f"[h09-wbar] yazıldı: {cikti} [{a.anahtar}] · {a.n} görüntü · kesişim {kes} · {time.time() - t0:.0f} s")


def wbar_oku(yol, anahtar, agirlik=None):
    hepsi = json.loads(Path(yol).read_text(encoding="utf-8"))
    assert anahtar in hepsi, f"{yol}: '{anahtar}' yok ({list(hepsi)})"
    W = hepsi[anahtar]
    if agirlik is not None:
        assert W["agirlik_sha256"] == sha256(agirlik), "w̄ başka bir ağırlıktan hesaplanmış — DUR"
    assert all(v == 0 for v in W["kesisim"].values()), W["kesisim"]
    return W


# ------------------------------------------------------------------ birim testi
def cmd_birim(a):
    import numpy as np
    import torch
    from bozulma import boz
    from variants.h02_spatial_gate.degerlendir import kayip_seritler
    t0 = time.time()
    W = wbar_oku(a.wbar, a.anahtar, a.agirlik)
    sonuc = {}
    cihazlar = [a.cihaz] + (["cpu"] if a.cihaz != "cpu" else [])
    U, ek, RD = model_kur(a.agirlik, a.ek_modul, a.cihaz)
    sec, _ = egitim_ornegi(3, 12345)     # birim testi girdisi: eğitim görüntüleri (val'e bakılmaz)

    def girdi(g, s, cihaz):
        rgb0, ir0 = goruntu_oku(TRAIN_DIR, g)
        h0, w0 = rgb0.shape[:2]
        rgb1, ir1 = U.boyutla(rgb0, ir0, a.imgsz)
        r2, i2, bilgi = boz(rgb1, ir1, s, g["id"], 0)
        sekil = RD.val_sekli(h0, w0, a.imgsz, U.stride)
        x, _ = U.girdi(r2, i2, sekil)
        return x.to(cihaz), rgb1.shape[:2], sekil, bilgi, (r2, i2)

    def cikti_listesi(y):
        if isinstance(y, torch.Tensor):
            return [y]
        return [t for v in y for t in cikti_listesi(v)] if isinstance(y, (list, tuple)) else []

    # (1) C0 kancası ↔ kancasız: bit-eşit (cihaz + CPU)
    for cihaz in cihazlar:
        model = U.model.to(cihaz)
        esit = []
        for g in sec:
            for s in ("temiz", "ir_karartma", "paket_kaybi_p50"):
                x = girdi(g, s, cihaz)[0]
                with torch.no_grad():
                    y0 = cikti_listesi(model(x))
                mud = Mudahale("C0", W["katman"])
                mud.kare_ayarla(s, g["id"], 0, 0)
                tak = kanca_tak(model, ek.UzamsalKapiConcat, mud)
                with torch.no_grad():
                    y1 = cikti_listesi(model(x))
                kanca_sok(model, ek.UzamsalKapiConcat)
                esit.append(len(y0) == len(y1) and all(torch.equal(p, q) for p, q in zip(y0, y1)))
        sonuc[f"c0_bit_esit_{cihaz.split(':')[0]}"] = all(esit)
        sonuc["takilan_katmanlar"] = tak
    model = U.model.to(a.cihaz)

    # (2) C2 tam 1.0 her konumda · (3) C1 sabit = w̄_temiz
    for kosul in ("C2", "C1"):
        mud = Mudahale(kosul, W["katman"]); mud.kayit = True
        kanca_tak(model, ek.UzamsalKapiConcat, mud)
        ok = []
        for g in sec:
            for s in ("temiz", "rgb_karartma", "paket_kaybi_p30"):
                x, (h1, w1), sekil, _, _ = girdi(g, s, a.cihaz)
                mud.kare_ayarla(s, g["id"], h1, w1); mud.sekil = sekil
                with torch.no_grad():
                    model(x)
                for i, (_, w2) in mud.son_w.items():
                    if kosul == "C2":
                        ok.append(bool((w2 == 1.0).all()))
                    else:
                        c = W["katman"][str(i)]["temiz"]
                        ok.append(bool((w2[:, 0] == torch.tensor(float(c["rgb"]))).all()
                                       and (w2[:, 1] == torch.tensor(float(c["ir"]))).all()))
        kanca_sok(model, ek.UzamsalKapiConcat)
        sonuc[f"{kosul.lower()}_dogru"] = all(ok) and len(ok) == 3 * 3 * len(KATMANLAR)

    # (4) C3/C4 maske hizası: kayıp pikseller girdide gerçekten 0; değişen hücreler yalnız maskeli, değer w̄_kar / 0
    hiza, hucre_ok, oran = [], [], []
    for kosul in ("C3", "C4"):
        mud = Mudahale(kosul, W["katman"]); mud.kayit = True
        kanca_tak(model, ek.UzamsalKapiConcat, mud)
        for g in sec:
            for s in PAKET:
                x, (h1, w1), sekil, bilgi, _ = girdi(g, s, a.cihaz)
                dusen, kayip, serit = kayip_seritler(h1, s, g["id"], 0)
                assert dusen == bilgi["dusen_modalite"] and len(kayip) == bilgi["kayip_serit"]
                mud.kare_ayarla(s, g["id"], h1, w1, dusen, kayip, serit); mud.sekil = sekil
                M, top, left = mud.piksel_maske()
                kan = slice(0, 3) if dusen == "rgb" else slice(3, 4)
                xm = x[0, kan].cpu().numpy()
                hiza.append(bool((xm[:, M > 0] == 0).all()))
                with torch.no_grad():
                    model(x)
                di = 0 if dusen == "rgb" else 1
                for i, (w, w2) in mud.son_w.items():
                    m = mud.hucre_maske(w.shape[2], w.shape[3], w.device)
                    deger = float(W["katman"][str(i)]["kar"][dusen]) if kosul == "C3" else 0.0
                    kalan = 1 - di
                    ok = (torch.equal(w2[:, kalan], w[:, kalan]) and torch.equal(w2[:, di][:, ~m], w[:, di][:, ~m])
                          and bool((w2[:, di][:, m] == torch.tensor(deger)).all()) and int(m.sum()) > 0)
                    hucre_ok.append(bool(ok))
                    oran.append(float(m.float().mean()))
        kanca_sok(model, ek.UzamsalKapiConcat)
    sonuc["c3c4_maske_hizali"] = all(hiza)
    sonuc["c3c4_yalniz_maskeli_hucre"] = all(hucre_ok)
    sonuc["c3c4_maskeli_hucre_orani_ort"] = float(np.mean(oran))
    gecti = all(v for k, v in sonuc.items() if isinstance(v, bool)) and sonuc["takilan_katmanlar"] == list(KATMANLAR)
    sonuc["gecti"] = gecti
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))
    if a.run_dir:
        atomik_json(Path(a.run_dir) / "birim_test.json", sonuc)
        m = {"birim_gecti": int(gecti), "c0_bit_esit": int(all(v for k, v in sonuc.items() if k.startswith("c0_bit_esit"))),
             "c2_tam_bir": int(sonuc["c2_dogru"]), "c1_sabit": int(sonuc["c1_dogru"]),
             "c3c4_maske_hizali": int(sonuc["c3c4_maske_hizali"]), "c3c4_yalniz_maskeli": int(sonuc["c3c4_yalniz_maskeli_hucre"]),
             "kanca_katman_sayisi": len(sonuc["takilan_katmanlar"]), "egitim_sure_sn": 0.0, "param_sayisi": U.param,
             "cihaz": U.torch.cuda.get_device_name(0) if a.cihaz.startswith("cuda") else "cpu", "alt_grup": {}}
        atomik_json(Path(a.run_dir) / "metrics.json", m)
    if not gecti:
        raise SystemExit("H09 KANCA BİRİM TESTİ GEÇMEDİ → DUR, İNCELE (kart geçerlilik kapısı 1)")


# ------------------------------------------------------------------ değerlendirme
def coco_alt(coco_gt, sonuclar, img_ids):
    from pycocotools.cocoeval import COCOeval
    sec = [d for d in sonuclar if d["image_id"] in img_ids]
    if not sec or not img_ids:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco_gt.loadRes(sec)
        e = COCOeval(coco_gt, dt, "bbox")
        e.params.imgIds = sorted(img_ids)
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[1] * 100)


def cmd_degerlendir(a):
    t0 = time.time()
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    senaryolar = H09_SENARYOLAR if a.senaryolar == "h09" else tuple(a.senaryolar.split(","))
    if a.kosul in ("C3", "C4"):
        assert set(senaryolar) <= set(PAKET), f"{a.kosul} yalnız {PAKET} (kart)"
    W = wbar_oku(a.wbar, a.anahtar, a.agirlik) if a.kosul in ("C1", "C3", "C4") else None
    ek = importlib.import_module(a.ek_modul)
    import rakip_degerlendir as RD
    from variants.h02_spatial_gate.degerlendir import KapiOlcer, kayip_seritler
    mud = Mudahale(a.kosul, W["katman"] if W else None)
    olcer = KapiOlcer(ek.UzamsalKapiConcat) if a.kosul == "C0" else None
    dusen_kayit = {}          # senaryo → {id: düşen}
    alt_map = {}              # senaryo → {rgb_dustu, ir_dustu}
    durum = {"senaryo": None, "takilan": None}
    orij_kur, orij_boz, orij_sekil, orij_fp, orij_coco = RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir

    def uyarlayici_kur(*x, **k):
        U = orij_kur(*x, **k)
        if a.kosul != "yok":
            durum["takilan"] = kanca_tak(U.model, ek.UzamsalKapiConcat, mud)
            assert durum["takilan"] == list(KATMANLAR), f"kanca katmanları {durum['takilan']} ≠ {KATMANLAR}"
            if olcer is not None:
                olcer.kur(U.model)
        print(f"[h09] koşul {a.kosul} · kanca {durum['takilan']}", flush=True)
        return U

    def boz(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
        r2, i2, bilgi = orij_boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)
        durum["senaryo"] = senaryo
        dusen = kayip = serit = None
        if senaryo in PAKET:
            dusen, kayip, serit = kayip_seritler(rgb.shape[0], senaryo, goruntu_id, bozulma_seed)
            assert dusen == bilgi["dusen_modalite"] and len(kayip) == bilgi["kayip_serit"], (dusen, bilgi)
            dusen_kayit.setdefault(senaryo, {})[int(goruntu_id)] = dusen
        mud.kare_ayarla(senaryo, goruntu_id, rgb.shape[0], rgb.shape[1], dusen, kayip, serit)
        if olcer is not None:
            olcer.kare(senaryo, rgb.shape[0], rgb.shape[1], dusen, kayip, serit)
        return r2, i2, bilgi

    def val_sekli(*x, **k):
        s = orij_sekil(*x, **k)
        mud.sekil = s
        if olcer is not None:
            olcer.sekil = s
        return s

    def fp_say(*x, **k):
        if olcer is not None:
            olcer.isle()
        return orij_fp(*x, **k)

    def coco_degerlendir(coco_gt, sonuclar):
        r = orij_coco(coco_gt, sonuclar)
        s = durum["senaryo"]
        if s in dusen_kayit:
            D = dusen_kayit[s]
            alt_map[s] = {f"{d}_dustu": coco_alt(coco_gt, sonuclar, {i for i, v in D.items() if v == d})
                          for d in ("rgb", "ir")}
            alt_map[s].update({f"n_{d}_dustu": sum(1 for v in D.values() if v == d) for d in ("rgb", "ir")})
        return r

    RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir = \
        uyarlayici_kur, boz, val_sekli, fp_say, coco_degerlendir
    eval_dir = run_dir / "degerlendirme"
    sys.argv = ["rakip_degerlendir.py", "--rakip", "yolov8_dual", "--repo", str(REPO), "--agirlik", str(a.agirlik),
                "--bolum-dir", str(a.bolum_dir), "--imgsz", str(a.imgsz), "--senaryolar", ",".join(senaryolar),
                "--bozulma-seed", "0", "--cihaz", a.cihaz, "--cikti", str(eval_dir), "--ilerleme", str(run_dir / "progress.json")]
    RD.main()
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))
    S = E["senaryo"]
    m = {}
    for s in senaryolar:
        e = S[s]
        on = "val_map50" if s == "temiz" else f"val_map50__{s}"
        m[on] = e["map50"]
        m[on.replace("map50", "map5095")] = e["map5095"]
        m["val_fppi" if s == "temiz" else f"val_fppi__{s}"] = e["fppi"]
        for c in ("People", "Car"):
            v = e["ap50_sinif"].get(c)
            if v is not None and math.isfinite(v):
                m[f"val_ap50_{c.lower()}" + ("" if s == "temiz" else f"__{s}")] = v
        if s in alt_map:
            for d in ("rgb", "ir"):
                m[f"val_map50__{s}__{d}_dustu"] = alt_map[s][f"{d}_dustu"]
                m[f"n__{s}__{d}_dustu"] = alt_map[s][f"n_{d}_dustu"]
    if "temiz" in S:
        for s in senaryolar:
            if s != "temiz" and S["temiz"]["map50"] > 0:
                m[f"val_tutma__{s}"] = S[s]["map50"] / S["temiz"]["map50"]
    if all(s in S for s in ("rgb_karartma", "ir_karartma")):
        m["val_map50_karartma_ort"] = (S["rgb_karartma"]["map50"] + S["ir_karartma"]["map50"]) / 2
    if all(s in S for s in PAKET):
        m["val_map50_paket_ort"] = (S[PAKET[0]]["map50"] + S[PAKET[1]]["map50"]) / 2
    # müdahale özeti (uygulanan w)
    MO = mud.ozet() if a.kosul != "yok" else {}
    for s, d in MO.items():
        for i, e in d.items():
            m[f"h09_w_min__{s}__k{i}"] = e["w_min"]; m[f"h09_w_max__{s}__k{i}"] = e["w_max"]
            if a.kosul in ("C3", "C4"):
                m[f"h09_degisen_hucre_orani__{s}__k{i}"] = e["degisen_hucre_orani"]
    if olcer is not None:
        oz = olcer.ozet(); oz["ek_modul"] = a.ek_modul
        atomik_json(eval_dir / "kapi_ozet.json", oz)
        for s in PAKET:
            for i in KATMANLAR:
                o = oz["senaryo"].get(s, {}).get(str(i), {}).get("dusen_havuz", {}).get("oran")
                if o is not None:
                    m[f"val_kapi_orani_k{i}__{s}"] = o
    # tavan (a): C0 (yerel) ↔ Colab metrics.json
    if a.karsilastir_metrics and Path(a.karsilastir_metrics).exists():
        R = json.loads(Path(a.karsilastir_metrics).read_text(encoding="utf-8"))
        for k in ("val_map50", "val_map50__rgb_karartma", "val_map50__ir_karartma", "val_map50__paket_kaybi_p30",
                  "val_map50__paket_kaybi_p50"):
            if k in m and k in R:
                m[f"h09_colab_fark__{k}"] = m[k] - R[k]
    m.update({"egitim_sure_sn": 0.0, "param_sayisi": E["param_sayisi"], "degerlendirme_sure_sn": E["degerlendirme_sure_sn"],
              "cihaz": E["cihaz"], "h09_kosul": a.kosul, "h09_kanca_katman_sayisi": len(durum["takilan"] or [])})
    if "gecikme_ms" in E:
        m["gecikme_ms"] = E["gecikme_ms"]
    ana = S.get("temiz") or S[senaryolar[0]]
    m["alt_grup"] = {f"ap50_{c}": v for c, v in ana["ap50_sinif"].items() if v is not None and math.isfinite(v)}
    m = {k: v for k, v in m.items() if not (isinstance(v, float) and not math.isfinite(v))}
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    atomik_json(run_dir / "h09_ayar.json", {"kosul": a.kosul, "agirlik": str(a.agirlik), "agirlik_sha256": sha256(a.agirlik),
                                           "wbar": str(a.wbar) if W else None, "wbar_anahtar": a.anahtar if W else None,
                                           "ek_modul": a.ek_modul, "senaryolar": list(senaryolar), "bolum_dir": str(a.bolum_dir),
                                           "maske_esik": MASKE_ESIK, "mudahale_ozet": MO, "dusen_alt": alt_map,
                                           "zaman": simdi(), "sure_sn": round(time.time() - t0, 1)})
    atomik_json(run_dir / "metrics.json", m)
    print(f"[h09] {a.kosul} metrics.json yazıldı · " + " ".join(f"{s}={S[s]['map50']:.2f}" for s in senaryolar), flush=True)


# ------------------------------------------------------------------ özet (etiketler; tahlil girdisi)
def kosum_bul(kok, varyant, seed):
    """runs/ içinde (varyant, seed) için son rc=0 koşum."""
    en = None
    for d in sorted((kok / "runs").glob(f"*_{varyant}_s{seed}")):
        dn = d / ".done"
        if dn.exists() and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0 and (d / "metrics.json").exists():
            en = d
    return en


def cmd_ozet(a):
    import numpy as np
    kok = Path(a.kok).resolve()
    seedler = [int(s) for s in a.seedler.split(",")]
    onek = a.onek
    satir, eksik = {}, []
    for s in seedler:
        S = {}
        for k in ("C0", "C1", "C2", "C3", "C4"):
            d = kosum_bul(kok, f"{onek}_{k}", s)
            if d is None:
                eksik.append(f"{onek}_{k}_s{s}"); continue
            S[k] = {"run": d.name, "m": json.loads((d / "metrics.json").read_text(encoding="utf-8"))}
        d = kosum_bul(kok, a.h01_varyant, s)
        if d is not None:
            S["H01_yerel"] = {"run": d.name, "m": json.loads((d / "metrics.json").read_text(encoding="utf-8"))}
        h01c = a.h01_colab.split(",")[seedler.index(s)] if a.h01_colab else None
        if h01c and (kok / "runs" / h01c / "metrics.json").exists():
            S["H01_colab"] = {"run": h01c, "m": json.loads((kok / "runs" / h01c / "metrics.json").read_text(encoding="utf-8"))}
        satir[s] = S
    if eksik:
        print("EKSİK koşum(lar):", eksik)

    def g(S, k, anahtar):
        return S.get(k, {}).get("m", {}).get(anahtar)

    P50, IRK, RGBK, TEM = "val_map50__paket_kaybi_p50", "val_map50__ir_karartma", "val_map50__rgb_karartma", "val_map50"
    per = {}
    for s, S in satir.items():
        h01 = "H01_yerel" if "H01_yerel" in S else "H01_colab"
        e = {"h01_kaynak": h01}
        try:
            c0p, c1p, hp = g(S, "C0", P50), g(S, "C1", P50), g(S, h01, P50)
            e["R_p50"] = (c1p - c0p) / (hp - c0p)
            e["R_pay"], e["R_payda"] = c1p - c0p, hp - c0p
            kar = lambda k: (g(S, k, RGBK) + g(S, k, IRK)) / 2   # noqa: E731
            e["G_kar"] = kar("C0") - kar("C1")
            e["E_IR"] = g(S, "C1", IRK) - g(S, h01, IRK)
            e["O"] = g(S, "C3", P50) - c0p
            e["p50"] = {k: g(S, k, P50) for k in ("C0", "C1", "C2", "C3", "C4", h01)}
            e["ikincil_C2"] = {"G_kar": kar("C0") - kar("C2"), "temiz_fark": g(S, "C2", TEM) - g(S, "C0", TEM),
                               "R_p50": (g(S, "C2", P50) - c0p) / (hp - c0p)}
            e["ikincil_C4"] = {"O": g(S, "C4", P50) - c0p}
            e["fppi"] = {k: {"temiz": g(S, k, "val_fppi"), "p50": g(S, k, "val_fppi__paket_kaybi_p50")} for k in ("C0", "C1", "C2", h01)}
            e["p50_dusen"] = {k: {d: g(S, k, f"{P50}__{d}_dustu") for d in ("rgb", "ir")} for k in ("C0", "C1", "C2", "C3", "C4", h01)}
            # tavanlar
            t = {}
            c0col = [v for kk, v in S["C0"]["m"].items() if kk.startswith("h09_colab_fark__")]
            fa = {kk: S["C0"]["m"].get(f"h09_colab_fark__{kk}") for kk in (TEM, P50)}
            t["a"] = any(v is None or abs(v) > 0.05 for v in fa.values())
            t["a_fark"] = fa
            tm = g(S, "C0", TEM)
            t["b"] = g(S, "C3", P50) > 31.0 or (tm and g(S, "C3", P50) / tm > 0.95)
            t["c"] = (g(S, "C1", TEM) - tm > 1.0) and any(
                (g(S, "C1", k) or -1e9) - (g(S, "C0", k) or 0) > 3.0 for k in (TEM, RGBK, IRK, "val_map50__paket_kaybi_p30", P50))
            e["tavan"] = t
            e["c0_colab_fark_hepsi"] = c0col
        except (TypeError, KeyError, ZeroDivisionError) as ex:
            e["hata"] = repr(ex)
        per[s] = e
    tamam = [s for s in per if "hata" not in per[s]]
    n = len(tamam)
    ort = lambda k: float(np.mean([per[s][k] for s in tamam])) if tamam else None   # noqa: E731
    std = lambda k: float(np.std([per[s][k] for s in tamam], ddof=1)) if n > 1 else None   # noqa: E731
    ozet = {k: {"ort": ort(k), "std": std(k), "n": n} for k in ("G_kar", "E_IR", "O")}
    R_oran = (float(np.mean([per[s]["R_pay"] for s in tamam])) / float(np.mean([per[s]["R_payda"] for s in tamam]))) if tamam else None
    ozet["R_p50"] = {"ortalamalarin_orani": R_oran, "oranlarin_ortalamasi": ort("R_p50"), "std_oran": std("R_p50"), "n": n,
                     "etikette_kullanilan": "ortalamalarin_orani"}
    W = json.loads(Path(a.wbar).read_text(encoding="utf-8")) if Path(a.wbar).exists() else {}
    kes = sum(sum(v.get("kesisim", {}).values()) for v in W.values())
    bayrak = {"a": any(per[s]["tavan"]["a"] for s in tamam), "b": any(per[s]["tavan"]["b"] for s in tamam),
              "c": any(per[s]["tavan"]["c"] for s in tamam), "d": kes > 0}
    etiket, kahin = None, None
    if tamam and not any(bayrak.values()):
        G, R, E_, O = ozet["G_kar"]["ort"], R_oran, ozet["E_IR"]["ort"], ozet["O"]["ort"]
        ky = G >= 3.0 and R < 0.5 and E_ <= -3.0 and (n < 3 or all(per[s]["G_kar"] > 0 for s in tamam))
        az = R >= 0.5 and (n < 3 or all(per[s]["p50"]["C1"] > per[s]["p50"]["C0"] for s in tamam))
        etiket = "İKİSİ BİRDEN" if ky and az else "KY" if ky else "AZ" if az else \
            "HİÇBİRİ" if (G < 3.0 and R < 0.5) else "ETİKETSİZ (kartın hiçbir tanımına girmiyor)"
        c3 = float(np.mean([per[s]["p50"]["C3"] for s in tamam]))
        h1 = float(np.mean([per[s]["p50"][per[s]["h01_kaynak"]] for s in tamam]))
        kahin = ["KAPI YOLU KAPASİTELİ"] if c3 >= h1 else []
        if O < 1.0:
            kahin.append("YETERSİZ")
        kahin = kahin or ["ARA (O ≥ 1.0, p50(C3) < p50(H01))"]
        if n < 3:
            etiket += " — n = %d, tanısal" % n
    elif tamam:
        etiket = "KIRMIZI BAYRAK — etiket yok, İNCELE: " + ",".join(k for k, v in bayrak.items() if v)
    cikti = {"kart": "hypotheses/H09.md", "zaman": simdi(), "seedler": seedler, "eksik": eksik,
             "kosumlar": {s: {k: v["run"] for k, v in S.items()} for s, S in satir.items()},
             "seed_basi": per, "ozet": ozet, "tavan_bayraklari": bayrak, "wbar_kesisim_toplam": kes,
             "etiket": etiket, "kahin_etiketi": kahin,
             "not": "Etiket betikle hesaplanır (kart 'Karar kuralı'); karar ve yorum deney-tahlilci'nindir."}
    atomik_json(Path(a.cikti), cikti)
    print(json.dumps({"ozet": ozet, "tavan": bayrak, "etiket": etiket, "kahin": kahin}, ensure_ascii=False, indent=1))
    print(f"yazıldı: {a.cikti}")


def main():
    _utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)

    def ortak(p, wbar=True):
        p.add_argument("--agirlik", required=True)
        p.add_argument("--ek-modul", default=EK_MODUL)
        p.add_argument("--cihaz", default="cuda:0")
        p.add_argument("--imgsz", type=int, default=640)
        p.add_argument("--run-dir", default=None)
        if wbar:
            p.add_argument("--wbar", default=str(WBAR_VARSAYILAN))
            p.add_argument("--anahtar", required=False, default=None, help="w̄ kaydının anahtarı (ağırlığın koşum kimliği)")
    w = sp.add_parser("wbar"); ortak(w, wbar=False)
    w.add_argument("--anahtar", required=True); w.add_argument("--cikti", default=str(WBAR_VARSAYILAN))
    w.add_argument("--n", type=int, default=300); w.add_argument("--ornek-seed", type=int, default=0)
    w.add_argument("--zorla", action="store_true")
    b = sp.add_parser("birim"); ortak(b)
    d = sp.add_parser("degerlendir"); ortak(d)
    d.add_argument("--kosul", choices=KOSULLAR, required=True)
    d.add_argument("--senaryolar", default="h09", help="'h09' (5 senaryo) | virgüllü liste")
    d.add_argument("--bolum-dir", default=str(VAL_DIR))
    d.add_argument("--karsilastir-metrics", default=None, help="tavan (a): Colab metrics.json (C0)")
    o = sp.add_parser("ozet")
    o.add_argument("--kok", default=str(WS)); o.add_argument("--seedler", default="0")
    o.add_argument("--onek", default="h09_kapi", help="koşum varyant öneki: <onek>_C0 … _C4")
    o.add_argument("--h01-varyant", default="h09_h01_ref")
    o.add_argument("--h01-colab", default="20261207-044840_yolov8_dual_md_s0,20261207-054530_yolov8_dual_md_s1,20261207-064208_yolov8_dual_md_s2")
    o.add_argument("--wbar", default=str(WBAR_VARSAYILAN))
    o.add_argument("--cikti", default=str(WS / "results" / "analysis" / "h09_gate_intervention.json"))
    a = ap.parse_args()
    if a.komut in ("birim", "degerlendir") and a.anahtar is None:
        a.anahtar = Path(a.agirlik).resolve().parents[2].name     # runs/<id>/egitim/weights/best.pt → <id>
    {"wbar": cmd_wbar, "birim": cmd_birim, "degerlendir": cmd_degerlendir, "ozet": cmd_ozet}[a.komut](a)


if __name__ == "__main__":
    main()
