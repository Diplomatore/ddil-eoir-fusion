# -*- coding: utf-8 -*-
"""H13b — Kp'nin kazancı akış kimliği bilgisinden mi, genel öznitelik küçültmesinden mi? (kart: hypotheses/H13b.md).
Yeniden eğitim YOK; H01 ağırlıkları sabit. `h13_kahin_dolgu.py` DEĞİŞTİRİLMEZ, içe aktarılır (Concat 21–23 kancası,
`kayip_satir_orani`, kare kaydı, değerlendirme yolu `cmd_degerlendir` → `rakip_degerlendir.py`).

Kollar (kart 'Değişen tek şey'; her kol H01 + Kp'den tek farkla; ölçek c = float32(1 − p̂), p̂ = o karede DÜŞEN modalitenin
gerçekleşen kayıp-satır oranı (bozulma kaydı, H13 `kayip_satir_orani`); konum maskesi yok, bütün hücreler):
  Kp       düşen × c                      (yalnız birim testi: H13 Kp yoluyla bit-eşit olmalı)
  Kpters   ayakta kalan × c; düşen dokunulmaz   (ayakta kalan = düşenin tümleyeni)
  Kpikisi  düşen × c VE ayakta kalan × c
  noop     kanca takılı, dönüşüm yok      (yalnız birim testi: kancasızla bit-eşit)

Alt komutlar:
  birim        kart kırmızı bayrak (a): val'den 20 görüntü × p30/p50, GPU + CPU → {RUN_DIR}/birim_test.json + metrics.json
  degerlendir  --seed k --kol Kpters|Kpikisi [--bolum-dir duman] → {RUN_DIR}/degerlendirme/, metrics.json, h13_ayar.json
               (H13 yolu), h13b_ayar.json (uygulanan ölçekler, p̂ özeti, referans farkları)
  ozet         Δ, I, J, Q, etiketler, alt notlar, tavanlar (a)–(e), mekanizma tablosu, okuma bağı, karar dışı blok-bootstrap
               → results/analysis/h13b_kp_control.json (kart uygulama notu)
Kullanım: variants/h13b_kp_control/README.md
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
import types
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h13_kahin_dolgu as H13      # noqa: E402  (DEĞİŞTİRİLMEZ)

H9, H9B, H11 = H13.H9, H13.H9B, H13.H11
H13_ORIJ_SINIF = H13.MudahaleH13   # birim testinde H13 Kp referansı (yama öncesi sınıf)
KART = "hypotheses/H13b.md"
KOLLAR_B = ("noop", "Kp", "Kpters", "Kpikisi")
DEG_KOLLAR = ("Kp", "Kpters", "Kpikisi")      # degerlendir (Kp yalnız tanı; kuyrukta yok)
YENI = ("Kpters", "Kpikisi")
KATMANLAR = H13.KATMANLAR
DOLGU_SEN, DOLGULAR, SENARYOLAR, ANA = H13.DOLGU_SEN, H13.DOLGULAR, H13.SENARYOLAR, H13.ANA
H13_DOSYA = WS / "scripts" / "analysis" / "h13_kahin_dolgu.py"
H13_JSON = WS / "results" / "analysis" / "h13_kahin_dolgu.json"

# kart üst tablosu: sabit referans koşumlar (yeniden koşulmaz)
REF = {"noop": {0: "20261209-004950_h13_h01_noop_s0", 1: "20261209-012315_h13_h01_noop_s1", 2: "20261209-012731_h13_h01_noop_s2"},
       "Kp": {0: "20261209-010425_h13_h01_Kp_s0", 1: "20261209-014228_h13_h01_Kp_s1", 2: "20261209-014639_h13_h01_Kp_s2"},
       "K0": {0: "20261209-005427_h13_h01_K0_s0", 1: "20261209-011336_h13_h01_K0_s1", 2: "20261209-011822_h13_h01_K0_s2"}}

# kart eşikleri (AYNEN)
MDE, E_PAY, YAKIN = 2.15, 1.0, 0.05
TAVAN_A_OLCEK, TAVAN_A_PHAT = 1e-6, 1e-12
TAVAN_B, TAVAN_C_P50, TAVAN_C_TUTMA, TAVAN_D, TAVAN_E = 1.0, 31.0, 0.95, 6.0, 0.30
BIRIM_N, BIRIM_TOHUM = 20, 12345
MEK_BANT = {"Kpters": {"tespit_deg": (-0.40, -0.05), "duy_saglam_fark": (-0.12, 0.01), "fppi_deg": (-0.40, 0.05)},
            "Kpikisi": {"tespit_deg": (-0.50, -0.10), "fppi_deg": (-0.50, -0.05)}}
BEKLENEN_BANT = {"Kpters": {"gri": (-4.0, 3.0), "sifir": (-5.0, 4.0), "satir": (-4.0, 2.5)},
                 "Kpikisi": {"gri": (-3.0, 4.0), "sifir": (-3.0, 5.0), "satir": (-3.0, 3.0)}}
OKUMA_B_DUY, OKUMA_G_FPPI = -0.03, -0.12

simdi, sha256, atomik_json, kosum_bul = H11.simdi, H11.sha256, H11.atomik_json, H11.kosum_bul


# ------------------------------------------------------------------ müdahale
class MudahaleH13b(H13_ORIJ_SINIF):
    """H13 MudahaleH13'ün kare kaydı, (c) maske hash'i ve istatistikleri AYNEN (taban noop yolu); üstüne kol ölçeği."""

    def __init__(self, kol, denetim=True):
        assert kol in KOLLAR_B, kol
        super().__init__("noop", denetim)
        self.kol = kol
        self.b = {"phat": {}, "olcek": {}, "olceklenen": {}, "sapma_maks": 0.0,
                  "f": {"denetlenen": 0, "ihlal": 0, "ornek": []}}

    def oznitelik(self, katman, f_rgb, f_ir):
        import torch
        kol, kayit = self.kol, self.kayit
        self.kol, self.kayit = "noop", False      # taban: hash + ist + noop denetimi (dönüşüm yok)
        try:
            g_rgb, g_ir = super().oznitelik(katman, f_rgb, f_ir)
        finally:
            self.kol, self.kayit = kol, kayit
        assert g_rgb is f_rgb and g_ir is f_ir
        s, d = self.kare["senaryo"], self.kare["dusen"]
        dus, kal = (f_rgb, f_ir) if d == "rgb" else (f_ir, f_rgb)
        dus2, kal2 = dus, kal
        if kol != "noop":
            p = float(self.kare["phat"])
            c = torch.tensor(1.0 - p, dtype=dus.dtype, device=dus.device)     # H13 Kp ile aynı işlem
            if kol in ("Kp", "Kpikisi"):
                dus2 = dus * c
            if kol in ("Kpters", "Kpikisi"):
                kal2 = kal * c
            sap = abs(float(c) - (1.0 - p))
            self.b["sapma_maks"] = max(self.b["sapma_maks"], sap)
            self.kp["sapma_maks"] = max(self.kp["sapma_maks"], sap)
            if katman == KATMANLAR[0]:
                self.b["phat"].setdefault(s, []).append(p)
                self.kp["phat"].setdefault(s, []).append(p)
                self.b["olcek"].setdefault(s, []).append(float(c))
                ol = self.b["olceklenen"].setdefault(s, {"rgb": 0, "ir": 0})
                kal_ad = "ir" if d == "rgb" else "rgb"
                for ad, var in ((d, kol in ("Kp", "Kpikisi")), (kal_ad, kol in ("Kpters", "Kpikisi"))):
                    ol[ad] += int(var)
            T = self.ist.setdefault((s, katman), {})
            B, _, H, W = f_rgb.shape
            T["degisen_hucre"] = T.get("degisen_hucre", 0) + (int(B * H * W) if p > 0 else 0)
            T["kp_olcek_top"] = T.get("kp_olcek_top", 0.0) + float(c)
            ok = sap <= TAVAN_A_OLCEK and d in ("rgb", "ir")
            ok = ok and ((dus2 is dus) == (kol == "Kpters")) and ((kal2 is kal) == (kol == "Kp"))
        else:
            ok = True
        if self.denetim:
            self.b["f"]["denetlenen"] += 1
            if not ok:
                self.b["f"]["ihlal"] += 1
                self.f["ihlal"] += 1               # H13 cmd_degerlendir'in DUR yolu da tetiklensin
                if len(self.b["f"]["ornek"]) < 10:
                    self.b["f"]["ornek"].append(f"{s}/{self.kare['id']}/k{katman}/{kol}")
        g_rgb, g_ir = (dus2, kal2) if d == "rgb" else (kal2, dus2)
        if self.kayit:
            self.son_f[katman] = (f_rgb.detach().clone(), f_ir.detach().clone(), g_rgb.detach().clone(), g_ir.detach().clone())
        return g_rgb, g_ir

    def b_ozet(self):
        import numpy as np

        def oz(v):
            return {"ort": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
        return {"phat_ozet": {s: oz(v) for s, v in self.b["phat"].items()},
                "olcek_ozet": {s: oz(v) for s, v in self.b["olcek"].items()},
                "olceklenen_akis_kare": self.b["olceklenen"], "olcek_sapma_maks": self.b["sapma_maks"], "f_denetim": self.b["f"]}


# ------------------------------------------------------------------ yardımcılar
def _m(run):
    p = WS / "runs" / run / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _ayar(run, ad="h13_ayar.json"):
    p = WS / "runs" / run / ad
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def ref_dogrula():
    """Kart referans koşum kimlikleri ↔ h13_kahin_dolgu.json (H13 özet) aynı olmalı."""
    J = json.loads(H13_JSON.read_text(encoding="utf-8"))["kosumlar"]
    farkli = [(k, s) for k, d in REF.items() for s, r in d.items() if J.get(f"h01_{k}_s{s}") != r]
    assert not farkli, f"kart referans koşumları h13_kahin_dolgu.json ile uyuşmuyor: {farkli}"
    return True


def phat_fark(ozet, ref_ozet, senaryolar):
    """p̂ özeti (ort/min/max) ↔ H13 Kp h13_ayar.json phat_ozet: (maks |fark|, eksik senaryo sayısı)."""
    fk, eksik = [], 0
    for s in senaryolar:
        a, b = (ozet or {}).get(s), (ref_ozet or {}).get(s)
        if not a or not b:
            eksik += 1; continue
        fk += [abs(a[k] - b[k]) for k in ("ort", "min", "max")]
    return (max(fk) if fk else float("nan")), eksik


def val_phat_tam(senaryolar, imgsz=640):
    """Modelsiz: val'in 420 karesinde p̂ (bozulma kaydı; H13 kare_kaydi + kayip_satir_orani) → senaryo başına ort/min/max.
    h1 = yolov8_dual uyarlayıcısının boyutla() formülü (coco boyutlarından; birim örneklerinde gerçek görüntüyle teyit)."""
    import numpy as np
    _, _, ims = H9.kimlikler(H13.VAL_DIR)
    out = {}
    for s in senaryolar:
        v = []
        for g in ims:
            h0, w0 = int(g["height"]), int(g["width"])
            r = imgsz / max(h0, w0)
            h1 = min(int(np.ceil(h0 * r)), imgsz) if r != 1 else h0
            _, _, kayip, serit = H13.kare_kaydi(h1, s, g["id"], 0)
            v.append(H13.kayip_satir_orani(h1, kayip, serit))
        out[s] = {"ort": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
    return out


def ilerleme(run_dir, **kw):
    if run_dir:
        atomik_json(Path(run_dir) / "progress.json", dict(kw, zaman=simdi()))


# ------------------------------------------------------------------ birim testi (kart kırmızı bayrak (a))
def cmd_birim(a):
    import numpy as np
    import torch
    from bozulma import boz
    t0 = time.time()
    senaryolar = tuple(a.senaryolar.split(",")) if a.senaryolar else ANA
    _, _, ims = H9.kimlikler(H13.VAL_DIR)
    ims = sorted(ims, key=lambda g: int(g["id"]))
    sec = sorted(random.Random(BIRIM_TOHUM).sample(range(len(ims)), a.n))
    sec = [ims[i] for i in sec]
    cihazlar = [a.cihaz] + (["cpu"] if a.cihaz != "cpu" else [])
    sonuc = {"kart": KART, "ornek_kimlik": [int(g["id"]) for g in sec], "bolum": "val (kart (a): val'den 20 görüntü)",
             "senaryolar": list(senaryolar), "cihazlar": cihazlar, "h13_betik_sha256": sha256(H13_DOSYA)}
    kontrol = {}

    def ekle(ad, deger):
        kontrol.setdefault(ad, []).append(bool(deger))

    yol = Path(a.agirlik) if a.agirlik else H11.agirlik_bul(H13.MODELLER["h01_s0"]["run"])[0]
    U, ek, RD = H9.model_kur(yol, H9.EK_MODUL, a.cihaz)
    net = U.model
    sonuc["agirlik_sha256"] = sha256(yol)
    if not a.agirlik:
        ekle("agirlik_h01_s0_sha_on", sonuc["agirlik_sha256"].startswith(H13.H01_S0_SHA_ON))
    ekle("kapi_yok_concat", not H9B.kapi_var_mi(net, ek.UzamsalKapiConcat)
         and all(type(net.model[i]).__name__ == "Concat" for i in KATMANLAR))
    cikti = {}
    kancalar = [net.model[i].register_forward_hook(lambda mod, inp, out, i=i: cikti.__setitem__(i, out.detach().clone()))
                for i in KATMANLAR]

    def liste(y):
        if isinstance(y, torch.Tensor):
            return [y]
        return [t for v in y for t in liste(v)] if isinstance(y, (list, tuple)) else []

    def kos(x, mud=None):
        if mud is not None:
            assert H9B.concat_kanca_tak(net, mud) == list(KATMANLAR)
        cikti.clear()
        try:
            with torch.no_grad():
                y = liste(net(x))
        finally:
            if mud is not None:
                H9B.concat_kanca_sok(net)
        return y, dict(cikti)

    def esit(y0, y1):
        return len(y0) == len(y1) and all(torch.equal(p_, q_) for p_, q_ in zip(y0, y1))

    hazir = {}
    for g in sec:
        rgb0, ir0 = H9.goruntu_oku(H13.VAL_DIR, g)
        h0, w0 = rgb0.shape[:2]
        ekle("coco_boyut_gercek_ayni", (h0, w0) == (int(g["height"]), int(g["width"])))
        rgb1, ir1 = U.boyutla(rgb0, ir0, a.imgsz)
        sekil = RD.val_sekli(h0, w0, a.imgsz, U.stride)
        for s in senaryolar:
            r2, i2, bilgi = boz(rgb1, ir1, s, g["id"], 0)
            x, _ = U.girdi(r2, i2, sekil)
            hazir[(g["id"], s)] = (x.cpu(), rgb1.shape[:2], sekil, bilgi)
    ozet_c = []
    adim = 0
    for cihaz in cihazlar:
        net.to(cihaz)
        ck = cihaz.split(":")[0]
        for g in sec:
            for s in senaryolar:
                x, (h1, w1), sekil, bilgi = hazir[(g["id"], s)]
                x = x.to(cihaz)
                y0, O0 = kos(x)
                Y, O, M = {}, {}, {}
                for kol in KOLLAR_B:
                    mud = MudahaleH13b(kol)
                    mud.kare_h13(s, g["id"], h1, w1, 0, bilgi); mud.sekil_ayarla(sekil)
                    Y[kol], O[kol] = kos(x, mud)
                    M[kol] = mud
                    ekle(f"{kol}_f_denetim_temiz_{ck}", mud.b["f"]["ihlal"] == 0 and mud.f["ihlal"] == 0
                         and mud.b["f"]["denetlenen"] == len(KATMANLAR))
                h13 = H13_ORIJ_SINIF("Kp")
                h13.kare_h13(s, g["id"], h1, w1, 0, bilgi); h13.sekil_ayarla(sekil)
                yh, Oh = kos(x, h13)
                k = M["Kp"].kare
                p = k["phat"]
                ekle(f"noop_kancasizla_bit_esit_{ck}", esit(y0, Y["noop"]) and all(torch.equal(O0[i], O["noop"][i]) for i in KATMANLAR))
                ekle(f"Kp_H13_Kp_ile_bit_esit_{ck}", esit(yh, Y["Kp"]) and all(torch.equal(Oh[i], O["Kp"][i]) for i in KATMANLAR))
                ekle(f"phat_H13_ile_ayni_{ck}", h13.kare["phat"] == p and all(M[kk].kare["phat"] == p for kk in KOLLAR_B))
                ekle(f"phat_0_1_{ck}", 0.0 < p < 1.0)
                ekle(f"dusen_rgb_ir_{ck}", k["dusen"] in ("rgb", "ir") and k["dusen"] == bilgi.get("dusen_modalite"))
                ekle(f"Kpters_Kpikisi_cikti_noop_dan_farkli_{ck}", not esit(y0, Y["Kpters"]) and not esit(y0, Y["Kpikisi"]))
                ekle(f"Kpters_Kp_cikti_farkli_{ck}", not esit(Y["Kp"], Y["Kpters"]))
                for i in KATMANLAR:
                    c_rgb = int(O0[i].shape[1]) // 2
                    ekle(f"kanal_64_128_256_{ck}", c_rgb == H13.KANAL_BEKLENEN[i] and int(O0[i].shape[1]) == 2 * c_rgb)
                    sl = {"rgb": slice(0, c_rgb), "ir": slice(c_rgb, 2 * c_rgb)}
                    dsl, ksl = sl[k["dusen"]], sl["ir" if k["dusen"] == "rgb" else "rgb"]
                    A0, K0_ = O0[i][:, dsl], O0[i][:, ksl]
                    c = torch.tensor(1.0 - p, dtype=A0.dtype, device=A0.device)
                    ekle(f"olcek_1e-6_{ck}", abs(float(c) - (1.0 - p)) <= TAVAN_A_OLCEK)

                    def tam_mi(B1, B0):     # B1 == B0·c bit-eşit VE float64'te B0·(1 − p̂)'den sapma ≤ 1e-6 (göreli)
                        ref = B0.double() * (1.0 - p)
                        sap = float((B1.double() - ref).abs().max()) / max(1.0, float(B0.double().abs().max()))
                        ozet_c.append(sap)
                        return torch.equal(B1, B0 * c) and sap <= TAVAN_A_OLCEK
                    Ot, Oi = O["Kpters"][i], O["Kpikisi"][i]
                    ekle(f"Kpters_dusen_dilim_bit_esit_{ck}", torch.equal(Ot[:, dsl], A0))
                    ekle(f"Kpters_kalan_dilim_x_(1-phat)_{ck}", tam_mi(Ot[:, ksl], K0_) and not torch.equal(Ot[:, ksl], K0_))
                    ekle(f"Kpikisi_iki_dilim_x_(1-phat)_{ck}", tam_mi(Oi[:, dsl], A0) and tam_mi(Oi[:, ksl], K0_))
                    ekle(f"Kp_kalan_dilim_bit_esit_dusen_x_(1-phat)_{ck}", torch.equal(O["Kp"][i][:, ksl], K0_)
                         and tam_mi(O["Kp"][i][:, dsl], A0))
                adim += 1
                ilerleme(a.run_dir, adim=adim, cihaz=cihaz)
    for kk in kancalar:
        kk.remove()
    # p̂ (420 val karesi × 6 senaryo, modelsiz) ↔ H13 h13_ayar.json phat_ozet ± 1e-12 (üç seed'in Kp koşumu)
    ph = val_phat_tam(SENARYOLAR, a.imgsz)
    sonuc["val_phat_ozet"] = ph
    for s_, run in REF["Kp"].items():
        r = _ayar(run)
        fk, eks = phat_fark(ph, (r or {}).get("kp", {}).get("phat_ozet"), SENARYOLAR)
        sonuc[f"phat_fark_maks_s{s_}"] = fk
        ekle("phat_ozet_H13_Kp_ile_1e-12", r is not None and eks == 0 and fk <= TAVAN_A_PHAT)
        ekle("phat_n_420", all(v["n"] == 420 for v in ph.values()))
    ekle("ref_kosumlar_h13_ozet_ile_ayni", ref_dogrula())
    sonuc["olcek_goreli_sapma_maks"] = max(ozet_c) if ozet_c else None
    sonuc["kontroller"] = {k: {"gecti": all(v), "n": len(v)} for k, v in kontrol.items()}
    gecti = all(all(v) for v in kontrol.values()) and any(k.endswith("_cpu") for k in kontrol) and \
        (a.cihaz == "cpu" or any(k.endswith("_cuda") for k in kontrol))
    sonuc["gecti"] = bool(gecti)
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in sonuc.items() if k not in ("kontroller", "val_phat_ozet")}, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(sonuc["kontroller"], ensure_ascii=False, indent=1))
    if a.run_dir:
        rd = Path(a.run_dir)
        atomik_json(rd / "birim_test.json", sonuc)
        m = {"h13b_ana": int(gecti), "birim_gecti": int(gecti), "h13b_birim_kontrol_sayisi": len(kontrol),
             "h13b_birim_kontrol_gecen": sum(1 for v in kontrol.values() if all(v)),
             "h13b_phat_fark_maks": max(sonuc[f"phat_fark_maks_s{s}"] for s in REF["Kp"]),
             "h13b_olcek_goreli_sapma_maks": sonuc["olcek_goreli_sapma_maks"] or 0.0,
             "egitim_sure_sn": 0.0, "param_sayisi": U.param,
             "cihaz": torch.cuda.get_device_name(0) if a.cihaz.startswith("cuda") else "cpu", "alt_grup": {}}
        atomik_json(rd / "metrics.json", m)
    if not gecti:
        raise SystemExit("H13b BİRİM TESTİ GEÇMEDİ → KIRMIZI BAYRAK (a), DUR, İNCELE")


# ------------------------------------------------------------------ değerlendirme (H13 yolu, yamalı sınıf)
def cmd_degerlendir(a):
    kol, seed = a.kol, int(a.seed)
    son = {}

    def fabrika(k, denetim=True):
        son["mud"] = MudahaleH13b(k, denetim)
        return son["mud"]
    H13.MudahaleH13 = fabrika                     # yalnız bu süreçte; dosya değişmez
    H13.MODEL_KOLLARI = {"h01": DEG_KOLLAR}
    H13.KART = KART
    ns = types.SimpleNamespace(model="h01", seed=seed, kol=kol, senaryolar=a.senaryolar, agirlik=a.agirlik,
                               bolum_dir=a.bolum_dir, cihaz=a.cihaz, imgsz=a.imgsz, run_dir=a.run_dir)
    hata = None
    try:
        H13.cmd_degerlendir(ns)
    except SystemExit as e:
        hata = e
    run_dir = Path(a.run_dir).resolve()
    mud = son.get("mud")
    mp = run_dir / "metrics.json"
    if mud is None or not mp.exists():
        raise hata or SystemExit("H13b: değerlendirme metrics.json yazmadı")
    m = json.loads(mp.read_text(encoding="utf-8"))
    B = mud.b_ozet()
    senaryolar = tuple(a.senaryolar.split(",")) if a.senaryolar else SENARYOLAR
    val = Path(a.bolum_dir).resolve() == Path(H13.VAL_DIR).resolve()
    m["h13b_kol"] = kol
    m["h13b_ana"] = m.get("h13_ana")
    m["h13b_f_ihlal"] = B["f_denetim"]["ihlal"]
    m["h13b_f_denetlenen"] = B["f_denetim"]["denetlenen"]
    m["h13b_olcek_sapma_maks"] = B["olcek_sapma_maks"]
    for s, o in B["phat_ozet"].items():
        m[f"h13b_phat_ort__{s}"] = o["ort"]
    ol_ad = {"Kp": "dusen", "Kpters": "kalan", "Kpikisi": "ikisi"}[kol]
    # olceklenen akış denetimi: Kpters'te ölçeklenen = düşenin tümleyeni (kare başına)
    n_ol = {s: v for s, v in B["olceklenen_akis_kare"].items()}
    kimlik_ihlal = 0     # ölçeklenen akış sayısı ↔ H13 alt_map düşen sayısı (Kp: düşen; Kpters: tümleyeni; Kpikisi: ikisi)
    for s in senaryolar:
        nr, ni = m.get(f"n__{s}__rgb_dustu"), m.get(f"n__{s}__ir_dustu")
        o = n_ol.get(s, {"rgb": -1, "ir": -1})
        bek = {"Kp": {"rgb": nr, "ir": ni}, "Kpters": {"rgb": ni, "ir": nr},
               "Kpikisi": {"rgb": (nr or 0) + (ni or 0), "ir": (nr or 0) + (ni or 0)}}[kol]
        kimlik_ihlal += int(nr is None or ni is None or o != bek)
    m["h13b_akis_kimlik_ihlal"] = kimlik_ihlal
    m["h13b_f_ihlal"] += kimlik_ihlal
    ref = {}
    if val and senaryolar == SENARYOLAR:
        ref_dogrula()
        rn, rk, r0 = REF["noop"][seed], REF["Kp"][seed], REF["K0"][seed]
        mn, mk, m0, ak = _m(rn), _m(rk), _m(r0), _ayar(rk)
        ref = {"noop": rn, "Kp": rk, "K0": r0}
        fk, eks = phat_fark(B["phat_ozet"], (ak or {}).get("kp", {}).get("phat_ozet"), SENARYOLAR)
        m["h13b_phat_fark_maks"] = fk if math.isfinite(fk) else 1.0
        m["h13b_phat_ref_eksik"] = eks + int(ak is None)
        m["h13b_ref_eksik"] = int(mn is None) + int(mk is None) + int(m0 is None)
        if mn and mk and m0:
            for f in DOLGULAR:
                m[f"h13b_delta__{f}"] = m[f"h13_paket__{f}"] - mn[f"h13_paket__{f}"]
                m[f"h13b_eksi_Kp__{f}"] = m[f"h13_paket__{f}"] - mk[f"h13_paket__{f}"]
                m[f"h13b_eksi_K0__{f}"] = m[f"h13_paket__{f}"] - m0[f"h13_paket__{f}"]
                for q in ("p30", "p50"):
                    sc = DOLGU_SEN[f][q]
                    m[f"h13b_delta_{q}__{f}"] = m[f"val_map50__{sc}"] - mn[f"val_map50__{sc}"]
            m["h13b_delta_maks"] = max(m[f"h13b_delta__{f}"] for f in DOLGULAR)
            m["h13b_eksi_K0_maks"] = max(m[f"h13b_eksi_K0__{f}"] for f in DOLGULAR)
            to = {s: m[f"h13_n_tespit__{s}"] / mn[f"h13_n_tespit__{s}"] for s in SENARYOLAR if mn.get(f"h13_n_tespit__{s}")}
            for s, v in to.items():
                m[f"h13b_tespit_orani__{s}"] = v
            m["h13b_tespit_orani_min"] = min(to.values()) if len(to) == len(SENARYOLAR) else 0.0
            m["h13b_noop_esit_senaryo"] = sum(int(m[f"val_map50__{s}"] == mn[f"val_map50__{s}"]) for s in SENARYOLAR)
            m["h13b_Kp_esit_senaryo"] = sum(int(m[f"val_map50__{s}"] == mk[f"val_map50__{s}"]) for s in SENARYOLAR)
        t = m.get("h13_ref_temiz")
        p50 = [m[f"val_map50__{DOLGU_SEN[f]['p50']}"] for f in DOLGULAR]
        m["h13b_c_p50_maks"] = max(p50)
        if t:
            m["h13b_c_tutma_maks"] = max(p50) / t
    atomik_json(run_dir / "h13b_ayar.json", {
        "kart": KART, "kol": kol, "olceklenen": ol_ad, "seed": seed, "senaryolar": list(senaryolar), "bolum_dir": str(a.bolum_dir),
        "kol_tanimi": {"Kp": "düşen × c", "Kpters": "ayakta kalan (düşenin tümleyeni) × c; düşen dokunulmaz",
                       "Kpikisi": "düşen × c ve ayakta kalan × c", "c": "torch.tensor(1 − p̂, float32); p̂ = h13_kahin_dolgu.kayip_satir_orani "
                       "(düşen modalitenin kayıp-satır oranı, bozulma kaydı); bütün hücreler, model.model[21|22|23] Concat girdileri"},
        "h13_betik_sha256": sha256(H13_DOSYA), "referans_kosumlar": ref, "akis_kimlik_ihlal": kimlik_ihlal, **B, "zaman": simdi()})
    m = {k: v for k, v in m.items() if not (isinstance(v, float) and not math.isfinite(v))}
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    atomik_json(mp, m)
    print(f"[h13b] h01_s{seed} {kol} · paket gri {m.get('h13_paket__gri')} · Δ " +
          " ".join(f"{f}={m.get(f'h13b_delta__{f}', float('nan')):+.3f}" for f in DOLGULAR) +
          f" · tespit oranı min {m.get('h13b_tespit_orani_min')} · p̂ fark {m.get('h13b_phat_fark_maks')} · f ihlal {m['h13b_f_ihlal']}"
          f" · ölçeklenen akış kare {n_ol}", flush=True)
    if hata is not None:
        raise hata
    if m["h13b_f_ihlal"]:
        raise SystemExit("KIRMIZI BAYRAK (a): H13b uygulama denetimi ihlali → DUR, İNCELE")


# ------------------------------------------------------------------ özet
def _ort(x):
    x = [v for v in x if v is not None]
    return float(sum(x) / len(x)) if x else None


def _std(x):
    x = [v for v in x if v is not None]
    if len(x) < 2:
        return None
    mu = sum(x) / len(x)
    return float(math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1)))


def etiket(d_kp, d_ters, I_seed, ters_seed, n):
    """Kart 'Karar kuralı' (gri birincil; sıfır ikincil aynı kural). d_kp = Δ̄_Kp(f), d_ters = Δ̄_ters(f)."""
    if d_kp is None or d_ters is None:
        return "VERİ YOK"
    if d_kp < MDE:
        return f"ETİKET YOK (payda koruması: Δ̄_Kp = {d_kp:.3f} < {MDE}; yalnız betimleyici)"
    I = d_kp - d_ters
    bilgi = I >= MDE and d_ters <= E_PAY and (n < 3 or all(v > 0 for v in I_seed))
    genel = d_ters >= d_kp - E_PAY and d_ters >= MDE and (n < 3 or all(v > 0 for v in ters_seed))
    assert not (bilgi and genel), "kümeler ayrık olmalı (kart)"
    e = "BİLGİ" if bilgi else ("GENEL KÜÇÜLTME" if genel else "KARIŞIK")
    return e + (f" — n = {n}, tanısal" if n < 3 else "")


def cmd_ozet(a):
    kok = Path(a.kok).resolve()
    seedler = [int(s) for s in a.seedler.split(",")]
    ref_kok = Path(a.ref_kok).resolve() if a.ref_kok else kok
    if not a.ref_kok:
        ref_dogrula()
    V, run, eksik = {}, {}, []
    for kol in ("noop", "Kp", "K0"):
        for s in seedler:
            p = ref_kok / "runs" / REF[kol][s] / "metrics.json"
            if not p.exists():
                eksik.append(REF[kol][s]); continue
            V[(kol, s)] = json.loads(p.read_text(encoding="utf-8")); run[(kol, s)] = REF[kol][s]
    for kol in YENI:
        for s in seedler:
            d = kosum_bul(kok, f"h13b_h01_{kol}", s)
            if d is None:
                eksik.append(f"h13b_h01_{kol}_s{s}"); continue
            V[(kol, s)] = json.loads((d / "metrics.json").read_text(encoding="utf-8")); run[(kol, s)] = d.name
    birim = kosum_bul(kok, "h13b_birim", 0)
    birim_m = json.loads((birim / "metrics.json").read_text(encoding="utf-8")) if birim else None
    KOL = ("noop", "Kp", "K0") + YENI
    tam = [s for s in seedler if all((k, s) in V for k in KOL)]
    n = len(tam)

    def pk(kol, s, f, q=None):
        m = V.get((kol, s))
        if m is None:
            return None
        return m.get(f"h13_paket__{f}") if q is None else m.get(f"val_map50__{DOLGU_SEN[f][q]}")

    seed_basi = {}
    for s in seedler:
        e = {"kosumlar": {k: run.get((k, s)) for k in KOL}}
        for q in (None, "p30", "p50"):
            an = "paket" if q is None else q
            e[an] = {k: {f: pk(k, s, f, q) for f in DOLGULAR} for k in KOL}
            D = {k: {f: (None if pk(k, s, f, q) is None or pk("noop", s, f, q) is None else pk(k, s, f, q) - pk("noop", s, f, q))
                     for f in DOLGULAR} for k in KOL if k != "noop"}
            e[f"delta_{an}"] = D
            e[f"I_{an}"] = {f: (None if D["Kp"][f] is None or D["Kpters"][f] is None else D["Kp"][f] - D["Kpters"][f]) for f in DOLGULAR}
            e[f"J_{an}"] = {f: (None if D["Kp"][f] is None or D["Kpikisi"][f] is None else D["Kp"][f] - D["Kpikisi"][f]) for f in DOLGULAR}
        seed_basi[f"s{s}"] = e

    def sv(yol, f):
        out = []
        for s in tam:
            x = seed_basi[f"s{s}"]
            for p in yol:
                x = x[p]
            out.append(x[f])
        return out

    ozet, notlar = {"n": n, "seedler_tamam": tam}, []
    if n:
        for an in ("paket", "p30", "p50"):
            o = {}
            for k in ("Kp", "K0") + YENI:
                o[f"delta_{k}"] = {f: _ort(sv((f"delta_{an}", k), f)) for f in DOLGULAR}
                o[f"delta_{k}_std"] = {f: _std(sv((f"delta_{an}", k), f)) for f in DOLGULAR}
                o[f"delta_{k}_seed"] = {f: sv((f"delta_{an}", k), f) for f in DOLGULAR}
            for x in ("I", "J"):
                o[x] = {f: _ort(sv((f"{x}_{an}",), f)) for f in DOLGULAR}
                o[f"{x}_seed"] = {f: sv((f"{x}_{an}",), f) for f in DOLGULAR}
            for k, ad in (("Kpters", "Q_ters"), ("Kpikisi", "Q_ikisi")):
                o[ad] = {f: (o[f"delta_{k}"][f] / o["delta_Kp"][f] if o["delta_Kp"][f] else None) for f in DOLGULAR}
            o["payda_korumasi_gecti"] = {f: o["delta_Kp"][f] is not None and o["delta_Kp"][f] >= MDE for f in DOLGULAR}
            ozet[an] = o
        P = ozet["paket"]
        et = {f: etiket(P["delta_Kp"][f], P["delta_Kpters"][f], P["I_seed"][f], P["delta_Kpters_seed"][f], n) for f in DOLGULAR}
        ozet["etiket_birincil_gri"] = et["gri"]
        ozet["etiket_ikincil_sifir"] = et["sifir"] + (" (ikincil)" if et["sifir"].startswith(("BİLGİ", "GENEL", "KARIŞIK")) else "")
        ozet["satir_betimleyici"] = et["satir"]
        alt = []
        e1 = et["gri"]
        if e1.startswith("BİLGİ"):
            alt.append("GÖRELİ AĞIRLIK" if P["J"]["gri"] >= E_PAY else "KISMA YETER")
        if e1.startswith("GENEL KÜÇÜLTME") and P["delta_Kpikisi"]["gri"] >= P["delta_Kp"]["gri"] - E_PAY:
            alt.append("KÜRESEL")
        ozet["alt_notlar"] = alt
        ozet["esik_turetilmis_gri"] = {"BILGI_ters_ust": min(E_PAY, P["delta_Kp"]["gri"] - MDE),
                                       "GENEL_ters_alt": max(MDE, P["delta_Kp"]["gri"] - E_PAY),
                                       "KURESEL_ikisi_alt": P["delta_Kp"]["gri"] - E_PAY}
        for ad, v, esikler in (("Δ̄_ters(G)", P["delta_Kpters"]["gri"], (E_PAY, MDE, P["delta_Kp"]["gri"] - MDE, P["delta_Kp"]["gri"] - E_PAY)),
                               ("Δ̄_ters(0)", P["delta_Kpters"]["sifir"], (E_PAY, MDE, P["delta_Kp"]["sifir"] - E_PAY)),
                               ("I_G", P["I"]["gri"], (MDE,)), ("I_0", P["I"]["sifir"], (MDE,)), ("J_G", P["J"]["gri"], (E_PAY,)),
                               ("Δ̄_ikisi(G)", P["delta_Kpikisi"]["gri"], (P["delta_Kp"]["gri"] - E_PAY,))):
            for es in esikler:
                if v is not None and abs(v - es) < YAKIN:
                    notlar.append(f"{ad} = {v:.4f} eşiğe ({es:.4f}) < {YAKIN} uzak (yalnız not; eşik gevşetilmez)")
        # ön-kayıtlı beklenen bantlar (yalnız betimleyici; kural değil)
        ozet["beklenen_bant_icinde"] = {k: {f: (None if P[f"delta_{k}"][f] is None else lo <= P[f"delta_{k}"][f] <= hi)
                                            for f, (lo, hi) in b.items()} for k, b in BEKLENEN_BANT.items()}
    # ---- mekanizma (betimleyici; H13 tanımları): sıfır + gri, p30 + p50, seed ortalaması
    MK = ("val_fppi", "h13_n_tespit", "h13_duy_kayip", "h13_duy_saglam", "h13_fp_kayip_serit", "h13_fp_saglam_serit",
          "val_ap50_people", "val_ap50_car")
    mek = {}
    if n:
        for k in KOL:
            r = {}
            for f in DOLGULAR:
                for key in MK:
                    v = [V[(k, s)].get(f"{key}__{DOLGU_SEN[f][q]}") for s in tam for q in ("p30", "p50")]
                    r[f"{key}__{f}"] = _ort(v)
                for d in ("rgb", "ir"):
                    v = [V[(k, s)].get(f"val_map50__{DOLGU_SEN[f][q]}__{d}_dustu") for s in tam for q in ("p30", "p50")]
                    r[f"map50_{d}_dustu__{f}"] = _ort(v)
                    v = [V[(k, s)].get(f"h13_duy_saglam__{DOLGU_SEN[f][q]}__{d}_dustu") for s in tam for q in ("p30", "p50")]
                    r[f"duy_saglam_{d}_dustu__{f}"] = _ort(v)
            for key in MK:
                r[f"{key}__sifir_gri"] = _ort([r[f"{key}__sifir"], r[f"{key}__gri"]])
            mek[k] = r
        for k in ("Kp", "K0") + YENI:
            r, b = mek[k], mek["noop"]

            def deg(key):
                return None if not b[f"{key}__sifir_gri"] or r[f"{key}__sifir_gri"] is None else r[f"{key}__sifir_gri"] / b[f"{key}__sifir_gri"] - 1

            def fark(key):
                return None if b[f"{key}__sifir_gri"] is None or r[f"{key}__sifir_gri"] is None else r[f"{key}__sifir_gri"] - b[f"{key}__sifir_gri"]
            r["noop_a_gore"] = {"tespit_deg": deg("h13_n_tespit"), "fppi_deg": deg("val_fppi"), "yp_saglam_deg": deg("h13_fp_saglam_serit"),
                                "yp_kayip_deg": deg("h13_fp_kayip_serit"),
                                "duy_saglam_fark": fark("h13_duy_saglam"), "duy_kayip_fark": fark("h13_duy_kayip")}
        for k, bant in MEK_BANT.items():
            mek[k]["bant_icinde"] = {x: (None if mek[k]["noop_a_gore"][x] is None else lo <= mek[k]["noop_a_gore"][x] <= hi)
                                     for x, (lo, hi) in bant.items()}
        T = mek["Kpters"]["noop_a_gore"]
        ozet["okuma_bagi"] = {"B_tutarli (Kp-ters sağlam-şerit duy. ≤ noop − 0.03)": None if T["duy_saglam_fark"] is None else T["duy_saglam_fark"] <= OKUMA_B_DUY,
                              "G_tutarli (Kp-ters FPPI değişimi ≤ −%12)": None if T["fppi_deg"] is None else T["fppi_deg"] <= OKUMA_G_FPPI,
                              "_not": "etiket değil; tahlilde yorumun tutarlılık kontrolü (kart)"}
    # ---- tavanlar (a)–(e)
    bay = {x: {} for x in "abcde"}
    if birim_m is None or birim_m.get("birim_gecti") != 1:
        bay["a"]["birim"] = "birim testi yok ya da geçmedi"
    for (k, s), m in V.items():
        if k not in YENI:
            continue
        key = f"{k}_s{s}"
        if m.get("h13b_f_ihlal", 1) or m.get("h13b_olcek_sapma_maks", 1.0) > TAVAN_A_OLCEK or \
                m.get("h13b_phat_fark_maks", 1.0) > TAVAN_A_PHAT or m.get("h13_esleme_ihlal", 1):
            bay["a"][key] = {x: m.get(x) for x in ("h13b_f_ihlal", "h13b_olcek_sapma_maks", "h13b_phat_fark_maks", "h13_esleme_ihlal")}
        t = m.get("h13_ref_temiz")
        for f in DOLGULAR:
            p50 = m.get(f"val_map50__{DOLGU_SEN[f]['p50']}")
            if p50 is not None and (p50 > TAVAN_C_P50 or (t and p50 / t > TAVAN_C_TUTMA)):
                bay["c"][f"{key}/{f}"] = {"p50": p50, "temiz": t}
        if (k, s) in V and ("noop", s) in V:
            for f in DOLGULAR:
                dd = seed_basi[f"s{s}"]["delta_paket"][k][f]
                if dd is not None and dd > TAVAN_D:
                    bay["d"][f"{key}/{f}"] = dd
            mn = V[("noop", s)]
            for sc in SENARYOLAR:
                a_, b_ = m.get(f"h13_n_tespit__{sc}"), mn.get(f"h13_n_tespit__{sc}")
                if a_ is None or not b_ or a_ < TAVAN_E * b_:
                    bay["e"][f"{key}/{sc}"] = {"n_tespit": a_, "noop": b_}
    if n:
        for k in YENI:
            for f in DOLGULAR:
                dx, d0 = ozet["paket"][f"delta_{k}"][f], ozet["paket"]["delta_K0"][f]
                if dx is not None and d0 is not None and dx > d0 + TAVAN_B:
                    bay["b"][f"{k}/{f}"] = {"delta": dx, "delta_K0": d0, "esik": d0 + TAVAN_B}
    kirmizi = [x for x, v in bay.items() if v]
    if n and kirmizi:
        for k in ("etiket_birincil_gri", "etiket_ikincil_sifir"):
            ozet[f"{k}_kart"] = ozet[k]
            ozet[k] = "KIRMIZI BAYRAK — etiket yok, İNCELE: tavan " + ",".join(kirmizi)
        ozet["alt_notlar_kart"], ozet["alt_notlar"] = ozet["alt_notlar"], []
    # ---- karar dışı blok-bootstrap + Özet şartı
    boot = blok_bootstrap(kok, ref_kok, run, tam, a.bootstrap, a.rng) if (a.bootstrap and n) else {}
    sart = {}
    if n:
        P = ozet["paket"]
        GA = boot.get("GA95") or {}
        ayni_yon = lambda v: n >= 3 and (all(x > 0 for x in v) or all(x < 0 for x in v))   # noqa: E731
        sart["BILGI"] = {"I_G_3_3_ayni_yon": ayni_yon(P["I_seed"]["gri"]), "I_G_GA95": GA.get("I_G"),
                         "I_G_GA_0_disinda": None if not GA.get("I_G") else (GA["I_G"][0] > 0 or GA["I_G"][1] < 0)}
        sart["GENEL"] = {"ters_G_3_3_ayni_yon": ayni_yon(P["delta_Kpters_seed"]["gri"]), "Q_ters_G_GA95": GA.get("Q_ters_G"),
                         "Q_ters_G_GA_0.5_disinda": None if not GA.get("Q_ters_G") else (GA["Q_ters_G"][0] > 0.5 or GA["Q_ters_G"][1] < 0.5)}
        e1 = ozet.get("etiket_birincil_gri", "")
        sart["ozet_cumlesi_kurulur"] = (e1.startswith("BİLGİ") and sart["BILGI"]["I_G_3_3_ayni_yon"] and bool(sart["BILGI"]["I_G_GA_0_disinda"])) or \
            (e1.startswith("GENEL") and sart["GENEL"]["ters_G_3_3_ayni_yon"] and bool(sart["GENEL"]["Q_ters_G_GA_0.5_disinda"]))
    cikti = {"kart": KART, "zaman": simdi(), "seedler": seedler, "eksik": eksik,
             "kosumlar": {f"h01_{k}_s{s}": r for (k, s), r in sorted(run.items())}, "birim_kosumu": birim.name if birim else None,
             "seed_basi": seed_basi, "ozet": ozet, "mekanizma": mek, "tavan_bayraklari": bay, "kirmizi_bayrak": kirmizi,
             "notlar": notlar, "ozet_sarti": sart, "blok_bootstrap_karar_disi": boot,
             "esikler": {"MDE": MDE, "e": E_PAY, "BILGI_ters_ust_gri_bilinen": 0.88, "GENEL_ters_alt_gri": MDE,
                         "BILGI_ters_ust_sifir": 1.0, "GENEL_ters_alt_sifir": 3.01, "KURESEL_ikisi_alt_gri": 2.03,
                         "tavan_b": "Δ̄_X(f) > Δ̄_K0(f) + 1.0", "tavan_c": [TAVAN_C_P50, TAVAN_C_TUTMA], "tavan_d": TAVAN_D, "tavan_e": TAVAN_E},
             "not": "Etiketler betikle (kart 'Karar kuralı', eşikler AYNEN, Kp/K0/noop H13 koşumlarından); karar ve yorum "
                    "deney-tahlilci'nindir. Bantlar ve okuma bağı kural değildir. Satır dolgusu payda koruması nedeniyle betimleyici."}
    atomik_json(Path(a.cikti), cikti)
    kisa = {k: ozet.get(k) for k in ("n", "etiket_birincil_gri", "etiket_ikincil_sifir", "satir_betimleyici", "alt_notlar")}
    if n:
        kisa["paket"] = {k: ozet["paket"][k] for k in ("delta_Kp", "delta_Kpters", "delta_Kpikisi", "I", "J", "Q_ters", "Q_ikisi")}
    print(json.dumps({"ozet": kisa, "kirmizi": kirmizi, "eksik": eksik, "notlar": notlar}, ensure_ascii=False, indent=1, default=str))
    print(f"yazıldı: {a.cikti}")
    return cikti


def blok_bootstrap(kok, ref_kok, run, seeds, n_boot, rng_seed):
    """Karar dışı; 10 sahne bloğu × n_boot (rng_seed), H13 betiğiyle aynı tasarım (aynı blok örneği bütün seed'lere,
    seed-ortalama Δ'lar). I_G, I_0, J_G, Q_ters(G) GA95 (+ Δ'lar). preds düzeyi mAP50; seed gürültüsünü ölçmez."""
    import numpy as np
    import hata_kirilim as hk
    from tur_tahlil import BlokAP
    coco_gt = hk.coco_yukle(ref_kok / "data/m3fd/sahne/val/coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    bm = json.loads((ref_kok / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    bloklar = [[i for i in img_ids if int(ilk) <= i <= int(son)] for (ilk, son, _) in bm]
    kollar, fl = ("noop", "Kp", "Kpters", "Kpikisi"), ("sifir", "gri")
    BA = {}
    for s in seeds:
        for kol in kollar:
            kk = ref_kok if kol in ("noop", "Kp") else kok
            for f in fl:
                for q in ("p30", "p50"):
                    sc = DOLGU_SEN[f][q]
                    p = kk / "runs" / run[(kol, s)] / "degerlendirme" / f"preds_{sc}.json.gz"
                    BA[(s, kol, sc)] = BlokAP(hk.Eslesme(coco_gt, hk.preds_oku(p)), bloklar)

    def olc(bl):
        D = {(k, f): [] for k in kollar[1:] for f in fl}
        for s in seeds:
            pk = {(kol, f): (BA[(s, kol, DOLGU_SEN[f]["p30"])].ap(bl) + BA[(s, kol, DOLGU_SEN[f]["p50"])].ap(bl)) / 2
                  for kol in kollar for f in fl}
            for k in kollar[1:]:
                for f in fl:
                    D[(k, f)].append(pk[(k, f)] - pk[("noop", f)])
        M = {kf: float(np.mean(v)) for kf, v in D.items()}
        r = {f"delta_{k}_{'G' if f == 'gri' else '0'}": M[(k, f)] for k, f in M}
        r["I_G"] = M[("Kp", "gri")] - M[("Kpters", "gri")]
        r["I_0"] = M[("Kp", "sifir")] - M[("Kpters", "sifir")]
        r["J_G"] = M[("Kp", "gri")] - M[("Kpikisi", "gri")]
        r["Q_ters_G"] = M[("Kpters", "gri")] / M[("Kp", "gri")] if abs(M[("Kp", "gri")]) > 1e-9 else float("nan")
        r["Q_ikisi_G"] = M[("Kpikisi", "gri")] / M[("Kp", "gri")] if abs(M[("Kp", "gri")]) > 1e-9 else float("nan")
        return r
    nokta = olc(list(range(len(bloklar))))
    rng = np.random.default_rng(rng_seed)
    orn = [olc(list(rng.choice(len(bloklar), size=len(bloklar), replace=True))) for _ in range(n_boot)]
    GA = {}
    for k in nokta:
        D = np.array([x[k] for x in orn], float); D = D[np.isfinite(D)]
        GA[k] = [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))] if D.size else None
    return {"nokta": nokta, "GA95": GA, "seedler": seeds,
            "P(I_G>0)": float(np.mean([x["I_G"] > 0 for x in orn])), "P(I_G>=2.15)": float(np.mean([x["I_G"] >= MDE for x in orn])),
            "_aciklama": f"karar dışı; {len(bloklar)} sahne bloğu (data/splits/m3fd_bolme_meta.json), {n_boot} yeniden örnekleme, "
                         f"rng {rng_seed}; aynı blok örneği bütün seed'lere; preds düzeyi mAP50 (sıfır + gri)"}


def main():
    H11._utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)
    b = sp.add_parser("birim")
    b.add_argument("--agirlik", default=None, help="vars. H01 s0 best.pt (kart ebeveyni)")
    b.add_argument("--n", type=int, default=BIRIM_N, help="val görüntü sayısı (kart (a): 20; tohum 12345)")
    b.add_argument("--senaryolar", default=None, help="vars. paket_kaybi_p30,paket_kaybi_p50 (kart (a))")
    b.add_argument("--cihaz", default="cuda:0"); b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--run-dir", default=None)
    d = sp.add_parser("degerlendir")
    d.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    d.add_argument("--kol", required=True, choices=DEG_KOLLAR)
    d.add_argument("--senaryolar", default=None, help="(yalnız duman) virgüllü liste; vars. 6 senaryo")
    d.add_argument("--agirlik", default=None, help="(yalnız duman) ağırlık yolu")
    d.add_argument("--bolum-dir", default=str(H13.VAL_DIR))
    d.add_argument("--cihaz", default="cuda:0"); d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--run-dir", required=True)
    o = sp.add_parser("ozet")
    o.add_argument("--kok", default=str(WS)); o.add_argument("--ref-kok", default=None, help="(yalnız kuru test) referans koşum kökü")
    o.add_argument("--seedler", default="0,1,2")
    o.add_argument("--bootstrap", type=int, default=2000); o.add_argument("--rng", type=int, default=0)
    o.add_argument("--cikti", default=str(WS / "results" / "analysis" / "h13b_kp_control.json"))
    a = ap.parse_args()
    {"birim": cmd_birim, "degerlendir": cmd_degerlendir, "ozet": cmd_ozet}[a.komut](a)


if __name__ == "__main__":
    main()
