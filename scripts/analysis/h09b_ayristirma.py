# -*- coding: utf-8 -*-
"""H09b — tam karartmada kapı eyleminin ayrıştırılması + kâhin-0'ın H02'ye özgüllüğü (kart: hypotheses/H09b.md).

Yeniden eğitim YOK. `scripts/analysis/h09_gate_intervention.py` (H09) DEĞİŞTİRİLMEZ, burada içe aktarılır: aynı `Mudahale`
(kare durumu, kâhin maske üreticisi `hucre_maske`), aynı `kanca_tak` (UzamsalKapiConcat örnek sarmalayıcısı), aynı w̄ kaydı
(`results/analysis/h09_wbar.json`), aynı değerlendirici yamaları (`scripts/rakip_degerlendir.py` değişmeden aynı süreçte).

Koşullar (kart "Değişen tek şey (koşul başına)"):
  C0    H02 s0, kanca takılı, w' = w (kontrol: H09 C0 yeniden değerlendirmesi; rgb_karartma, ir_karartma, p50)
  C5    H02 s0, yalnız rgb/ir_karartma: KARARTILAN (ölü) modalitenin w'si ≡ w̄_temiz[ölü]; ayakta kalanınki öğrenilmiş
  C6    H02 s0, yalnız rgb/ir_karartma: AYAKTA KALAN modalitenin w'si ≡ w̄_temiz[ayakta]; ölününki öğrenilmiş
  noop  H01 s0, katman 21/22/23 `Concat`'ine kanca takılı, maske boş (kontrol; p30, p50)
  K0    H01 s0, aynı kanca: düşen modalitenin öznitelik tensörü H09 C4 ile AYNI maskeli hücrelerde (kayıp-şerit oranı ≥ 0.5,
        piksel maskesi katman adımına ortalama-havuzla) 0 ile çarpılır; diğer hücreler ve öteki modalite dokunulmaz (p30, p50)

Alt komutlar:
  birim        kanca birim testi (kart geçerlilik kapısı 1)
  degerlendir  koşul × senaryolar → {RUN_DIR}/degerlendirme/eval_ozet.json + metrics.json + h09b_ayar.json (val; test YOK)
  ozet         Δ_ölü, Δ_ayakta, P'ler, I, O_H01, S, tavan (a)–(f), etiketler → results/analysis/h09b_decomposition.json
Kullanım: variants/h09b_decomposition/README.md
"""
import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h09_gate_intervention as H9   # noqa: E402  (H09 betiği; değiştirilmez)

KATMANLAR = H9.KATMANLAR
PAKET = H9.PAKET
KARARTMA = ("rgb_karartma", "ir_karartma")
KOSULLAR = ("C0", "C5", "C6", "noop", "K0")
KAPI_KOSUL = ("C0", "C5", "C6")       # H02 (UzamsalKapiConcat) üzerinde
H01_KOSUL = ("noop", "K0")             # H01 (Concat) üzerinde
VARSAYILAN_SENARYO = {"C0": ("rgb_karartma", "ir_karartma", "paket_kaybi_p50"), "C5": KARARTMA, "C6": KARARTMA,
                      "noop": PAKET, "K0": PAKET}
ANA = {"C0": "val_map50__ir_karartma", "C5": "val_map50__ir_karartma", "C6": "val_map50__ir_karartma",
       "noop": "val_map50__paket_kaybi_p50", "K0": "val_map50__paket_kaybi_p50"}
SAPMA_ESIK = 1e-6                      # kart tavan (e)

# s0 sabit referanslar (kart üst tablosu; yeniden koşulmaz)
H09_S0 = {"C0": "20261208-131227_h09_kapi_C0_s0", "C1": "20261208-131946_h09_kapi_C1_s0",
          "C4": "20261208-132853_h09_kapi_C4_s0", "H01_ref": "20261208-133011_h09_h01_ref_s0"}


# ------------------------------------------------------------------ müdahale
class MudahaleB(H9.Mudahale):
    """H09 Mudahale'si + C5/C6 (tek modalite w̄_temiz) + noop/K0 (H01 Concat öznitelik kâhin-0)."""

    def __init__(self, kosul, wbar=None):
        assert kosul in KOSULLAR, kosul
        super().__init__("C0", wbar)
        self.kosul = kosul
        self.e = {}            # (senaryo, katman) → tavan (e) denetimi
        self.son_f = {}        # katman → (öğrenilmiş F_rgb, F_ir, uygulanan F_rgb, F_ir) — birim testi
        self.kanal = {}        # katman → (c_rgb, c_ir)

    # -- C0 / C5 / C6 (H02 kapısı; H9.kanca_tak bu yöntemi çağırır)
    def degistir(self, katman, w):
        import torch
        k = self.kosul
        assert k in KAPI_KOSUL, k
        s = self.kare.get("senaryo")
        w_ogr = w
        if k == "C0":
            w2 = w
        else:
            assert s in KARARTMA, f"{k} yalnız {KARARTMA} (kart); senaryo {s}"
            olu = "rgb" if s == "rgb_karartma" else "ir"
            ayakta = "ir" if olu == "rgb" else "rgb"
            hedef = olu if k == "C5" else ayakta
            di = 0 if hedef == "rgb" else 1
            c = float(self.wbar[str(katman)]["temiz"][hedef])
            w2 = w.clone()
            w2[:, di] = c
            E = self.e.setdefault((s, katman), {"sabitlenen": hedef, "olu": olu, "wbar_temiz": c, "sapma_maks": 0.0,
                                                "sabitlenmeyen_bit_esit": True, "degisen": 0, "hucre": 0})
            E["sapma_maks"] = max(E["sapma_maks"], float((w2[:, di].double() - c).abs().max()))
            E["sabitlenmeyen_bit_esit"] = E["sabitlenmeyen_bit_esit"] and bool(torch.equal(w2[:, 1 - di], w[:, 1 - di]))
            E["degisen"] += int((w2[:, di] != w[:, di]).sum())
            E["hucre"] += int(w[:, di].numel())
        T = self.ist.setdefault((s, katman), {})
        T["w_ogr_rgb_top"] = T.get("w_ogr_rgb_top", 0.0) + float(w_ogr[:, 0].sum())
        T["w_ogr_ir_top"] = T.get("w_ogr_ir_top", 0.0) + float(w_ogr[:, 1].sum())
        self._istat(katman, w2)
        if self.kayit:
            self.son_w[katman] = (w.detach().clone(), w2.detach().clone())
        return w2

    # -- noop / K0 (H01 Concat)
    def oznitelik(self, katman, f_rgb, f_ir):
        k = self.kosul
        assert k in H01_KOSUL, k
        s = self.kare.get("senaryo")
        self.kanal[katman] = (int(f_rgb.shape[1]), int(f_ir.shape[1]))
        g_rgb, g_ir = f_rgb, f_ir
        T = self.ist.setdefault((s, katman), {})
        T["kare"] = T.get("kare", 0) + 1
        T["hucre"] = T.get("hucre", 0) + int(f_rgb.shape[0] * f_rgb.shape[2] * f_rgb.shape[3])
        if k == "K0" and s in PAKET and self.kare.get("kayip") is not None:
            m = self.hucre_maske(f_rgb.shape[2], f_rgb.shape[3], f_rgb.device)
            carp = (~m).to(f_rgb.dtype)[None, None]          # maskeli hücre 0, diğerleri 1 (×1 bit-aynı)
            if self.kare["dusen"] == "rgb":
                g_rgb = f_rgb * carp
            else:
                g_ir = f_ir * carp
            T["degisen_hucre"] = T.get("degisen_hucre", 0) + int(m.sum()) * int(f_rgb.shape[0])
        if self.kayit:
            self.son_f[katman] = (f_rgb.detach().clone(), f_ir.detach().clone(), g_rgb.detach().clone(), g_ir.detach().clone())
        return g_rgb, g_ir

    def ozet_b(self):
        out = {}
        for (s, i), T in sorted(self.ist.items(), key=lambda x: (str(x[0][0]), x[0][1])):
            n = max(1, T.get("hucre", 0))
            d = {"kare": T.get("kare", 0), "hucre": T.get("hucre", 0)}
            if self.kosul in KAPI_KOSUL:
                d.update({"w_rgb_ort_uygulanan": T.get("w_rgb_top", 0.0) / n, "w_ir_ort_uygulanan": T.get("w_ir_top", 0.0) / n,
                          "w_rgb_ort_ogrenilmis": T.get("w_ogr_rgb_top", 0.0) / n,
                          "w_ir_ort_ogrenilmis": T.get("w_ogr_ir_top", 0.0) / n,
                          "w_min": T.get("w_min"), "w_max": T.get("w_max")})
            else:
                d.update({"degisen_hucre": T.get("degisen_hucre", 0), "degisen_hucre_orani": T.get("degisen_hucre", 0) / n})
            out.setdefault(str(s), {})[str(i)] = d
        return out

    def e_ozet(self):
        out = {}
        for (s, i), E in sorted(self.e.items(), key=lambda x: (str(x[0][0]), x[0][1])):
            out.setdefault(str(s), {})[str(i)] = dict(E, degisen_orani=E["degisen"] / max(1, E["hucre"]))
        return out


def concat_kanca_tak(model, mud):
    """H01: model.model[21|22|23] (`Concat`, 2 girdi, d = 1) örnek düzeyinde sarılır. Dönüş: sarılan katmanlar."""
    import torch
    takilan = []
    for i in KATMANLAR:
        m = model.model[i]
        assert type(m).__name__ == "Concat", f"katman {i}: {type(m).__name__} (Concat bekleniyordu)"
        assert int(m.i) == i and isinstance(m.f, (list, tuple)) and len(m.f) == 2 and m.d == 1, (i, m.i, m.f, m.d)

        def ileri(self_m, x, _mud=mud):
            f_rgb, f_ir = x
            f_rgb, f_ir = _mud.oznitelik(int(self_m.i), f_rgb, f_ir)
            return torch.cat((f_rgb, f_ir), self_m.d)
        m.forward = types.MethodType(ileri, m)
        takilan.append(i)
    return takilan


def concat_kanca_sok(model):
    for i in KATMANLAR:
        if "forward" in model.model[i].__dict__:
            del model.model[i].forward


def kapi_var_mi(model, sinif):
    return any(isinstance(m, sinif) for m in model.modules())


# ------------------------------------------------------------------ birim testi (kart geçerlilik kapısı 1)
def cmd_birim(a):
    import numpy as np
    import torch
    from bozulma import boz
    from variants.h02_spatial_gate.degerlendir import kayip_seritler
    t0 = time.time()
    W = H9.wbar_oku(a.wbar, a.anahtar, a.agirlik_kapi)
    sonuc = {}
    sec, _ = H9.egitim_ornegi(3, 12345)          # eğitim görüntüleri (val'e bakılmaz); H09 birim testiyle aynı örnek
    cihazlar = [a.cihaz] + (["cpu"] if a.cihaz != "cpu" else [])

    def girdi(U, RD, g, s, cihaz):
        rgb0, ir0 = H9.goruntu_oku(H9.TRAIN_DIR, g)
        h0, w0 = rgb0.shape[:2]
        rgb1, ir1 = U.boyutla(rgb0, ir0, a.imgsz)
        r2, i2, bilgi = boz(rgb1, ir1, s, g["id"], 0)
        sekil = RD.val_sekli(h0, w0, a.imgsz, U.stride)
        x, _ = U.girdi(r2, i2, sekil)
        return x.to(cihaz), rgb1.shape[:2], sekil, bilgi

    def liste(y):
        if isinstance(y, torch.Tensor):
            return [y]
        return [t for v in y for t in liste(v)] if isinstance(y, (list, tuple)) else []

    # ---- (A) H02: C5/C6 — sabitlenmeyen modalite C0 ile bit-eşit, sabitlenen tam w̄_temiz
    U, ek, RD = H9.model_kur(a.agirlik_kapi, a.ek_modul, a.cihaz)
    model = U.model
    c_mod_h02 = {int(m.i): int(m.c_mod) for m in model.modules() if isinstance(m, ek.UzamsalKapiConcat)}
    sonuc["h02_kapi_katmanlari"] = sorted(c_mod_h02)
    sonuc["h02_c_mod"] = {str(k): v for k, v in sorted(c_mod_h02.items())}
    ok_kalan, ok_sabit, sapma, degisen = [], [], [], []
    w_c0 = {}
    for kosul in ("C0", "C5", "C6"):
        mud = MudahaleB(kosul, W["katman"]); mud.kayit = True
        tak = H9.kanca_tak(model, ek.UzamsalKapiConcat, mud)
        assert tak == list(KATMANLAR), tak
        for g in sec:
            for s in KARARTMA:
                x, (h1, w1), sekil, _ = girdi(U, RD, g, s, a.cihaz)
                mud.kare_ayarla(s, g["id"], h1, w1); mud.sekil = sekil
                mud.son_w = {}
                with torch.no_grad():
                    model(x)
                assert sorted(mud.son_w) == list(KATMANLAR)
                for i, (w, w2) in mud.son_w.items():
                    if kosul == "C0":
                        w_c0[(g["id"], s, i)] = w2
                        continue
                    olu = "rgb" if s == "rgb_karartma" else "ir"
                    hedef = olu if kosul == "C5" else ("ir" if olu == "rgb" else "rgb")
                    di = 0 if hedef == "rgb" else 1
                    c = float(W["katman"][str(i)]["temiz"][hedef])
                    ref = w_c0[(g["id"], s, i)]
                    ok_kalan.append(bool(torch.equal(w2[:, 1 - di], ref[:, 1 - di])))      # C0'ın uygulanan w'si ile
                    ok_sabit.append(bool((w2[:, di] == torch.tensor(c, dtype=w2.dtype, device=w2.device)).all()))
                    sapma.append(float((w2[:, di].double() - c).abs().max()))
                    degisen.append(float((w2[:, di] != ref[:, di]).float().mean()))
        H9.kanca_sok(model, ek.UzamsalKapiConcat)
    sonuc["c5c6_sabitlenmeyen_c0_bit_esit"] = all(ok_kalan) and len(ok_kalan) == 2 * 3 * 2 * len(KATMANLAR)
    sonuc["c5c6_sabitlenen_tam_wbar"] = all(ok_sabit) and len(ok_sabit) == len(ok_kalan)
    sonuc["c5c6_sapma_maks"] = max(sapma)
    sonuc["c5c6_sapma_esik_ici"] = max(sapma) <= SAPMA_ESIK
    sonuc["c5c6_sabitlenen_degisen_orani_min"] = min(degisen)
    sonuc["c5c6_mudahale_etkin"] = min(degisen) > 0.5
    param_h02 = U.param
    del model, U
    torch.cuda.empty_cache()

    # ---- (B) H01: Concat kancası (noop bit-eşit GPU+CPU; K0 yalnız düşen dilim × maskeli hücre = 0)
    U, ek, RD = H9.model_kur(a.agirlik_h01, a.ek_modul, a.cihaz)
    model = U.model
    sonuc["h01_kapi_yok"] = not kapi_var_mi(model, ek.UzamsalKapiConcat)
    sonuc["h01_katman_tipleri"] = {str(i): type(model.model[i]).__name__ for i in KATMANLAR}
    sonuc["h01_katman_f"] = {str(i): list(model.model[i].f) for i in KATMANLAR}
    cikti = {}
    kancalar = [model.model[i].register_forward_hook(lambda mod, inp, out, i=i: cikti.__setitem__(i, out.detach().clone()))
                for i in KATMANLAR]
    noop_esit = []
    for cihaz in cihazlar:
        model.to(cihaz)
        for g in sec:
            for s in ("temiz", "ir_karartma") + PAKET:
                x = girdi(U, RD, g, s, cihaz)[0]
                with torch.no_grad():
                    y0 = liste(model(x))
                mud = MudahaleB("noop"); mud.kare_ayarla(s, g["id"], 0, 0)
                tak = concat_kanca_tak(model, mud)
                with torch.no_grad():
                    y1 = liste(model(x))
                concat_kanca_sok(model)
                noop_esit.append(len(y0) == len(y1) and all(torch.equal(p, q) for p, q in zip(y0, y1)))
        sonuc[f"noop_bit_esit_{cihaz.split(':')[0]}"] = all(noop_esit)
        noop_esit = []
    sonuc["h01_takilan_katmanlar"] = tak
    model.to(a.cihaz)
    hiza, dilim_ok, oran, kanal_ok = [], [], {}, []
    for g in sec:
        for s in PAKET:
            x, (h1, w1), sekil, bilgi = girdi(U, RD, g, s, a.cihaz)
            dusen, kayip, serit = kayip_seritler(h1, s, g["id"], 0)
            assert dusen == bilgi["dusen_modalite"] and len(kayip) == bilgi["kayip_serit"]
            # kancasız Concat çıktıları
            cikti.clear()
            with torch.no_grad():
                model(x)
            O0 = dict(cikti)
            mud = MudahaleB("K0"); mud.kayit = True
            mud.kare_ayarla(s, g["id"], h1, w1, dusen, kayip, serit); mud.sekil = sekil
            M, _, _ = mud.piksel_maske()
            kan = slice(0, 3) if dusen == "rgb" else slice(3, 4)
            hiza.append(bool((x[0, kan].cpu().numpy()[:, M > 0] == 0).all()))
            concat_kanca_tak(model, mud)
            cikti.clear()
            with torch.no_grad():
                model(x)
            O1 = dict(cikti)
            concat_kanca_sok(model)
            for i in KATMANLAR:
                c_rgb, c_ir = mud.kanal[i]
                kanal_ok.append(c_rgb == c_ir == c_mod_h02.get(i))
                m = mud.hucre_maske(O0[i].shape[2], O0[i].shape[3], O0[i].device)
                d0, d1 = (slice(0, c_rgb), slice(c_rgb, c_rgb + c_ir)) if dusen == "rgb" else \
                    (slice(c_rgb, c_rgb + c_ir), slice(0, c_rgb))
                a0, a1 = O0[i][:, d0], O1[i][:, d0]
                ok = (int(m.sum()) > 0
                      and bool((a1[:, :, m] == 0).all())                          # düşen dilim, maskeli hücre: tam 0
                      and torch.equal(a1[:, :, ~m], a0[:, :, ~m])                 # düşen dilim, maskesiz: dokunulmamış
                      and torch.equal(O1[i][:, d1], O0[i][:, d1]))                # öteki modalite: dokunulmamış
                dilim_ok.append(bool(ok))
                oran.setdefault(str(i), []).append(float(m.float().mean()))
    for k in kancalar:
        k.remove()
    sonuc["k0_maske_hizali"] = all(hiza)
    sonuc["k0_yalniz_dusen_dilim_maskeli_hucre"] = all(dilim_ok) and len(dilim_ok) == 3 * 2 * len(KATMANLAR)
    sonuc["k0_maskeli_hucre_orani_ort"] = {k: float(np.mean(v)) for k, v in oran.items()}
    sonuc["h01_kanal_h02_ile_ayni"] = all(kanal_ok) and len(kanal_ok) > 0
    sonuc["h01_kanal"] = {str(i): list(mud.kanal[i]) for i in KATMANLAR}
    gecti = (all(v for k, v in sonuc.items() if isinstance(v, bool))
             and sonuc["h02_kapi_katmanlari"] == list(KATMANLAR) and sonuc["h01_takilan_katmanlar"] == list(KATMANLAR)
             and all(t == "Concat" for t in sonuc["h01_katman_tipleri"].values()))
    sonuc["gecti"] = gecti
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))
    if a.run_dir:
        H9.atomik_json(Path(a.run_dir) / "birim_test.json", sonuc)
        m = {"birim_gecti": int(gecti), "c5c6_sabitlenmeyen_c0_bit_esit": int(sonuc["c5c6_sabitlenmeyen_c0_bit_esit"]),
             "c5c6_sabitlenen_tam_wbar": int(sonuc["c5c6_sabitlenen_tam_wbar"]), "c5c6_sapma_maks": sonuc["c5c6_sapma_maks"],
             "noop_bit_esit": int(all(v for k, v in sonuc.items() if k.startswith("noop_bit_esit"))),
             "k0_yalniz_dusen_dilim_maskeli_hucre": int(sonuc["k0_yalniz_dusen_dilim_maskeli_hucre"]),
             "k0_maske_hizali": int(sonuc["k0_maske_hizali"]), "h01_kanal_h02_ile_ayni": int(sonuc["h01_kanal_h02_ile_ayni"]),
             "kanca_katman_sayisi": len(sonuc["h01_takilan_katmanlar"]), "egitim_sure_sn": 0.0,
             "param_sayisi": param_h02, "param_sayisi_h01": U.param,
             "cihaz": torch.cuda.get_device_name(0) if a.cihaz.startswith("cuda") else "cpu", "alt_grup": {}}
        H9.atomik_json(Path(a.run_dir) / "metrics.json", m)
    if not gecti:
        raise SystemExit("H09b KANCA BİRİM TESTİ GEÇMEDİ → DUR, İNCELE (kart geçerlilik kapısı 1)")


# ------------------------------------------------------------------ değerlendirme
def cmd_degerlendir(a):
    t0 = time.time()
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    k = a.kosul
    senaryolar = VARSAYILAN_SENARYO[k] if a.senaryolar == "kart" else tuple(a.senaryolar.split(","))
    if k in ("C5", "C6"):
        assert set(senaryolar) <= set(KARARTMA), f"{k} yalnız {KARARTMA} (kart)"
    if k in H01_KOSUL:
        assert set(senaryolar) <= set(PAKET), f"{k} yalnız {PAKET} (kart)"
    W = H9.wbar_oku(a.wbar, a.anahtar, a.agirlik) if k in ("C5", "C6") else None
    import importlib
    ek = importlib.import_module(a.ek_modul)
    import rakip_degerlendir as RD
    from variants.h02_spatial_gate.degerlendir import kayip_seritler
    mud = MudahaleB(k, W["katman"] if W else None)
    dusen_kayit, alt_map = {}, {}
    durum = {"senaryo": None, "takilan": None}
    orij_kur, orij_boz, orij_sekil, orij_coco = RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.coco_degerlendir

    def uyarlayici_kur(*x, **kw):
        U = orij_kur(*x, **kw)
        if k in KAPI_KOSUL:
            assert kapi_var_mi(U.model, ek.UzamsalKapiConcat), f"{k}: H02 (kapılı) ağırlık bekleniyordu"
            durum["takilan"] = H9.kanca_tak(U.model, ek.UzamsalKapiConcat, mud)
        else:
            assert not kapi_var_mi(U.model, ek.UzamsalKapiConcat), f"{k}: H01 (kapısız) ağırlık bekleniyordu"
            durum["takilan"] = concat_kanca_tak(U.model, mud)
        assert durum["takilan"] == list(KATMANLAR), f"kanca katmanları {durum['takilan']} ≠ {KATMANLAR}"
        print(f"[h09b] koşul {k} · kanca {durum['takilan']}", flush=True)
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
        return r2, i2, bilgi

    def val_sekli(*x, **kw):
        s = orij_sekil(*x, **kw)
        mud.sekil = s
        return s

    def coco_degerlendir(coco_gt, sonuclar):
        r = orij_coco(coco_gt, sonuclar)
        s = durum["senaryo"]
        if s in dusen_kayit:
            D = dusen_kayit[s]
            alt_map[s] = {f"{d}_dustu": H9.coco_alt(coco_gt, sonuclar, {i for i, v in D.items() if v == d})
                          for d in ("rgb", "ir")}
            alt_map[s].update({f"n_{d}_dustu": sum(1 for v in D.values() if v == d) for d in ("rgb", "ir")})
        return r

    RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.coco_degerlendir = uyarlayici_kur, boz, val_sekli, coco_degerlendir
    eval_dir = run_dir / "degerlendirme"
    sys.argv = ["rakip_degerlendir.py", "--rakip", "yolov8_dual", "--repo", str(H9.REPO), "--agirlik", str(a.agirlik),
                "--bolum-dir", str(a.bolum_dir), "--imgsz", str(a.imgsz), "--senaryolar", ",".join(senaryolar),
                "--bozulma-seed", "0", "--cihaz", a.cihaz, "--cikti", str(eval_dir), "--ilerleme", str(run_dir / "progress.json")]
    RD.main()
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))
    S = E["senaryo"]
    m = {}
    for s in senaryolar:                       # H09 cmd_degerlendir ile aynı anahtarlar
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
    if all(s in S for s in KARARTMA):
        m["val_map50_karartma_ort"] = (S["rgb_karartma"]["map50"] + S["ir_karartma"]["map50"]) / 2
    if all(s in S for s in PAKET):
        m["val_map50_paket_ort"] = (S[PAKET[0]]["map50"] + S[PAKET[1]]["map50"]) / 2
    MO = mud.ozet_b()
    EO = mud.e_ozet()
    for s, d in MO.items():
        for i, e in d.items():
            if k in KAPI_KOSUL:
                for an in ("w_rgb_ort_uygulanan", "w_ir_ort_uygulanan", "w_rgb_ort_ogrenilmis", "w_ir_ort_ogrenilmis"):
                    m[f"h09b_{an}__{s}__k{i}"] = e[an]
            else:
                m[f"h09b_degisen_hucre_orani__{s}__k{i}"] = e["degisen_hucre_orani"]
    if k in H01_KOSUL:
        m["h09b_degisen_hucre_toplam"] = int(sum(e["degisen_hucre"] for d in MO.values() for e in d.values()))
    if k in ("C5", "C6"):     # tavan (e) — kanca içi denetim
        Es = [e for d in EO.values() for e in d.values()]
        m["h09b_sabit_sapma_maks"] = max(e["sapma_maks"] for e in Es)
        m["h09b_sabitlenmeyen_bit_esit"] = int(all(e["sabitlenmeyen_bit_esit"] for e in Es))
        m["h09b_sabitlenen_degisen_orani_min"] = min(e["degisen_orani"] for e in Es)
    # referans koşumla fark (kontroller (a)/(b); C5/C6'da tavan (d); K0'da tutma tavanı (c))
    ref = None
    if a.referans_metrics and Path(a.referans_metrics).exists():
        ref = json.loads(Path(a.referans_metrics).read_text(encoding="utf-8"))
        for kk in ("val_map50__rgb_karartma", "val_map50__ir_karartma", "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50"):
            if kk in m and kk in ref:
                m[f"h09b_ref_fark__{kk}"] = m[kk] - ref[kk]
        if k in H01_KOSUL and "val_map50__paket_kaybi_p50" in m and ref.get("val_map50"):
            m["h09b_tutma_p50_ref_temiz"] = m["val_map50__paket_kaybi_p50"] / ref["val_map50"]
    m["h09b_ana"] = m[ANA[k]] if ANA[k] in m else float("nan")
    m.update({"egitim_sure_sn": 0.0, "param_sayisi": E["param_sayisi"], "degerlendirme_sure_sn": E["degerlendirme_sure_sn"],
              "cihaz": E["cihaz"], "h09b_kosul": k, "h09b_kanca_katman_sayisi": len(durum["takilan"] or [])})
    ana = S[senaryolar[0]]
    m["alt_grup"] = {f"ap50_{c}": v for c, v in ana["ap50_sinif"].items() if v is not None and math.isfinite(v)}
    m = {kk: v for kk, v in m.items() if not (isinstance(v, float) and not math.isfinite(v))}
    assert not any(kk.startswith("test") for kk in m), "test metriği metrics.json'a giremez"
    H9.atomik_json(run_dir / "h09b_ayar.json", {
        "kart": "hypotheses/H09b.md", "kosul": k, "agirlik": str(a.agirlik), "agirlik_sha256": H9.sha256(a.agirlik),
        "wbar": str(a.wbar) if W else None, "wbar_anahtar": a.anahtar if W else None,
        "wbar_temiz_kullanilan": ({i: W["katman"][i]["temiz"] for i in map(str, KATMANLAR)} if W else None),
        "ek_modul": a.ek_modul, "senaryolar": list(senaryolar), "bolum_dir": str(a.bolum_dir),
        "referans_metrics": a.referans_metrics, "maske_esik": H9.MASKE_ESIK, "maske_uretici": "h09_gate_intervention.Mudahale.hucre_maske",
        "mudahale_ozet": MO, "tavan_e_denetim": EO, "h01_kanal": {str(i): list(v) for i, v in mud.kanal.items()},
        "dusen_alt": alt_map, "zaman": H9.simdi(), "sure_sn": round(time.time() - t0, 1)})
    H9.atomik_json(run_dir / "metrics.json", m)
    print(f"[h09b] {k} metrics.json yazıldı · " + " ".join(f"{s}={S[s]['map50']:.3f}" for s in senaryolar), flush=True)


# ------------------------------------------------------------------ özet (etiketler; tahlil girdisi)
def _yukle(kok, run):
    p = kok / "runs" / run / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _ayar(kok, run):
    p = kok / "runs" / run / "h09b_ayar.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def etiket_i(P_ol, P_ay):
    if P_ay >= 0.6 and P_ol < 0.4:
        return "AY"
    if P_ol >= 0.6 and P_ay < 0.4:
        return "ÖB"
    if P_ay >= 0.4 and P_ol >= 0.4:
        return "ORTAK"
    if P_ay < 0.4 and P_ol < 0.4:
        return "ETKİLEŞİM"
    return "BELİRSİZ"


def etiket_ii(O):
    return "ÖZGÜ" if O <= 2.0 else ("GENEL" if O >= 5.0 else "KISMİ")


def cmd_ozet(a):
    import numpy as np
    kok = Path(a.kok).resolve()
    seedler = [int(s) for s in a.seedler.split(",")]
    IRK, RGBK, P30, P50 = "val_map50__ir_karartma", "val_map50__rgb_karartma", "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50"
    per, eksik = {}, []
    for s in seedler:
        R = {}
        for ad, var in (("H09_C0", "h09_kapi_C0"), ("H09_C1", "h09_kapi_C1"), ("H09_C4", "h09_kapi_C4"), ("H09_H01_ref", "h09_h01_ref")):
            run = H09_S0[ad[4:]] if s == 0 else (getattr(H9.kosum_bul(kok, var, s), "name", None))
            R[ad] = run
        for kk in KOSULLAR:
            d = H9.kosum_bul(kok, {"noop": "h09b_h01_noop", "K0": "h09b_h01_K0"}.get(kk, f"h09b_{kk}"), s)
            R[kk] = d.name if d is not None else None
        M = {kk: (_yukle(kok, v) if v else None) for kk, v in R.items()}
        ek_ = [kk for kk, v in M.items() if v is None]
        if ek_:
            eksik.append({"seed": s, "eksik": ek_}); per[s] = {"kosumlar": R, "hata": f"eksik: {ek_}"}; continue
        g = lambda kk, an: M[kk].get(an)   # noqa: E731
        e = {"kosumlar": R}
        # soru (i)
        c0ir, c0rgb = g("H09_C0", IRK), g("H09_C0", RGBK)
        e["IRkar"] = {"H09_C0": c0ir, "H09_C1": g("H09_C1", IRK), "C5": g("C5", IRK), "C6": g("C6", IRK), "C0_kontrol": g("C0", IRK)}
        e["RGBkar"] = {"H09_C0": c0rgb, "H09_C1": g("H09_C1", RGBK), "C5": g("C5", RGBK), "C6": g("C6", RGBK), "C0_kontrol": g("C0", RGBK)}
        e["d_C1"] = g("H09_C1", IRK) - c0ir
        e["d_olu"] = g("C5", IRK) - c0ir
        e["d_ayakta"] = g("C6", IRK) - c0ir
        e["P_olu"] = e["d_olu"] / e["d_C1"]
        e["P_ayakta"] = e["d_ayakta"] / e["d_C1"]
        e["I"] = e["d_C1"] - e["d_olu"] - e["d_ayakta"]
        e["RGB"] = {"d_C1": g("H09_C1", RGBK) - c0rgb, "d_olu": g("C5", RGBK) - c0rgb, "d_ayakta": g("C6", RGBK) - c0rgb}
        e["C0_kontrol_tabanli"] = {"d_olu": g("C5", IRK) - g("C0", IRK), "d_ayakta": g("C6", IRK) - g("C0", IRK)}
        # soru (ii)
        e["O_H02"] = g("H09_C4", P50) - g("H09_C0", P50)
        e["O_H01"] = g("K0", P50) - g("noop", P50)
        e["S"] = e["O_H02"] - e["O_H01"]
        e["p30"] = {"O_H02": g("H09_C4", P30) - g("H09_C0", P30), "O_H01": g("K0", P30) - g("noop", P30)}
        e["p50"] = {"H01_noop": g("noop", P50), "H01_K0": g("K0", P50), "H09_C0": g("H09_C0", P50), "H09_C4": g("H09_C4", P50)}
        e["dusen_kirilim_p50"] = {kk: {d: g(kk, f"{P50}__{d}_dustu") for d in ("rgb", "ir")} for kk in ("noop", "K0", "H09_C0", "H09_C4")}
        e["O_H01_dusen"] = {d: g("K0", f"{P50}__{d}_dustu") - g("noop", f"{P50}__{d}_dustu") for d in ("rgb", "ir")}
        e["people_car"] = {"IRkar": {kk: {c: g(kk, f"val_ap50_{c}__ir_karartma") for c in ("people", "car")} for kk in ("H09_C0", "H09_C1", "C5", "C6")},
                           "RGBkar": {kk: {c: g(kk, f"val_ap50_{c}__rgb_karartma") for c in ("people", "car")} for kk in ("H09_C0", "H09_C1", "C5", "C6")},
                           "p50": {kk: {c: g(kk, f"val_ap50_{c}__paket_kaybi_p50") for c in ("people", "car")} for kk in ("noop", "K0", "H09_C0", "H09_C4")}}
        e["fppi"] = {"IRkar": {kk: g(kk, "val_fppi__ir_karartma") for kk in ("H09_C0", "H09_C1", "C5", "C6")},
                     "RGBkar": {kk: g(kk, "val_fppi__rgb_karartma") for kk in ("H09_C0", "H09_C1", "C5", "C6")},
                     "p50": {kk: g(kk, "val_fppi__paket_kaybi_p50") for kk in ("noop", "K0", "H09_C0", "H09_C4")}}
        A5, A6 = _ayar(kok, R["C5"]) or {}, _ayar(kok, R["C6"]) or {}
        e["uygulanan_w"] = {kk: (_ayar(kok, R[kk]) or {}).get("mudahale_ozet") for kk in ("C0", "C5", "C6")}
        e["degisen_hucre_orani"] = {kk: {sc: {i: g(kk, f"h09b_degisen_hucre_orani__{sc}__k{i}") for i in KATMANLAR} for sc in PAKET}
                                    for kk in ("K0", "noop")}
        e["degisen_hucre_orani"]["H09_C4"] = {sc: {i: g("H09_C4", f"h09_degisen_hucre_orani__{sc}__k{i}") for i in KATMANLAR} for sc in PAKET}
        # tavanlar (a)–(f)
        t = {}
        fa = {kk: g("C0", kk) - g("H09_C0", kk) for kk in (RGBK, IRK, P50)}
        t["a"], t["a_fark"] = any(abs(v) > 0.01 for v in fa.values()), fa
        fb = {kk: g("noop", kk) - g("H09_H01_ref", kk) for kk in (P30, P50)}
        t["b"], t["b_fark"] = any(abs(v) > 0.01 for v in fb.values()), fb
        tem = g("H09_H01_ref", "val_map50")
        t["c"] = g("K0", P50) > 31.0 or g("K0", P50) / tem > 0.95
        t["c_deger"] = {"p50_K0": g("K0", P50), "tutma": g("K0", P50) / tem, "temiz_H01": tem}
        fd = {f"{kk}_{sc}": g(kk, sc) - g("H09_C0", sc) for kk in ("C5", "C6") for sc in (RGBK, IRK)}
        t["d"], t["d_fark"] = any(v > 3.0 for v in fd.values()), fd
        Es = [x for A in (A5, A6) for d in (A.get("tavan_e_denetim") or {}).values() for x in d.values()]
        t["e"] = (not Es) or any((not x["sabitlenmeyen_bit_esit"]) or x["sapma_maks"] > SAPMA_ESIK for x in Es)
        t["e_deger"] = {"n": len(Es), "sapma_maks": max((x["sapma_maks"] for x in Es), default=None),
                        "sabitlenmeyen_bit_esit": all(x["sabitlenmeyen_bit_esit"] for x in Es) if Es else None}
        # betimleyici çapraz-koşum: C5/C6'da sabitlenmeyen modalitenin ort. uygulanan w'si ↔ C0 kontrolünkü
        cap = []
        U0 = e["uygulanan_w"]["C0"] or {}
        for kk, A in (("C5", A5), ("C6", A6)):
            for sc, d in (A.get("tavan_e_denetim") or {}).items():
                for i, x in d.items():
                    serbest = "ir" if x["sabitlenen"] == "rgb" else "rgb"
                    an = f"w_{serbest}_ort_uygulanan"
                    if sc in U0 and i in U0[sc]:
                        cap.append(abs(A["mudahale_ozet"][sc][i][an] - U0[sc][i][an]))
        t["e_capraz_ort_w_fark_maks"] = max(cap) if cap else None
        ff = {f"k{i}": g("K0", f"h09b_degisen_hucre_orani__paket_kaybi_p50__k{i}")
              - g("H09_C4", f"h09_degisen_hucre_orani__paket_kaybi_p50__k{i}") for i in KATMANLAR}
        t["f"], t["f_fark"] = any(abs(v) > 0.001 for v in ff.values()), ff
        e["tavan"] = t
        per[s] = e
    tamam = [s for s in per if "hata" not in per[s]]
    n = len(tamam)
    ort = lambda kk: float(np.mean([per[s][kk] for s in tamam])) if tamam else None   # noqa: E731
    bayrak = {x: any(per[s]["tavan"][x] for s in tamam) for x in "abcdef"} if tamam else {}
    ozet = {"n": n}
    etiket = {"i": None, "ii": None}
    notlar = []
    if tamam:
        dC1, dol, day = ort("d_C1"), ort("d_olu"), ort("d_ayakta")
        ozet.update({"d_C1": dC1, "d_olu": dol, "d_ayakta": day, "P_olu": dol / dC1, "P_ayakta": day / dC1,
                     "I": dC1 - dol - day, "O_H01": ort("O_H01"), "O_H02": ort("O_H02"), "S": ort("S"),
                     "RGB": {kk: float(np.mean([per[s]["RGB"][kk] for s in tamam])) for kk in ("d_C1", "d_olu", "d_ayakta")},
                     "p30": {kk: float(np.mean([per[s]["p30"][kk] for s in tamam])) for kk in ("O_H02", "O_H01")}})
        if n > 1:
            ozet["std"] = {kk: float(np.std([per[s][kk] for s in tamam], ddof=1)) for kk in ("d_olu", "d_ayakta", "O_H01", "S")}
        if any(bayrak.values()):
            kb = "KIRMIZI BAYRAK — etiket yok, İNCELE: " + ",".join(x for x, v in bayrak.items() if v)
            etiket = {"i": kb, "ii": kb}
        else:
            Pol, Pay, O = ozet["P_olu"], ozet["P_ayakta"], ozet["O_H01"]
            ei = etiket_i(Pol, Pay)
            if n >= 3 and ei == "AY" and not all(per[s]["d_ayakta"] < per[s]["d_olu"] for s in tamam):
                ei = "BELİRSİZ (n = 3: 3/3 seed'de Δ_ayakta < Δ_ölü tutmadı)"
            if n >= 3 and ei == "ÖB" and not all(per[s]["d_olu"] < per[s]["d_ayakta"] for s in tamam):
                ei = "BELİRSİZ (n = 3: 3/3 seed'de Δ_ölü < Δ_ayakta tutmadı)"
            eii = etiket_ii(O)
            if n >= 3 and eii == "ÖZGÜ" and not all(per[s]["O_H01"] < per[s]["O_H02"] for s in tamam):
                eii = "ETİKETSİZ (ÖZGÜ eşiği tuttu, n = 3: 3/3 seed-eşli O_H01 < O_H02 tutmadı)"
            ek_ = " — n = %d, tanısal" % n if n < 3 else " — n = %d" % n
            etiket = {"i": ei + ek_, "ii": eii + ek_}
            if O <= -2.0:
                notlar.append("alt not: H01 kesin sıfırı tolere edemiyor (O_H01 ≤ −2.0)")
            for ad, v, esikler in (("P_ölü", Pol, (0.4, 0.6)), ("P_ayakta", Pay, (0.4, 0.6)), ("O_H01", O, (2.0, 5.0, -2.0))):
                for es in esikler:
                    if abs(v - es) < 0.1:
                        notlar.append(f"sınırda: {ad} = {v:.4f}, eşik {es} (< 0.1 uzak; etiketi değiştirmez)")
    cikti = {"kart": "hypotheses/H09b.md", "zaman": H9.simdi(), "seedler": seedler, "eksik": eksik,
             "seed_basi": per, "ozet": ozet, "tavan_bayraklari": bayrak, "etiket": etiket, "notlar": notlar,
             "not": "Etiketler betikle hesaplanır (kart 'Karar kuralı'); karar ve yorum deney-tahlilci'nindir. "
                    "Δ'lar H09 C0 (sabit ebeveyn) tabanlı; C0 kontrolü yalnız tavan (a) ve betimleyici."}
    H9.atomik_json(Path(a.cikti), cikti)
    print(json.dumps({"ozet": ozet, "tavan": bayrak, "etiket": etiket, "notlar": notlar, "eksik": eksik},
                     ensure_ascii=False, indent=1))
    print(f"yazıldı: {a.cikti}")


def main():
    H9._utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)
    b = sp.add_parser("birim")
    b.add_argument("--agirlik-kapi", required=True); b.add_argument("--agirlik-h01", required=True)
    b.add_argument("--ek-modul", default=H9.EK_MODUL); b.add_argument("--cihaz", default="cuda:0")
    b.add_argument("--imgsz", type=int, default=640); b.add_argument("--run-dir", default=None)
    b.add_argument("--wbar", default=str(H9.WBAR_VARSAYILAN)); b.add_argument("--anahtar", default=None)
    d = sp.add_parser("degerlendir")
    d.add_argument("--kosul", choices=KOSULLAR, required=True)
    d.add_argument("--agirlik", required=True)
    d.add_argument("--senaryolar", default="kart", help="'kart' (koşulun kart senaryoları) | virgüllü liste")
    d.add_argument("--bolum-dir", default=str(H9.VAL_DIR))
    d.add_argument("--referans-metrics", default=None, help="kontrol/tavan farkı için referans koşumun metrics.json'u")
    d.add_argument("--ek-modul", default=H9.EK_MODUL); d.add_argument("--cihaz", default="cuda:0")
    d.add_argument("--imgsz", type=int, default=640); d.add_argument("--run-dir", required=True)
    d.add_argument("--wbar", default=str(H9.WBAR_VARSAYILAN)); d.add_argument("--anahtar", default=None)
    o = sp.add_parser("ozet")
    o.add_argument("--kok", default=str(WS)); o.add_argument("--seedler", default="0")
    o.add_argument("--cikti", default=str(WS / "results" / "analysis" / "h09b_decomposition.json"))
    a = ap.parse_args()
    if a.komut == "birim" and a.anahtar is None:
        a.anahtar = Path(a.agirlik_kapi).resolve().parents[2].name
    if a.komut == "degerlendir" and a.anahtar is None:
        a.anahtar = Path(a.agirlik).resolve().parents[2].name
    {"birim": cmd_birim, "degerlendir": cmd_degerlendir, "ozet": cmd_ozet}[a.komut](a)


if __name__ == "__main__":
    main()
