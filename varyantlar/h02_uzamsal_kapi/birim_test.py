# -*- coding: utf-8 -*-
"""H02 birim testleri — kapı doğru takılıyor mu, başlangıçta ebeveynle aynı mı, dropout H01'le aynı mı, yön doğru mu?

T1 özdeşlik (kart: "Son 1×1 sıfırla başlatılır → başlangıçta w ≡ 1, ağ ebeveynle aynı fonksiyonu hesaplar"): çatalın
   KENDİ DetectionModel'i (yolov8n-RGBT-midfusion.yaml, nc=6) kurulur; kopyasına kapı takılır. Aynı girdide
   eval çıktısı ve train (Detect ham) çıktıları BİT DÜZEYİNDE eşit; ayrıca aynı kayıpla geri yayılımda ortak
   parametrelerin gradyanları eşit (son 1×1 sıfır → kapının F'ye ek gradyanı tam sıfır). İki giriş boyutu.
T2 parametre: ek = 129.174 (P3 18.482 + P4 36.914 + P5 73.778; formül 2C·16·9+16 + 16·2+2), BN kaynaşık (metrics.json
   param_sayisi) 4.362.434 → 4.491.608; ham (eğitim, BN ayrı) 4.369.890 → 4.499.064
   (kart "≈ +0.13 M, %3", "≈ 4.49 M"); kapı katmanlarının .f/.i/.type'ı eski Concat'ten; global RNG akışı değişmedi.
T3 dropout = H01: KapiTrainer.preprocess_batch, H01 MDTrainer.preprocess_batch'in KENDİSİ (aynı fonksiyon nesnesi,
   modül varyantlar.h01_modalite_dropout.egit; KapiTrainer yalnız get_model'i tanımlar). İşlevsel: aynı batch / seed /
   epoch / batch indeksiyle H01 ve H02 trainer'ı bit-eşit tensör üretir.
T4 yön (sentetik, eğitimsiz modelde gradyan akışı + küçük oyuncak eğitim): (a) şekiller (w: B×2×H×W, çıktı B×2C×H×W),
   başlangıçta w ≡ 1; ilk geri yayılımda son 1×1 gradyanı ≠ 0 (kapı öğrenebilir). (b) Oyuncak görev: iki modalite aynı
   sinyali taşır, rastgele satır bantlarında bir modalite "ölü imza"ya döner (RGB ölü / IR ölü görüntüler ayrı);
   sabit baş (iki yarının ortalaması) sinyali tahmin eder; YALNIZ kapı eğitilir. Beklenen: ölü bölgede ölen
   modalitenin w'si sağlam bölgedekinin < 0.5 katı (kartın mekanizma eşiği), kalan modalitenin w'si > 1 — hem RGB
   hem IR kaybında.
T5 kayıp şerit yeniden üretimi (degerlendir.py mekanizma metriği): `kayip_seritler` bozulma.boz()'un sıfırladığı
   satırları birebir veriyor (300 rastgele kare × p30/p50; düşen modalite eşleşiyor).
T6 duman enstrümanı (H02_DUMAN_DIR ile damgalı yerel duman): H01 enstrümanları — değişmez ihlali yok, iki modalite
   birden 0, preprocess çağrısı = batch × epoch; doğrulayıcıda hiçbir görüntüde modalite tamamen 0 değil; kapi_ozdeslik.
T7 duman metrics.json + best.pt: param 4.491.608, val_ var / test_ yok, türetilmiş alanlar, kapi_ozdeslik_maks_fark = 0,
   mekanizma alanı ve kapi_ozet.json (3 katman × 9 senaryo), best.pt kapı modülü içe aktarılarak yükleniyor (3 kapı),
   2 epoch sonra son 1×1 artık sıfır değil (değişiklik devreye girdi).
Çıktı: duman/birim_test_sonuc.json. Çıkış 0 = hepsi geçti.

Kullanım (torch'lu ortam): env/.venv/Scripts/python.exe varyantlar/h02_uzamsal_kapi/birim_test.py [--run-dir runs/<duman>]
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
REPO = WS / "rakip" / "yolov11rgbt"
for p in (str(WS), str(WS / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
from varyantlar.h02_uzamsal_kapi import moduller as M  # noqa: E402

PARAM_H01 = 4362434          # BN kaynaşık (değerlendirici/metrics.json'daki param_sayisi; H01 tüm koşumlar)
PARAM_H01_HAM = 4369890      # eğitimdeki (BN ayrı) sayım
EK = {21: 18482, 22: 36914, 23: 73778}
PARAM_H02 = PARAM_H01 + sum(EK.values())
PARAM_H02_HAM = PARAM_H01_HAM + sum(EK.values())


def catal():
    import _egit_rgbt  # noqa: F401  (np.trapz takma adı)
    sys.path.insert(0, str(REPO))
    import ultralytics
    assert os.path.abspath(ultralytics.__file__).startswith(str(REPO)), ultralytics.__file__
    from ultralytics.nn.tasks import DetectionModel
    return DetectionModel


def model_kur(DetectionModel, tohum=0):
    import torch
    torch.manual_seed(tohum)
    yol = REPO / "ultralytics" / "cfg" / "models" / "v8-RGBT" / "yolov8n-RGBT-midfusion.yaml"
    return DetectionModel(str(yol), nc=6, verbose=False)


def t1_t2():
    import torch
    DM = catal()
    taban = model_kur(DM)
    h02 = copy.deepcopy(taban)
    rng_once = torch.get_rng_state().clone()
    rapor = M.kapi_tak(h02, tohum=0)
    rng_ayni = bool(torch.equal(rng_once, torch.get_rng_state()))
    S1 = {"kapi_tak_ozdeslik": rapor["ozdeslik"]}
    ok1 = rapor["ozdeslik"]["gecti"]
    for (B, H, W) in ((2, 160, 224), (1, 320, 256)):
        g = torch.Generator().manual_seed(H)
        x = torch.rand(B, 4, H, W, generator=g)
        a, b = copy.deepcopy(taban).eval(), copy.deepcopy(h02).eval()
        with torch.no_grad():
            e_esit, e_fark = M._esit(a(x), b(x))
        a.train(); b.train()
        ya, yb = a(x), b(x)
        t_esit, t_fark = M._esit([t.detach() for t in ya], [t.detach() for t in yb])
        gw = [torch.randn(t.shape, generator=g) for t in ya]
        (sum((t * w).sum() for t, w in zip(ya, gw))).backward()
        (sum((t * w).sum() for t, w in zip(yb, gw))).backward()
        pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
        ortak = [k for k in pa if k in pb]
        g_esit = all(torch.equal(pa[k].grad, pb[k].grad) for k in ortak if pa[k].grad is not None)
        g_fark = max(float((pa[k].grad - pb[k].grad).abs().max()) for k in ortak if pa[k].grad is not None)
        son = [m.kapi[2].weight.grad for m in M.kapi_modulleri(b)]
        ilk = [m.kapi[0].weight.grad for m in M.kapi_modulleri(b)]
        S1[f"girdi_{B}x4x{H}x{W}"] = {"eval_bit_esit": e_esit, "eval_maks_fark": e_fark, "train_bit_esit": t_esit,
                                      "train_maks_fark": t_fark, "ortak_param": len(ortak), "grad_bit_esit": g_esit,
                                      "grad_maks_fark": g_fark,
                                      "kapi_son1x1_grad_norm": [round(float(v.norm()), 6) for v in son],
                                      "kapi_ilk3x3_grad_norm": [round(float(v.norm()), 6) for v in ilk]}
        ok1 = ok1 and e_esit and t_esit and g_esit and all(float(v.norm()) > 0 for v in son)
    katman = {k["i"]: k for k in rapor["katmanlar"]}
    attr_ok = all(h02.model[i].f == taban.model[i].f and h02.model[i].i == taban.model[i].i
                  and h02.model[i].type == taban.model[i].type for i in M.KAPI_KATMANLARI)
    kaynasik = {ad: M.param_sayisi(copy.deepcopy(mm).fuse(verbose=False)) for ad, mm in (("h01", taban), ("h02", h02))}
    ok2 = (M.param_sayisi(taban) == PARAM_H01_HAM and M.param_sayisi(h02) == PARAM_H02_HAM
           and kaynasik == {"h01": PARAM_H01, "h02": PARAM_H02} and rapor["ek_param"] == sum(EK.values())
           and all(katman[i]["ek_param"] == EK[i] for i in EK) and [katman[i]["c_mod"] for i in (21, 22, 23)] == [64, 128, 256]
           and attr_ok and rng_ayni)
    S2 = {"param_ham_h01": M.param_sayisi(taban), "param_ham_h02": M.param_sayisi(h02),
          "param_kaynasik_h01": kaynasik["h01"], "param_kaynasik_h02": kaynasik["h02"], "ek_param": rapor["ek_param"],
          "ek_oran_yuzde": round(100 * rapor["ek_param"] / PARAM_H01, 2),
          "katman": {i: {"c_mod": katman[i]["c_mod"], "ek_param": katman[i]["ek_param"], "f": katman[i]["f"]} for i in katman},
          "f_i_type_kopyalandi": attr_ok, "global_rng_degismedi": rng_ayni}
    return (ok1, S1), (ok2, S2)


def t3_dropout():
    import torch
    catal()
    from ultralytics.models.yolo.detect import DetectionTrainer
    from varyantlar.h01_modalite_dropout import egit as h01
    from varyantlar.h02_uzamsal_kapi import egit as h02
    MD = h01.mdtrainer_sinifi(DetectionTrainer, 0.30)
    KT = h02.kapitrainer_sinifi(MD)
    ayni_fn = KT.preprocess_batch is MD.preprocess_batch and "preprocess_batch" not in KT.__dict__
    yalniz_get_model = sorted(k for k in KT.__dict__ if not k.startswith("__") and callable(KT.__dict__[k])) == ["get_model"]
    modul = MD.preprocess_batch.__module__
    ayni_modul = h02.h01 is h01 and modul == "varyantlar.h01_modalite_dropout.egit"

    class Arg:
        seed, multi_scale, imgsz = 3, False, 64

    def tr(sinif, tmp):
        t = object.__new__(sinif)
        t.device, t.args, t.epoch, t.save_dir, t.train_loader, t.stride = torch.device("cpu"), Arg(), 4, tmp, [0] * 100, 32
        return t
    import tempfile
    g = torch.Generator().manual_seed(7)
    sonuc = []
    with tempfile.TemporaryDirectory() as tmp:
        a, b = tr(MD, tmp), tr(KT, tmp)
        for bi in range(5):
            img = torch.randint(1, 256, (16, 4, 32, 32), generator=g, dtype=torch.uint8)
            ya = a.preprocess_batch({"img": img.clone()})["img"]
            yb = b.preprocess_batch({"img": img.clone()})["img"]
            sonuc.append(bool(torch.equal(ya, yb)))
            m_rgb, m_ir, _ = h01.maskeler(16, 3, 4, bi, 0.30)
            beklenen = img.float() / 255
            h01.modalite_dropout_uygula(beklenen, m_rgb, m_ir)
            sonuc.append(bool(torch.equal(yb, beklenen)))
    ok = ayni_fn and yalniz_get_model and ayni_modul and all(sonuc)
    return ok, {"preprocess_batch_ayni_nesne": ayni_fn, "KapiTrainer_yalniz_get_model": yalniz_get_model,
                "preprocess_batch_modulu": modul, "h01_modulu_ayni": ayni_modul,
                "islevsel_5_batch_bit_esit_ve_maskeye_uygun": all(sonuc)}


def t4_yon():
    import torch
    torch.manual_seed(0)
    C, B, H, W = 8, 16, 16, 16
    kapi = M.UzamsalKapiConcat(C)
    # (a) şekil + başlangıç + gradyan akışı
    fr, fi = torch.randn(B, C, H, W, requires_grad=True), torch.randn(B, C, H, W, requires_grad=True)
    yakala = {}
    kapi.kapi.register_forward_hook(lambda m, i, o: yakala.__setitem__("w", M.UzamsalKapiConcat.agirlik(o)))
    y = kapi([fr, fi])
    w0 = yakala["w"]
    sekil_ok = tuple(y.shape) == (B, 2 * C, H, W) and tuple(w0.shape) == (B, 2, H, W) and bool((w0 == 1).all())
    y.square().mean().backward()
    g_son, g_ilk = float(kapi.kapi[2].weight.grad.norm()), float(kapi.kapi[0].weight.grad.norm())
    g_f = float(fr.grad.norm()) > 0 and float(fi.grad.norm()) > 0
    a_ok = sekil_ok and g_son > 0 and g_f

    # (b) oyuncak görev
    olu_rgb = torch.linspace(-0.5, 0.5, C).view(1, C, 1, 1)      # "ölü girdi imzası" (sıfır girdinin öznitelik karşılığı)
    olu_ir = torch.linspace(0.4, -0.4, C).view(1, C, 1, 1)

    def ornek(gen, n=32):
        s = torch.randn(n, C, H, W, generator=gen)
        f_r = s + 0.1 * torch.randn(n, C, H, W, generator=gen)
        f_i = s + 0.1 * torch.randn(n, C, H, W, generator=gen)
        tur = torch.randint(0, 3, (n,), generator=gen)            # 0 sağlam, 1 RGB ölü bantlar, 2 IR ölü bantlar
        maske = torch.zeros(n, 1, H, W, dtype=torch.bool)
        for k in range(n):
            if tur[k] == 0:
                continue
            bant = torch.rand(H // 4, generator=gen) < 0.5           # 4 satırlık bantların ~yarısı ölü
            satir = bant.repeat_interleave(4)
            maske[k, 0, satir] = True
        m_r = maske & (tur == 1).view(n, 1, 1, 1)
        m_i = maske & (tur == 2).view(n, 1, 1, 1)
        f_r = torch.where(m_r, olu_rgb.expand_as(f_r), f_r)
        f_i = torch.where(m_i, olu_ir.expand_as(f_i), f_i)
        return s, f_r, f_i, m_r, m_i
    kapi2 = M.UzamsalKapiConcat(C)
    opt = torch.optim.Adam(kapi2.parameters(), lr=1e-2)
    gen = torch.Generator().manual_seed(1)
    kayip_ilk = kayip_son = None
    for adim in range(400):
        s, f_r, f_i, _, _ = ornek(gen)
        y = kapi2([f_r, f_i])
        tahmin = 0.5 * (y[:, :C] + y[:, C:])
        loss = (tahmin - s).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
        kayip_ilk = float(loss) if adim == 0 else kayip_ilk
        kayip_son = float(loss)
    s, f_r, f_i, m_r, m_i = ornek(torch.Generator().manual_seed(99), 64)
    with torch.no_grad():
        w = M.UzamsalKapiConcat.agirlik(kapi2.kapi(torch.cat((f_r, f_i), 1)))
    sag = ~(m_r | m_i)

    def ort(t, m):
        return float(t[m.squeeze(1)].mean())
    R = {"rgb_kaybi": {"w_rgb_olu": ort(w[:, 0], m_r), "w_rgb_saglam": ort(w[:, 0], sag), "w_ir_olu_bolgede": ort(w[:, 1], m_r)},
         "ir_kaybi": {"w_ir_olu": ort(w[:, 1], m_i), "w_ir_saglam": ort(w[:, 1], sag), "w_rgb_olu_bolgede": ort(w[:, 0], m_i)}}
    R["rgb_kaybi"]["oran"] = R["rgb_kaybi"]["w_rgb_olu"] / R["rgb_kaybi"]["w_rgb_saglam"]
    R["ir_kaybi"]["oran"] = R["ir_kaybi"]["w_ir_olu"] / R["ir_kaybi"]["w_ir_saglam"]
    b_ok = (R["rgb_kaybi"]["oran"] < 0.5 and R["ir_kaybi"]["oran"] < 0.5 and R["rgb_kaybi"]["w_ir_olu_bolgede"] > 1
            and R["ir_kaybi"]["w_rgb_olu_bolgede"] > 1 and kayip_son < kayip_ilk)
    return a_ok and b_ok, {"a_sekil_baslangic_w1": sekil_ok, "a_grad_son1x1_norm": round(g_son, 6),
                           "a_grad_ilk3x3_norm_baslangicta": round(g_ilk, 6), "a_grad_F_akiyor": g_f,
                           "b_kayip_ilk_son": [round(kayip_ilk, 4), round(kayip_son, 4)],
                           "b": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in R.items()}}


def t5_serit():
    import numpy as np
    from bozulma import boz
    from varyantlar.h02_uzamsal_kapi.degerlendir import kayip_seritler
    rng = np.random.default_rng(0)
    hata, n = [], 0
    for gid in range(300):
        h, w = int(rng.integers(200, 640)), int(rng.integers(200, 640))
        rgb = rng.integers(1, 256, (h, w, 3), dtype=np.uint8); ir = rng.integers(1, 256, (h, w), dtype=np.uint8)
        for s in ("paket_kaybi_p30", "paket_kaybi_p50"):
            r2, i2, bilgi = boz(rgb, ir, s, gid, 0)
            d, kayip, serit = kayip_seritler(h, s, gid, 0)
            sifir = np.zeros(h, bool)
            for k in kayip:
                sifir[k * serit:(k + 1) * serit] = True
            x = (r2.reshape(h, -1) if d == "rgb" else i2)
            gercek = (x == 0).all(axis=1)
            diger = i2 if d == "rgb" else r2
            ok = (d == bilgi["dusen_modalite"] and np.array_equal(gercek, sifir)
                  and np.array_equal(diger, ir if d == "rgb" else rgb))
            n += 1
            if not ok:
                hata.append((gid, s))
    return not hata, {"kare_senaryo": n, "hata": hata[:5]}


def t6_duman(duman):
    s = json.loads((duman / "birim_sayim.json").read_text(encoding="utf-8"))
    v = json.loads((duman / "birim_validator.json").read_text(encoding="utf-8"))
    oz = json.loads((duman / "kapi_ozdeslik.json").read_text(encoding="utf-8"))
    beklenen = s.get("batch_epoch_basina", 0) * s.get("epochs", 0)
    ok = (not s["ihlal"] and s["ikisi"] == 0 and s["preprocess_batch_cagri"] == beklenen and s["kanal_sayisi"] == 4
          and v["cagri"] > 0 and v["rgb_tamamen_0"] == 0 and v["ir_tamamen_0"] == 0 and oz["ozdeslik"]["gecti"]
          and oz["param_sonra"] - oz["param_once"] == sum(EK.values()))
    return ok, {"egitim": {k: s[k] for k in ("goruntu", "rgb_sifir", "ir_sifir", "ikisi", "preprocess_batch_cagri",
                                              "batch_epoch_basina", "epochs")},
                "ihlal_sayisi": len(s["ihlal"]), "preprocess_cagri_beklenen": beklenen, "dogrulayici": v,
                "egitimdeki_ozdeslik": oz["ozdeslik"], "param_once_sonra": [oz["param_once"], oz["param_sonra"]]}


def t7_metrics(run):
    import torch
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    ay = json.loads((run / "kosum_ayar.json").read_text(encoding="utf-8"))
    ko = json.loads((run / "degerlendirme" / "kapi_ozet.json").read_text(encoding="utf-8"))
    tur = ("val_map50_karartma_ort", "val_map50_paket_ort", "val_map50_gorulmemis_ort", "val_map50_ddil_ort")
    catal()
    ck = torch.load(run / "egitim" / "weights" / "best.pt", map_location="cpu", weights_only=False)
    model = ck.get("ema") or ck["model"]
    kapilar = M.kapi_modulleri(model)
    son_sifir_degil = [float(k.kapi[2].weight.float().abs().max()) > 0 for k in kapilar]
    katman_senaryo = {s: sorted(v) for s, v in ko["senaryo"].items()}
    ok = (m.get("param_sayisi") == PARAM_H02 and any(k.startswith("val_") for k in m) and not any(k.startswith("test") for k in m)
          and all(k in m for k in tur) and m.get("kapi_ozdeslik_maks_fark") == 0.0
          and "val_kapi_orani_p3__paket_kaybi_p50" in m and ay.get("modalite_dropout") == 0.30
          and ay.get("uzamsal_kapi", {}).get("katmanlar") == [21, 22, 23] and len(kapilar) == 3 and all(son_sifir_degil)
          and len(katman_senaryo) == 9 and all(v == ["21", "22", "23"] for v in katman_senaryo.values())
          and (run / "egitim" / "md_sayim.json").exists())
    return ok, {"run_id": run.name, "param_sayisi": m.get("param_sayisi"), "val_map50": m.get("val_map50"),
                "turetilmis": {k: m.get(k) for k in tur}, "kapi_ozdeslik_maks_fark": m.get("kapi_ozdeslik_maks_fark"),
                "val_kapi_orani_p3__paket_kaybi_p50": m.get("val_kapi_orani_p3__paket_kaybi_p50"),
                "test_anahtari": [k for k in m if k.startswith("test")], "kosum_ayar_uzamsal_kapi": ay.get("uzamsal_kapi"),
                "best_pt_kapi_sayisi": len(kapilar), "son1x1_artik_sifir_degil": son_sifir_degil,
                "kapi_ozet_mekanizma": ko.get("mekanizma_p3_p50"),
                "kapi_ozet_karartma_P3": {s: {k: ko["senaryo"][s]["21"][k] for k in ("w_rgb_ort", "w_ir_ort")}
                                          for s in ("temiz", "rgb_karartma", "ir_karartma") if s in ko["senaryo"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, help="damgalı duman koşumu (T6, T7); yoksa atlanır")
    ap.add_argument("--duman-dir", default=str(BURADA / "duman"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    duman = Path(a.duman_dir).resolve()
    S = {}
    try:
        (r1, r2) = t1_t2()
    except Exception as e:  # noqa: BLE001
        r1 = r2 = (False, {"hata": repr(e)})
    adimlar = [("T1_ozdeslik_baslangic", lambda: r1), ("T2_parametre", lambda: r2), ("T3_dropout_H01_ayni", t3_dropout),
               ("T4_yon_sentetik", t4_yon), ("T5_kayip_serit_yeniden_uretim", t5_serit)]
    if a.run_dir:
        adimlar += [("T6_duman_enstruman", lambda: t6_duman(duman)), ("T7_duman_metrics_bestpt", lambda: t7_metrics(Path(a.run_dir).resolve()))]
    for ad, f in adimlar:
        try:
            ok, d = f()
        except Exception as e:  # noqa: BLE001
            ok, d = False, {"hata": repr(e)}
        S[ad] = {"gecti": bool(ok), **d}
        print(f"{ad:<30} {'GEÇTİ' if ok else 'KALDI'}  {json.dumps(d, ensure_ascii=False, default=str)[:700]}")
    S["hepsi_gecti"] = all(v["gecti"] for v in S.values() if isinstance(v, dict))
    duman.mkdir(parents=True, exist_ok=True)
    (duman / "birim_test_sonuc.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("SONUÇ:", "HEPSİ GEÇTİ" if S["hepsi_gecti"] else "KALAN VAR", "→", duman / "birim_test_sonuc.json")
    return 0 if S["hepsi_gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
