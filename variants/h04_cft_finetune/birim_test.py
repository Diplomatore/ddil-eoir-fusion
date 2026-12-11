# -*- coding: utf-8 -*-
"""H04 birim testleri (kart hypotheses/H04.md "Duman birim testleri" + orkestratör (a)–(f)).

Ta  dropout oranları / kanal doğruluğu / ikisi birden 0: sentetik 200.000 görüntü (p_d 0.30 → RGB ≈ 0.15, IR ≈ 0.15, ikisi 0;
    p_d 0 → 0/0/0), 6 kanallı uint8 tensörde kanal kimliği (0:3 RGB, 3:6 IR); gerçek duman: md_sayim.json, batch değişmezleri,
    IR'ın 3 kanalı eşit (gri IR 3 kanal okunur) ve RGB renkli → 0:3 RGB, 3:6 IR.
Tb  eşli tasarım: aynı seed'de Kol A ve Kol B her epoch'ta AYNI batch dizisini görür (yollar + örnek başına ön-dropout SHA1
    bayt-aynı); Kol A'da maskesiz örnekler bayt-aynı, maskeliler farklı; Kol B'de hepsi bayt-aynı; batch tohumları aynı.
Tc  anchor koruma: (1) duman yukleme_ozdeslik.json — eğitim başındaki state_dict = best.pt (BÜTÜN anahtarlar, bit-bit),
    (2) mekanizma (CPU, gerçek repo kodu): Model(cfg) + repo intersect_dicts(exclude=['anchor']) → anchor'lar FARKLI (tuzak
    gerçek, negatif kontrol); egit.intersect_tam_yap ile → state_dict best.pt ile bit-bit aynı.
Td  soyulmuş/soyulmamış: soyulmus_mu() taban best.pt (soyulmuş) ve sentetik soyulmamış sözlükler; egit.py soyulmamış
    checkpoint'le başlatılınca eğitimden ÖNCE "Tuzak 1" ile DURUR; duman last.pt/best.pt soyulmuş.
Te  doğrulayıcıda dropout yok: yükleyici çağrıları (yalnız augment=True sarıldı), doğrulama yükleyicisinde bir modalitesi
    tamamen 0 görüntü sayısı = 0 (iki kol).
Tf  yükleme doğruluğu: eğitim başındaki model (Kol A, yuklenmis_ep0.pt) ile taban best.pt ORTAK değerlendiricide
    (rakip_degerlendir.py --rakip cft; temiz + RGB/IR karartma, duman val) AYNI sonuç (mAP + preds bayt-aynı). Sonra .pt silinir.
Tg  duman metrics.json/kosum_ayar.json: standart CFT şeması + H04 alanları, test_ yok, son epoch değerlendirildi, best.pt ikincil kopya.
Çıktı: smoke/birim_test_sonuc.json. Çıkış 0 = hepsi geçti.

Kullanım (torch'lu ortam): env/.venv/Scripts/python.exe variants/h04_cft_finetune/birim_test.py \
    --run-a runs/<A duman> --run-b runs/<B duman> --taban runs/<cft duman>/egitim/weights/best.pt
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
REPO = WS / "baselines" / "cft"
sys.path.insert(0, str(BURADA))
from egit import intersect_tam_yap, maskeler, modalite_dropout_uygula6, soyulmus_mu  # noqa: E402


def ta_oran(duman):
    import torch
    say = {0.30: [0, 0, 0, 0], 0.0: [0, 0, 0, 0]}
    for p in say:
        for bi in range(25000):
            r, i, _ = maskeler(8, 0, bi // 1000, bi % 1000, p)
            s = say[p]; s[0] += 8; s[1] += int(r.sum()); s[2] += int(i.sum()); s[3] += int((r & i).sum())
    o = {p: (s[1] / s[0], s[2] / s[0], s[3]) for p, s in say.items()}
    img = torch.arange(1, 7, dtype=torch.uint8).view(1, 6, 1, 1).repeat(6, 1, 3, 3)
    m_rgb = torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.bool)
    m_ir = torch.tensor([0, 1, 0, 0, 1, 0], dtype=torch.bool)
    modalite_dropout_uygula6(img, m_rgb, m_ir)
    tam = torch.arange(1, 7, dtype=torch.uint8).view(6, 1, 1)
    kanal_ok = (int(img[m_rgb, 0:3].sum()) == 0 and bool((img[m_rgb, 3:6] == tam[3:6]).all())
                and int(img[m_ir, 3:6].sum()) == 0 and bool((img[m_ir, 0:3] == tam[0:3]).all())
                and bool((img[~(m_rgb | m_ir)] == tam).all()))
    gercek = {}
    for k in ("A", "B"):
        T = json.loads((duman / f"kol_{k}" / "birim_batch.json").read_text(encoding="utf-8"))
        bs = [b for e in T["epochlar"].values() for b in e]
        gercek[k] = {"batch": len(bs), "ihlal": sum(len(b["ihlal"]) for b in bs),
                     "ir_3kanal_esit_hepsi": all(b["ir_3kanal_esit"] for b in bs),
                     "rgb_renkli_en_az_bir": any(b["rgb_renkli"] for b in bs),
                     "dtype": sorted({b["dtype"] for b in bs}), "kanal": sorted({b["sekil"][1] for b in bs})}
    ok = (abs(o[0.30][0] - 0.15) < 0.005 and abs(o[0.30][1] - 0.15) < 0.005 and o[0.30][2] == 0
          and o[0.0] == (0.0, 0.0, 0) and kanal_ok
          and all(g["ihlal"] == 0 and g["ir_3kanal_esit_hepsi"] and g["rgb_renkli_en_az_bir"] and g["kanal"] == [6]
                  and g["dtype"] == ["torch.uint8"] for g in gercek.values()))
    return ok, {"sentetik_p030": {"rgb": round(o[0.30][0], 4), "ir": round(o[0.30][1], 4), "ikisi": o[0.30][2], "goruntu": 200000},
                "sentetik_p0": {"rgb": o[0.0][0], "ir": o[0.0][1], "ikisi": o[0.0][2]}, "sentetik_kanal_dogru": kanal_ok,
                "duman_batch": gercek}


def tb_esli(duman, run_a, run_b):
    A = json.loads((duman / "kol_A" / "birim_batch.json").read_text(encoding="utf-8"))
    B = json.loads((duman / "kol_B" / "birim_batch.json").read_text(encoding="utf-8"))
    fark, maskeli, maskesiz = [], 0, 0
    if sorted(A["epochlar"]) != sorted(B["epochlar"]):
        fark.append(f"epoch kümesi farklı {sorted(A['epochlar'])} ≠ {sorted(B['epochlar'])}")
    for e in sorted(set(A["epochlar"]) & set(B["epochlar"])):
        ea, eb = A["epochlar"][e], B["epochlar"][e]
        if len(ea) != len(eb):
            fark.append(f"e{e}: batch sayısı {len(ea)} ≠ {len(eb)}")
        for ba, bb in zip(ea, eb):
            if ba["yollar"] != bb["yollar"]:
                fark.append(f"e{e} b{ba['b']}: yollar farklı")
            if ba["on"] != bb["on"]:
                fark.append(f"e{e} b{ba['b']}: ön-dropout piksel SHA1 farklı")
            if ba["tohum"] != bb["tohum"]:
                fark.append(f"e{e} b{ba['b']}: tohum farklı")
            if bb["son"] != bb["on"] or any(bb["rgb"]) or any(bb["ir"]):
                fark.append(f"e{e} b{ba['b']}: Kol B'de piksel değişti/maske var")
            for i, (on, son) in enumerate(zip(ba["on"], ba["son"])):
                if ba["rgb"][i] or ba["ir"][i]:
                    maskeli += 1
                    if on == son:
                        fark.append(f"e{e} b{ba['b']} i{i}: Kol A maskeli ama bayt-aynı")
                else:
                    maskesiz += 1
                    if on != son:
                        fark.append(f"e{e} b{ba['b']} i{i}: Kol A maskesiz ama değişti")
    sa = json.loads((run_a / "egitim" / "md_sayim.json").read_text(encoding="utf-8"))
    sb = json.loads((run_b / "egitim" / "md_sayim.json").read_text(encoding="utf-8"))
    ok = not fark and maskeli > 0 and sb["toplam"]["rgb_sifir"] == sb["toplam"]["ir_sifir"] == 0 \
        and sa["toplam"]["goruntu"] == sb["toplam"]["goruntu"]
    return ok, {"epoch": sorted(A["epochlar"]), "batch_toplam": sum(len(x) for x in A["epochlar"].values()),
                "A_maskeli_ornek": maskeli, "A_maskesiz_ornek": maskesiz, "fark_sayisi": len(fark), "fark_ilk": fark[:8],
                "md_sayim_A": sa["toplam"], "md_sayim_B": sb["toplam"], "md_oran_A": sa["oran"]}


def tc_anchor(duman, taban):
    import numpy as np
    for ad, tip in (("int", int), ("float", float), ("bool", bool)):
        if not hasattr(np, ad):
            setattr(np, ad, tip)
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid
    import torch
    import yaml
    sys.path.insert(0, str(REPO))
    import utils.torch_utils as ut
    from models.yolo_test import Model   # train.py: `from models.yolo_test import Model` (ikinci import kazanır)
    sys.path.insert(0, str(WS / "scripts"))
    import rakip_kos as RK
    duman_ozd = {}
    for k in ("A", "B"):
        D = json.loads((duman / f"kol_{k}" / "yukleme_ozdeslik.json").read_text(encoding="utf-8"))
        duman_ozd[k] = {"esit_olmayan_sayi": D["esit_olmayan_sayi"], "anahtar": D["anahtar"], "anchor_esit": D["anchor_esit"],
                        "aktarim": D["aktarim"], "maks_mutlak_fark": D["maks_mutlak_fark"]}
    ck = torch.load(taban, map_location="cpu")
    sd_ck = ck["model"].float().state_dict()
    my = yaml.safe_load(RK.CFT_MODEL.read_text(encoding="utf-8"))
    my["nc"] = len(RK.SINIFLAR)
    with tempfile.TemporaryDirectory() as t:
        cfg = Path(t) / "cft_m3fd_transformerx3.yaml"
        cfg.write_text(yaml.safe_dump(my, sort_keys=False), encoding="utf-8")
        torch.manual_seed(0)
        m1 = Model(str(cfg), ch=6, nc=6)
        anchor_cfg = m1.model[-1].anchors.clone()
        sd1 = ut.intersect_dicts(sd_ck, m1.state_dict(), exclude=["anchor"])    # repo davranışı (Tuzak 2)
        m1.load_state_dict(sd1, strict=False)
        anchor_ck = sd_ck[[k for k in sd_ck if k.endswith(".anchors")][0]]
        repo_esit = bool(torch.equal(m1.model[-1].anchors, anchor_ck))
        del m1, sd1
        torch.manual_seed(0)
        m2 = Model(str(cfg), ch=6, nc=6)
        akt = {}
        sd2 = intersect_tam_yap(ut.intersect_dicts, akt)(sd_ck, m2.state_dict(), exclude=["anchor"])
        m2.load_state_dict(sd2, strict=False)
        m2.half().float()   # train.py: "pre-reduce anchor precision"
        sd_m2 = m2.state_dict()
        esit_degil = [k for k, v in sd_ck.items() if not torch.equal(sd_m2[k].to(v.dtype), v)]
    del ck
    ok = (all(d["esit_olmayan_sayi"] == 0 and all(d["anchor_esit"].values()) and d["aktarim"]["aktarilan"] == d["anahtar"]
              for d in duman_ozd.values())
          and not repo_esit and not esit_degil and akt["aktarilan"] == len(sd_ck))
    return ok, {"duman_egitim_basi": duman_ozd,
                "mekanizma_cpu": {"repo_exclude_anchor_esit_mi": repo_esit, "tuzak_gercek": not repo_esit,
                                  "anchor_cfg_ilk": [round(float(x), 4) for x in anchor_cfg.flatten()[:4]],
                                  "anchor_ckpt_ilk": [round(float(x), 4) for x in anchor_ck.flatten()[:4]],
                                  "h04_aktarim": akt, "h04_esit_olmayan": esit_degil[:5], "anahtar": len(sd_ck)}}


def td_soyulmus(taban, run_a, run_b, py):
    import torch
    ck = torch.load(taban, map_location="cpu")
    t_ok, t_ayr = soyulmus_mu(ck)
    del ck
    sentetik = {"optimizer_var": soyulmus_mu({"optimizer": {"state": {}}, "epoch": -1})[0],
                "epoch_99": soyulmus_mu({"optimizer": None, "epoch": 99})[0],
                "ikisi": soyulmus_mu({"optimizer": {"x": 1}, "epoch": 80})[0],
                "soyulmus": soyulmus_mu({"optimizer": None, "epoch": -1})[0]}
    with tempfile.TemporaryDirectory() as t:
        sahte = Path(t) / "soyulmamis.pt"
        torch.save({"epoch": 79, "optimizer": {"state": {}, "param_groups": []}, "model": None, "best_fitness": 0.5}, sahte)
        r = subprocess.run([py, str(BURADA / "egit.py"), "--p-d", "0.3", "--repo", str(REPO), "--seed", "0", "--", "--weights",
                            str(sahte), "--cfg", "x.yaml", "--noautoanchor", "--project", t, "--name", "egitim"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    egit_durdu = r.returncode != 0 and "Tuzak 1" in (r.stdout + r.stderr) and "results.txt" not in (r.stdout + r.stderr)
    cikis = {}
    for k, rd in (("A", run_a), ("B", run_b)):
        for w in ("last.pt", "best.pt"):
            ck = torch.load(rd / "egitim" / "weights" / w, map_location="cpu")
            cikis[f"{k}_{w}"] = soyulmus_mu(ck)[0]
            del ck
    ok = t_ok and sentetik == {"optimizer_var": False, "epoch_99": False, "ikisi": False, "soyulmus": True} and egit_durdu \
        and all(cikis.values())
    return ok, {"taban_soyulmus": t_ok, "taban": t_ayr, "sentetik": sentetik, "egit_soyulmamis_rc": r.returncode,
                "egit_mesaj": [ln for ln in (r.stdout + r.stderr).splitlines() if "Tuzak 1" in ln][:1],
                "duman_cikis_soyulmus": cikis}


def te_dogrulayici(duman):
    S = {}
    for k in ("A", "B"):
        c = json.loads((duman / f"kol_{k}" / "yukleyici_cagrilari.json").read_text(encoding="utf-8"))
        v = json.loads((duman / f"kol_{k}" / "birim_validator.json").read_text(encoding="utf-8"))
        S[k] = {"cagrilar": c, "dogrulama": v}
    ok = all(sum(1 for x in s["cagrilar"] if x["augment"] and x["sarildi_md"]) == 1
             and all(not x["sarildi_md"] for x in s["cagrilar"] if not x["augment"])
             and s["dogrulama"]["cagri"] > 0 and s["dogrulama"]["rgb_tamamen_0"] == 0 and s["dogrulama"]["ir_tamamen_0"] == 0
             and s["dogrulama"]["kanal_sayisi"] == 6 for s in S.values())
    return ok, S


def tf_degerlendirme(duman, taban, py, veri, gorunum):
    sys.path.insert(0, str(WS / "scripts"))
    import m3fd_gorunum
    ep0 = duman / "kol_A" / "yuklenmis_ep0.pt"
    if not ep0.exists():
        return False, {"hata": f"{ep0} yok (duman Kol A H04_DUMAN_DIR ile koşulmalı)"}
    gor = m3fd_gorunum.kur(veri, gorunum, "duman")
    bolum = gor["bolumler"]["val"]["kaynak"]
    sonuc = {}
    with tempfile.TemporaryDirectory() as t:
        for ad, w in (("taban", taban), ("ep0", ep0)):
            c = Path(t) / ad
            r = subprocess.run([py, str(WS / "scripts" / "rakip_degerlendir.py"), "--rakip", "cft", "--repo", str(REPO),
                                "--agirlik", str(w), "--bolum-dir", bolum, "--imgsz", "320",
                                "--senaryolar", "temiz,rgb_karartma,ir_karartma", "--gecikme-n", "5", "--cikti", str(c)],
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            if r.returncode != 0:
                return False, {"hata": f"{ad} değerlendirme rc={r.returncode}", "son": r.stdout[-1500:] + r.stderr[-1500:]}
            E = json.loads((c / "eval_ozet.json").read_text(encoding="utf-8"))
            preds = {p.name: gzip.decompress(p.read_bytes()) for p in sorted(c.glob("preds_*.json.gz"))}
            sonuc[ad] = {"senaryo": {s: {"map50": v["map50"], "map5095": v["map5095"]} for s, v in E["senaryo"].items()},
                         "param": E["param_sayisi"], "preds": preds}
    esit_map = sonuc["taban"]["senaryo"] == sonuc["ep0"]["senaryo"]
    esit_preds = sonuc["taban"]["preds"] == sonuc["ep0"]["preds"] and len(sonuc["taban"]["preds"]) > 0
    boyut = ep0.stat().st_size
    ep0.unlink()   # 0.8 GB geçici dosya — sonuç kaydedildi
    ok = esit_map and esit_preds and sonuc["taban"]["param"] == sonuc["ep0"]["param"]
    return ok, {"taban": sonuc["taban"]["senaryo"], "ep0": sonuc["ep0"]["senaryo"], "map_esit": esit_map,
                "preds_bayt_esit": esit_preds, "preds_dosya": sorted(sonuc["taban"]["preds"]), "param": sonuc["taban"]["param"],
                "ep0_pt_boyut_bayt": boyut, "ep0_pt": "değerlendirildi ve silindi"}


def tg_metrics(run_a, run_b, taban_param):
    S, ok = {}, True
    for k, rd, p in (("A", run_a, 0.30), ("B", run_b, 0.0)):
        m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
        ay = json.loads((rd / "kosum_ayar.json").read_text(encoding="utf-8"))
        dn = json.loads((rd / ".done").read_text(encoding="utf-8"))
        alan = ("val_map50", "val_map50_ddil_ort", "val_map50_bozulma_ort", "val_map50_karartma_ort", "val_map50_paket_ort",
                "val_map50_gorulmemis_ort", "val_tutma_karartma_ort", "epoch_sure_sn", "egitim_sure_sn", "son_epoch",
                "val_map50_ic_son", "md_oran_rgb", "md_oran_ir", "md_oran_ikisi", "md_oran_toplam", "baslangic_agirlik_sha256",
                "param_sayisi", "cihaz", "alt_grup", "val_tutma__rgb_karartma", "val_tutma__paket_kaybi_p50")
        eksik = [x for x in alan if x not in m]
        k_ok = (not eksik and not any(x.startswith("test") for x in m) and m["p_d"] == p and m["son_epoch"] == ay["epochs"]
                and m["md_oran_ikisi"] == 0 and (m["md_oran_toplam"] == 0) == (p == 0) and m["param_sayisi"] == taban_param
                and ay["degerlendirilen_agirlik"].replace("\\", "/").endswith("egitim/weights/last.pt")
                and (rd / "egitim" / "weights" / "best.pt").exists() and dn["rc"] == 0
                and ay["degerlendirme_kosum_ayar"]["rakip"] == "cft" and ay["noautoanchor"] is True)
        ok &= k_ok
        S[k] = {"gecti": k_ok, "run_id": rd.name, "rc": dn["rc"], "eksik": eksik, "p_d": m.get("p_d"),
                "son_epoch": m.get("son_epoch"), "val_map50": m.get("val_map50"), "val_map50_ddil_ort": m.get("val_map50_ddil_ort"),
                "val_map50_karartma_ort": m.get("val_map50_karartma_ort"), "md_oran": [m.get("md_oran_rgb"), m.get("md_oran_ir")],
                "epoch_sure_sn": m.get("epoch_sure_sn"), "param_sayisi": m.get("param_sayisi"),
                "degerlendirilen": ay.get("degerlendirilen_agirlik")}
    ma = json.loads((run_a / "metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((run_b / "metrics.json").read_text(encoding="utf-8"))
    S["kollar_farkli"] = ma["val_map50_ddil_ort"] != mb["val_map50_ddil_ort"] or ma["val_map50"] != mb["val_map50"]
    return ok, S


def th_taban_bul():
    """varyant_kos.taban_bul: k3-cft-v2 (ya da -devamN), varyant cft, seed s, rc 0, egitim/weights/best.pt — sahte kökte."""
    from varyant_kos import taban_bul

    def kur(kok, ad, kuyruk, seed, rc, best=True, varyant="cft", done=True):
        d = kok / "runs" / ad
        (d / "egitim" / "weights").mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"run_id": ad, "varyant": varyant, "seed": str(seed), "kuyruk": kuyruk}),
                                       encoding="utf-8")
        if done:
            (d / ".done").write_text(json.dumps({"rc": rc}), encoding="utf-8")
        if best:
            (d / "egitim" / "weights" / "best.pt").write_bytes(b"x")

    def dene(kok, seed):
        try:
            d, w = taban_bul(kok, seed)
            return d.name
        except SystemExit as e:
            return "HATA: " + str(e)[:80]
    with tempfile.TemporaryDirectory() as t:
        kok = Path(t)
        kur(kok, "20261207-0001_cft_s0", "k3-cft-v2", 0, 0)
        kur(kok, "20261207-0002_cft_s1", "k3-cft-v2", 1, 1)                     # rc ≠ 0
        kur(kok, "20261207-0003_cft_s1", "k3-cft-v2-devam1", 1, 0)              # devam kuyruğu → kabul
        kur(kok, "20261207-0004_cft_s2", "k3-cft-v2", 2, 0, best=False)         # best.pt yok
        kur(kok, "20261206-0005_cft_s0", "k3-cft", 0, 0)                        # eski kuyruk → yok sayılır
        kur(kok, "20261207-0006_cft_duman_s0", "k3-cft-v2", 0, 0, varyant="cft_duman")
        r = {"s0": dene(kok, 0), "s1": dene(kok, 1), "s2_best_yok": dene(kok, 2), "s3_hic_yok": dene(kok, 3)}
        kur(kok, "20261207-0007_cft_s0", "k3-cft-v2-devam1", 0, 0)              # s0 için ikinci aday → belirsiz
        r["s0_belirsiz"] = dene(kok, 0)
    ok = (r["s0"] == "20261207-0001_cft_s0" and r["s1"] == "20261207-0003_cft_s1" and r["s2_best_yok"].startswith("HATA")
          and r["s3_hic_yok"].startswith("HATA") and r["s0_belirsiz"].startswith("HATA"))
    return ok, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-a", required=True)
    ap.add_argument("--run-b", required=True)
    ap.add_argument("--taban", required=True, help="duman başlangıç best.pt (yerel CFT duman)")
    ap.add_argument("--taban-param", type=int, default=None, help="vars.: tabanın metrics.json param_sayisi")
    ap.add_argument("--duman-dir", default=str(BURADA / "smoke"))
    ap.add_argument("--atla", default="", help="virgüllü test adları (ör. Tf)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    duman, ra, rb, taban = Path(a.duman_dir).resolve(), Path(a.run_a).resolve(), Path(a.run_b).resolve(), Path(a.taban).resolve()
    py = sys.executable
    veri = Path(os.environ.get("DDIL_VERI_KOK", WS / "data")).resolve()
    gorunum = Path(os.environ.get("DDIL_GORUNUM_KOK", WS / "cache" / "gorunum")).resolve()
    tp = a.taban_param
    if tp is None:
        tp = json.loads((taban.parents[2] / "metrics.json").read_text(encoding="utf-8"))["param_sayisi"]
    atla = set(filter(None, a.atla.split(",")))
    S = {}
    for ad, f in (("Ta_oran_kanal", lambda: ta_oran(duman)), ("Tb_esli_batch", lambda: tb_esli(duman, ra, rb)),
                  ("Tc_anchor", lambda: tc_anchor(duman, taban)), ("Td_soyulmus", lambda: td_soyulmus(taban, ra, rb, py)),
                  ("Te_dogrulayici", lambda: te_dogrulayici(duman)),
                  ("Tf_ep0_degerlendirme", lambda: tf_degerlendirme(duman, taban, py, veri, gorunum)),
                  ("Tg_metrics", lambda: tg_metrics(ra, rb, tp)), ("Th_taban_bul", th_taban_bul)):
        if ad.split("_")[0] in atla:
            continue
        try:
            ok, d = f()
        except Exception as e:  # noqa: BLE001
            import traceback
            ok, d = False, {"hata": repr(e), "iz": traceback.format_exc()[-1500:]}
        S[ad] = {"gecti": bool(ok), **d}
        print(f"{ad:<22} {'GEÇTİ' if ok else 'KALDI'}  {json.dumps(d, ensure_ascii=False, default=str)[:700]}", flush=True)
    S["hepsi_gecti"] = all(v["gecti"] for v in S.values() if isinstance(v, dict))
    S["girdiler"] = {"run_a": ra.name, "run_b": rb.name, "taban": str(taban.relative_to(WS).as_posix())}
    (duman / "birim_test_sonuc.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("SONUÇ:", "HEPSİ GEÇTİ" if S["hepsi_gecti"] else "KALAN VAR", "→", duman / "birim_test_sonuc.json")
    return 0 if S["hepsi_gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
