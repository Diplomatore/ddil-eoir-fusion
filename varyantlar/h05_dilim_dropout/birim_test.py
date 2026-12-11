# -*- coding: utf-8 -*-
"""H05 birim testleri (kart hipotezler/H05.md 'Duman birim testleri' (1)–(7) + geriye uyum). Çıkış 0 = hepsi geçti.

T1 aynı u / eşli küme: H05'in RGB-bozulan (tam ∪ blok) ve IR-bozulan kümeleri, H01 `maskeler` ile aynı (seed, epoch, bi)'de
   bayt-bayt aynı; u dizisi aynı. Gerçek H01 koşumlarının (k4-h01 s0/s1/s2) md_sayim.json epoch sayımlarıyla (100 ep ×
   185 batch, son batch 4) H05'in rgb_sifir / ir_sifir sayımları birebir aynı.
T2 oranlar (istatistiksel, 400.000 sentetik görüntü): RGB tam / RGB blok / IR tam / IR blok ≈ 0.075 (±0.003), toplam bozma
   ≈ 0.30, temiz ≈ 0.70 (±0.005), ikisi birden 0. Duman akışı (seed 0, 2 ep, 8 batch × 8; deterministik) dört oran
   ±0.02 (kart (2)) — rapor edilir.
T3 blok geometrisi (20.000 sentetik maske, 640×640): c ∈ {32,48,64} ≈ 1/3, faz ∈ [0,c), q ∈ [0.2,0.6) ort ≈ 0.4, maske
   hücre içinde sabit (ızgara yeniden kurulur), maskeli piksel oranı ∈ [0.05, 0.75] (≥ %99.5; kart (3)), ort ≈ 0.40;
   deterministik (aynı tohum → aynı maske; farklı batch → farklı); CPU ve CUDA maskeleri bit-eşit.
T4 tam genişlik bant (kart (4)): ≥ 16 ardışık tamamen maskeli satır içeren blok görüntü oranı < %1 (640). 320 rapor.
T5 dokunmama (kart (3)): blok modunda yalnız seçilen modalite değişir (öteki bayt aynı); seçilende yalnız maskeli pikseller
   0, kalanı bayt aynı; tam modlar H01 gibi; temiz görüntüler bayt aynı.
T6 geriye uyum: pay = 0 → `adim` çıktısı H01 `modalite_dropout_uygula` ile bit-eşit (1.000 batch); pay = 0 DilimTrainer ile
   H01 MDTrainer aynı sahte eğitici üzerinde 3 epoch bit-eşit (ve md_sayim rgb/ir sayımları eşit); pay = 0.5 → blok
   modunda olmayan bütün görüntüler H01 çıktısıyla bit-eşit (eşli tasarım).
T7 küresel RNG: DilimTrainer.preprocess_batch torch/numpy/random küresel durumlarını değiştirmez.
T8 kod bağımsızlığı (kart (5)): egit.py kaynağında bozulma içe aktarımı yok; içe aktarıldıktan sonra `bozulma` sys.modules'ta yok.
T9 kanal kimliği (H01 T2, çatalın kendi fonksiyonlarıyla): kanal 0:3 = R,G,B, 3 = IR.
T10 duman enstrümanı (kart (3), (6), (7); H05_DUMAN_DIR ile koşulmuş duman): ihlal yok, çağrı sayısı, bozulma eğitim
   sürecinde yok, doğrulayıcıda modalite tamamen 0 yok, görseller var.
T11 duman metrics.json: param 4.362.434, val_ var, test_ yok, türetilmiş + md_* alanları, kosum_ayar dilim payı 0.5.

Kullanım: env/.venv/Scripts/python.exe varyantlar/h05_dilim_dropout/birim_test.py [--run-dir runs/<duman>] [--duman-dir ...]
"""
import argparse
import importlib.util
import json
import math
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))
from varyantlar.h05_dilim_dropout import egit as E          # noqa: E402
from varyantlar.h01_modalite_dropout import egit as h01     # noqa: E402

PARAM = 4362434
H01_KOSUM = {"0": "20261207-044840_yolov8_dual_md_s0", "1": "20261207-054530_yolov8_dual_md_s1",
             "2": "20261207-064208_yolov8_dual_md_s2"}


def t1_ayni_u():
    import torch
    fark = 0
    for seed in (0, 1, 2, 7):
        for ep in range(0, 100, 9):
            for bi in range(0, 185, 13):
                B = 16 if bi % 5 else 4
                m_rgb, m_ir, u1 = h01.maskeler(B, seed, ep, bi, 0.30)
                _, _, u2 = h01.maskeler(B, seed, ep, bi, 0.30)
                rt, rb, it, ib = E.mod_maskeleri(u2, 0.30, 0.5)
                ok = (u1.numpy().tobytes() == u2.numpy().tobytes() and torch.equal(rt | rb, m_rgb) and torch.equal(it | ib, m_ir)
                      and not bool((rt & rb).any()) and not bool((it & ib).any()))
                fark += int(not ok)
    # gerçek H01 koşumlarının epoch sayımları (eşli kümeler gerçekten aynı mı?)
    gercek = {}
    for s, rid in H01_KOSUM.items():
        yol = WS / "runs" / rid / "egitim" / "md_sayim.json"
        if not yol.exists():
            gercek[s] = "md_sayim.json yok"; continue
        K = json.loads(yol.read_text(encoding="utf-8"))["epochlar"]
        uyusmaz = []
        for ep, k in K.items():
            n, nb = k["goruntu"], k["batch"]
            Bs = [16] * (nb - 1) + [n - 16 * (nb - 1)]
            r = i = 0
            for bi, B in enumerate(Bs):
                _, _, u = h01.maskeler(B, int(s), int(ep), bi, 0.30)
                rt, rb, it, ib = E.mod_maskeleri(u, 0.30, 0.5)
                r += int((rt | rb).sum()); i += int((it | ib).sum())
            if (r, i) != (k["rgb_sifir"], k["ir_sifir"]):
                uyusmaz.append((ep, r, k["rgb_sifir"], i, k["ir_sifir"]))
        gercek[s] = {"epoch": len(K), "uyusmayan": uyusmaz[:5], "n_uyusmayan": len(uyusmaz)}
    ok = fark == 0 and all(isinstance(v, dict) and v["n_uyusmayan"] == 0 and v["epoch"] == 100 for v in gercek.values())
    return ok, {"sentetik_uyusmayan_batch": fark, "h01_md_sayim_eslesme": gercek,
                "sinirlar_kart": list(E.sinirlar(0.30, 0.5))}


def t2_oran():
    n_b, B = 25000, 16
    say = {"goruntu": 0, "rgb_tam": 0, "rgb_blok": 0, "ir_tam": 0, "ir_blok": 0, "ikisi": 0}
    for bi in range(n_b):
        _, _, u = h01.maskeler(B, 3, bi // 1000, bi % 1000, 0.30)
        rt, rb, it, ib = E.mod_maskeleri(u, 0.30, 0.5)
        say["goruntu"] += B
        for k, m in zip(("rgb_tam", "rgb_blok", "ir_tam", "ir_blok"), (rt, rb, it, ib)):
            say[k] += int(m.sum())
        say["ikisi"] += int(((rt | rb) & (it | ib)).sum())
    g = say["goruntu"]
    oran = {k: say[k] / g for k in ("rgb_tam", "rgb_blok", "ir_tam", "ir_blok")}
    toplam = sum(oran.values())
    ok = all(abs(v - 0.075) < 0.003 for v in oran.values()) and abs(toplam - 0.30) < 0.005 and say["ikisi"] == 0
    # duman akışı (yerel ve Colab dumanında maskeler AYNI: seed 0, 2 ep, 8 batch × 8)
    d = {"goruntu": 0, "rgb_tam": 0, "rgb_blok": 0, "ir_tam": 0, "ir_blok": 0}
    for ep in range(2):
        for bi in range(8):
            _, _, u = h01.maskeler(8, 0, ep, bi, 0.30)
            for k, m in zip(("rgb_tam", "rgb_blok", "ir_tam", "ir_blok"), E.mod_maskeleri(u, 0.30, 0.5)):
                d[k] += int(m.sum())
            d["goruntu"] += 8
    d_oran = {k: round(d[k] / d["goruntu"], 4) for k in ("rgb_tam", "rgb_blok", "ir_tam", "ir_blok")}
    duman_kart = all(abs(v - 0.075) <= 0.02 for v in d_oran.values())
    return ok, {"goruntu": g, **{f"oran_{k}": round(v, 5) for k, v in oran.items()}, "oran_toplam_bozma": round(toplam, 5),
                "oran_temiz": round(1 - toplam, 5), "ikisi": say["ikisi"],
                "duman_akisi_2ep": {"sayim": d, "oran": d_oran, "kart_2_pm002_icinde": duman_kart,
                                    "not": "n=128 ile σ ≈ 0.023; ±0.02 bandı n küçük olduğu için yalnız rapor (asıl ölçüt sentetik 400k)"}}


def _izgara_tutarli(m, c, oy, ox):
    """Maske hücre içinde sabit mi: (oy, ox) fazıyla c×c hücrelerin her biri tamamen 0 ya da tamamen 1."""
    import torch
    H, W = m.shape
    gh, gw = math.ceil((H + oy) / c), math.ceil((W + ox) / c)
    buyuk = torch.zeros(gh * c, gw * c, dtype=torch.int8)
    buyuk[oy:oy + H, ox:ox + W] = m.to(torch.int8) + 1           # 0 = dış, 1 = maskesiz, 2 = maskeli
    hucre = buyuk.view(gh, c, gw, c).permute(0, 2, 1, 3).reshape(gh, gw, c * c)
    for a in range(gh):
        for b in range(gw):
            v = hucre[a, b][hucre[a, b] > 0].unique()
            if v.numel() > 1:
                return False
    return True


def t3_t4_geometri():
    import torch
    N_CAGRI, K = 2500, 8
    c_say = {32: 0, 48: 0, 64: 0}
    qs, oranlar, faz_ok, bant640 = [], [], True, 0
    izgara_ok, izgara_n = True, 0
    for k in range(N_CAGRI):
        bl = E.blok_maskeleri(list(range(K)), 640, 640, 11, k // 185, k % 185)
        for i, (m, meta) in bl.items():
            c = meta["c"]; c_say[c] += 1; qs.append(meta["q"])
            faz_ok &= 0 <= meta["oy"] < c and 0 <= meta["ox"] < c and tuple(m.shape) == (640, 640) and m.dtype == torch.bool
            oranlar.append(float(m.float().mean()))
            bant640 += int(E.bant_var(m))
            if izgara_n < 200:
                izgara_ok &= _izgara_tutarli(m, c, meta["oy"], meta["ox"]); izgara_n += 1
    n = sum(c_say.values())
    disarida = sum(1 for o in oranlar if not (0.05 <= o <= 0.75))
    # 320 (duman çözünürlüğü) bant oranı — yalnız rapor
    bant320 = n320 = 0
    for k in range(1000):
        for m, _ in E.blok_maskeleri(list(range(8)), 320, 320, 11, 0, k).values():
            bant320 += int(E.bant_var(m)); n320 += 1
    a = E.blok_maskeleri([0, 3, 5], 640, 640, 2, 4, 9)
    b = E.blok_maskeleri([0, 3, 5], 640, 640, 2, 4, 9)
    c_ = E.blok_maskeleri([0, 3, 5], 640, 640, 2, 4, 10)
    deterministik = all(torch.equal(a[i][0], b[i][0]) for i in a) and not all(torch.equal(a[i][0], c_[i][0]) for i in a)
    cuda = None
    if torch.cuda.is_available():
        g = E.blok_maskeleri([0, 3, 5], 640, 640, 2, 4, 9, device="cuda")
        cuda = all(torch.equal(a[i][0], g[i][0].cpu()) for i in a)
    q_ort, o_ort = sum(qs) / n, sum(oranlar) / n
    ok3 = (all(abs(v / n - 1 / 3) < 0.02 for v in c_say.values()) and faz_ok and min(qs) >= 0.2 and max(qs) < 0.6
           and abs(q_ort - 0.4) < 0.01 and abs(o_ort - 0.4) < 0.01 and disarida / n <= 0.005 and izgara_ok and deterministik
           and cuda is not False)
    ok4 = bant640 / n < 0.01
    return (ok3, {"n_maske": n, "c_oran": {c: round(v / n, 4) for c, v in c_say.items()}, "faz_ve_sekil_dogru": bool(faz_ok),
                  "q_min": round(min(qs), 4), "q_maks": round(max(qs), 4), "q_ort": round(q_ort, 4),
                  "piksel_oran_ort": round(o_ort, 4), "piksel_oran_min": round(min(oranlar), 4),
                  "piksel_oran_maks": round(max(oranlar), 4), "oran_005_075_disinda": disarida,
                  "oran_disinda_pay": round(disarida / n, 6), "izgara_hucre_ici_sabit": bool(izgara_ok),
                  "izgara_denetlenen": izgara_n, "deterministik": bool(deterministik), "cpu_cuda_bit_esit": cuda}), \
           (ok4, {"bant_640": bant640, "n": n, "bant_orani_640": round(bant640 / n, 5), "esik": 0.01,
                  "bant_320_rapor": bant320, "n_320": n320, "bant_orani_320_rapor": round(bant320 / n320, 5),
                  "not": "kart sınırı q^(640/c) ≤ 0.6^10 640 içindir; 320'de satır başına hücre sayısı yarıya iner (duman çözünürlüğü)"})


def _sentetik(B, H=96, W=96, tohum=0):
    import torch
    g = torch.Generator(); g.manual_seed(tohum)
    return torch.rand(B, 4, H, W, generator=g) * 0.98 + 0.01     # sıfır piksel yok → sıfırlama okunur


def t5_dokunmama():
    import torch
    ihlal, sayim = [], {"rgb_tam": 0, "rgb_blok": 0, "ir_tam": 0, "ir_blok": 0, "temiz": 0}
    bos_ya_da_tam = 0
    for bi in range(150):
        once = _sentetik(16, 320, 320, tohum=bi)          # duman çözünürlüğü (küçük görüntüde 2×2 ızgara boş kalabilir)
        img = once.clone()
        (rt, rb, it, ib), bl, _ = E.adim(img, 5, 1, bi, 0.30, 0.5)
        for i in range(16):
            a, b = once[i], img[i]
            if rt[i]:
                sayim["rgb_tam"] += 1
                ok = bool((b[0:3] == 0).all()) and torch.equal(a[3], b[3])
            elif it[i]:
                sayim["ir_tam"] += 1
                ok = bool((b[3] == 0).all()) and torch.equal(a[0:3], b[0:3])
            elif rb[i] or ib[i]:
                m = bl[i][0]
                kan, diger = (slice(0, 3), slice(3, 4)) if rb[i] else (slice(3, 4), slice(0, 3))
                sayim["rgb_blok" if rb[i] else "ir_blok"] += 1
                ok = (torch.equal(b[diger], a[diger]) and bool((b[kan][:, m] == 0).all())
                      and torch.equal(b[kan][:, ~m], a[kan][:, ~m]))
                bos_ya_da_tam += int(not bool(m.any()) or bool(m.all()))
            else:
                sayim["temiz"] += 1
                ok = torch.equal(a, b)
            if not ok:
                ihlal.append((bi, i))
    return not ihlal and min(sayim.values()) > 0, {"sayim": sayim, "ihlal": ihlal[:5],
                                                     "blok_maskesi_bos_ya_da_tam_rapor": bos_ya_da_tam}


class _SahteDT:
    """Çatal DetectionTrainer'ının preprocess_batch sözleşmesi (uint8 → float/255) + MDTrainer/DilimTrainer'ın okuduğu alanlar."""

    def __init__(self, seed, epochs, nb, save_dir):
        self.args = SimpleNamespace(seed=seed)
        self.epoch, self.epochs, self.train_loader, self.save_dir = 0, epochs, [None] * nb, save_dir

    def preprocess_batch(self, batch):
        batch["img"] = batch["img"].float() / 255
        return batch


def t6_geriye_uyum():
    import torch
    # (a) adim(pay=0) ↔ H01 maskeler + modalite_dropout_uygula
    fark_a = 0
    for bi in range(1000):
        x = _sentetik(8, 32, 32, tohum=bi)
        y1, y2 = x.clone(), x.clone()
        m_rgb, m_ir, _ = h01.maskeler(8, bi % 3, bi // 50, bi, 0.30)
        h01.modalite_dropout_uygula(y1, m_rgb, m_ir)
        (rt, rb, it, ib), bl, _ = E.adim(y2, bi % 3, bi // 50, bi, 0.30, 0.0)
        fark_a += int(not torch.equal(y1, y2) or bool(rb.any()) or bool(ib.any()) or bool(bl))
    # (b) DilimTrainer(pay=0) ↔ MDTrainer, aynı sahte eğitici, 3 epoch × 6 batch (son batch 3 görüntü)
    with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
        MD = h01.mdtrainer_sinifi(_SahteDT, 0.30)
        DL0 = E.dilimtrainer_sinifi(_SahteDT, 0.30, 0.0)
        DL5 = E.dilimtrainer_sinifi(_SahteDT, 0.30, 0.5)
        tm, td = MD(0, 3, 6, t1), DL0(0, 3, 6, t2)
        with tempfile.TemporaryDirectory() as t3:
            t5 = DL5(0, 3, 6, t3)
            fark_b = esli_fark = esli_n = 0
            for ep in range(3):
                for o in (tm, td, t5):
                    o.epoch = ep
                for bi in range(6):
                    B = 8 if bi < 5 else 3
                    g = torch.Generator(); g.manual_seed(1000 * ep + bi)
                    ham = torch.randint(1, 256, (B, 4, 40, 40), generator=g, dtype=torch.uint8)
                    a = tm.preprocess_batch({"img": ham.clone()})["img"]
                    b = td.preprocess_batch({"img": ham.clone()})["img"]
                    c = t5.preprocess_batch({"img": ham.clone()})["img"]
                    fark_b += int(not torch.equal(a, b))
                    _, _, u = h01.maskeler(B, 0, ep, bi, 0.30)
                    rt, rb, it, ib = E.mod_maskeleri(u, 0.30, 0.5)
                    for i in range(B):
                        if not (rb[i] or ib[i]):
                            esli_n += 1
                            esli_fark += int(not torch.equal(a[i], c[i]))
            s1 = json.loads((Path(t1) / "md_sayim.json").read_text(encoding="utf-8"))["epochlar"]
            s2 = json.loads((Path(t2) / "md_sayim.json").read_text(encoding="utf-8"))["epochlar"]
            s5 = json.loads((Path(t3) / "md_sayim.json").read_text(encoding="utf-8"))["epochlar"]
    sayim_esit = all((s1[e]["rgb_sifir"], s1[e]["ir_sifir"], s1[e]["goruntu"]) == (s2[e]["rgb_sifir"], s2[e]["ir_sifir"], s2[e]["goruntu"])
                     and (s1[e]["rgb_sifir"], s1[e]["ir_sifir"]) == (s5[e]["rgb_sifir"], s5[e]["ir_sifir"]) for e in s1)
    ok = fark_a == 0 and fark_b == 0 and esli_fark == 0 and sayim_esit and len(s1) == 3
    return ok, {"adim_pay0_vs_h01_fark_batch": fark_a, "trainer_pay0_vs_MDTrainer_fark_batch": fark_b,
                "pay05_blok_olmayan_goruntu": esli_n, "pay05_blok_olmayan_h01den_farkli": esli_fark,
                "md_sayim_rgb_ir_esit": bool(sayim_esit), "md_sayim_ornek_pay05": s5.get("0")}


def t7_kuresel_rng():
    import numpy as np
    import torch
    with tempfile.TemporaryDirectory() as t:
        tr = E.dilimtrainer_sinifi(_SahteDT, 0.30, 0.5)(4, 1, 50, t)
        torch.manual_seed(123); np.random.seed(123); random.seed(123)
        once = (torch.random.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())
        for bi in range(50):
            tr.preprocess_batch({"img": torch.full((16, 4, 64, 64), 100, dtype=torch.uint8)})
        sonra = (torch.random.get_rng_state(), np.random.get_state()[1], random.getstate())
    ok = torch.equal(once[0], sonra[0]) and bool((once[1] == sonra[1]).all()) and once[2] == sonra[2]
    return ok, {"torch_ayni": bool(torch.equal(once[0], sonra[0])), "numpy_ayni": bool((once[1] == sonra[1]).all()),
                "random_ayni": once[2] == sonra[2]}


def t8_kod_bagimsizligi():
    import re
    kaynak = (BURADA / "egit.py").read_text(encoding="utf-8")
    ice = re.findall(r"^\s*(?:from\s+\S*bozulma\S*\s+import|import\s+\S*bozulma)", kaynak, flags=re.M)
    sm = sorted(m for m in sys.modules if "bozulma" in m.lower())
    return not ice and not sm, {"egit_py_bozulma_ice_aktarim": ice, "sys_modules_bozulma": sm}


def t9_kanal(veri):
    spec = importlib.util.spec_from_file_location("h01_birim_test", WS / "varyantlar" / "h01_modalite_dropout" / "birim_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.t2_kanal_kimligi(WS / "rakip" / "yolov11rgbt", veri)


def t10_duman(duman_dir):
    s = json.loads((duman_dir / "birim_sayim.json").read_text(encoding="utf-8"))
    v = json.loads((duman_dir / "birim_validator.json").read_text(encoding="utf-8"))
    beklenen_cagri = s.get("batch_epoch_basina", 0) * s.get("epochs", 0)
    gorseller = {p: (duman_dir / p).exists() for p in ("ilk_batch.png", "blok_ornek_batch.png")}
    g = max(1, s["goruntu"])
    ok = (not s["ihlal"] and s["ikisi"] == 0 and s["preprocess_batch_cagri"] == beklenen_cagri and s["kanal_sayisi"] == 4
          and not s["bozulma_sys_modules"] and not s["blok_oran_disi"] and s["rgb_blok"] + s["ir_blok"] > 0
          and v["cagri"] > 0 and v["rgb_tamamen_0"] == 0 and v["ir_tamamen_0"] == 0 and v["kanal_sayisi"] == 4
          and all(gorseller.values()) and "DilimTrainer" in s["trainer_mro"][0])
    return ok, {"egitim": {k: s[k] for k in ("goruntu", "rgb_tam", "rgb_blok", "ir_tam", "ir_blok", "ikisi", "bant",
                                              "preprocess_batch_cagri", "batch_epoch_basina", "epochs")},
                "oran": {k: round(s[k] / g, 4) for k in ("rgb_tam", "rgb_blok", "ir_tam", "ir_blok")},
                "ihlal_sayisi": len(s["ihlal"]), "ihlal_ilk": s["ihlal"][:5], "blok_oran_disi": s["blok_oran_disi"][:5],
                "bozulma_sys_modules_egitimde": s["bozulma_sys_modules"], "trainer_mro": s["trainer_mro"],
                "blok_ornek_ilk3": s["blok_ornek"][:3], "preprocess_cagri_beklenen": beklenen_cagri, "dogrulayici": v,
                "gorseller": gorseller}


def t11_metrics(run_dir):
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    ayar = json.loads((run_dir / "kosum_ayar.json").read_text(encoding="utf-8"))
    md = run_dir / "egitim" / "md_sayim.json"
    tur = ("val_map50_karartma_ort", "val_map50_paket_ort", "val_map50_gorulmemis_ort", "val_map50_ddil_ort",
           "val_map50_paket_p30_eksi_p50")
    sayac = ("md_goruntu_toplam", "md_oran_rgb_tam", "md_oran_rgb_blok", "md_oran_ir_tam", "md_oran_ir_blok", "md_oran_temiz",
             "md_ikisi_birden", "md_blok_piksel_orani_ort", "md_tam_genislik_bant_orani")
    ok = (m.get("param_sayisi") == PARAM and any(k.startswith("val_") for k in m) and not any(k.startswith("test") for k in m)
          and all(k in m for k in tur + sayac) and ayar.get("modalite_dropout") == 0.30
          and ayar.get("dilim", {}).get("pay") == 0.5 and ayar.get("egit_betigi") == "varyantlar/h05_dilim_dropout/egit.py"
          and md.exists() and m.get("md_ikisi_birden") == 0 and m.get("md_oran_rgb_blok", 0) > 0 and m.get("md_oran_ir_blok", 0) > 0
          and abs(m["md_oran_temiz"] + m["md_oran_rgb_tam"] + m["md_oran_rgb_blok"] + m["md_oran_ir_tam"] + m["md_oran_ir_blok"] - 1) < 1e-9)
    return ok, {"run_id": run_dir.name, "param_sayisi": m.get("param_sayisi"), "val_map50": m.get("val_map50"),
                "turetilmis": {k: m.get(k) for k in tur}, "sayaclar": {k: m.get(k) for k in sayac},
                "test_anahtari": [k for k in m if k.startswith("test")], "kosum_ayar_dilim": ayar.get("dilim"),
                "egit_betigi": ayar.get("egit_betigi"), "epoch_sure_sn": m.get("epoch_sure_sn")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, help="damgalı duman koşumu (T10/T11); yoksa atlanır")
    ap.add_argument("--duman-dir", default=str(BURADA / "duman"))
    ap.add_argument("--veri", default=str(WS / "data"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    duman = Path(a.duman_dir).resolve()
    S = {}
    g34 = {}

    def t3():
        g34["r"] = t3_t4_geometri()
        return g34["r"][0]
    testler = [("T1_ayni_u_esli_kume", t1_ayni_u), ("T2_oranlar", t2_oran), ("T3_blok_geometrisi", t3),
               ("T4_tam_genislik_bant", lambda: g34["r"][1]), ("T5_dokunmama", t5_dokunmama),
               ("T6_geriye_uyum_H01", t6_geriye_uyum), ("T7_kuresel_rng", t7_kuresel_rng),
               ("T8_kod_bagimsizligi", t8_kod_bagimsizligi), ("T9_kanal_kimligi", lambda: t9_kanal(Path(a.veri)))]
    if a.run_dir:
        testler += [("T10_duman_enstruman", lambda: t10_duman(duman)),
                    ("T11_duman_metrics", lambda: t11_metrics(Path(a.run_dir).resolve()))]
    for ad, f in testler:
        try:
            ok, d = f()
        except Exception as e:  # noqa: BLE001
            import traceback
            ok, d = False, {"hata": repr(e), "iz": traceback.format_exc()[-1500:]}
        S[ad] = {"gecti": bool(ok), **d}
        print(f"{ad:<24} {'GEÇTİ' if ok else 'KALDI'}  {json.dumps(d, ensure_ascii=False, default=str)[:700]}")
    S["hepsi_gecti"] = all(v["gecti"] for v in S.values() if isinstance(v, dict))
    S["n_test"] = sum(1 for v in S.values() if isinstance(v, dict))
    duman.mkdir(parents=True, exist_ok=True)
    (duman / "birim_test_sonuc.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("SONUÇ:", f"HEPSİ GEÇTİ ({S['n_test']}/{S['n_test']})" if S["hepsi_gecti"] else "KALAN VAR", "→", duman / "birim_test_sonuc.json")
    return 0 if S["hepsi_gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
