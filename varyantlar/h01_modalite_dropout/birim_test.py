# -*- coding: utf-8 -*-
"""H01 birim testi — dropout doğru kanalları, doğru oranlarda, yalnız eğitimde mi sıfırlıyor?

T1 oran (sentetik, 200.000 görüntü = 25.000 batch × 8): RGB ≈ 0.15, IR ≈ 0.15, ikisi birden = 0; tekrar üretilebilirlik
   (aynı (seed, epoch, batch) → aynı maske; farklı seed → farklı maske); doğru kanallar (sentetik tensörde).
T2 kanal kimliği (çatalın KENDİ fonksiyonları): BaseDataset._merge_channels + Format._format_img gerçek bir duman
   görüntü çiftine uygulanır → tensör kanal 0,1,2 = R,G,B (görünür PNG), kanal 3 = IR PNG (bayt eşit).
T3 duman enstrümanı (H01_DUMAN_DIR ile koşulmuş damgalı duman): birim_sayim.json değişmez ihlali yok, preprocess_batch
   çağrı sayısı = batch/epoch × epoch; birim_validator.json: doğrulamada hiçbir görüntüde modalite tamamen 0 değil.
T4 duman metrics.json: param_sayisi = 4.362.434, val_ anahtarları var, test_ anahtarı yok, türetilmiş alanlar var.
Çıktı: duman/birim_test_sonuc.json (+ ekrana özet). Çıkış 0 = hepsi geçti.

Kullanım: python varyantlar/h01_modalite_dropout/birim_test.py [--run-dir runs/<duman run>] [--duman-dir varyantlar/h01_modalite_dropout/duman]
"""
import argparse
import json
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
sys.path.insert(0, str(BURADA))
from egit import maskeler, modalite_dropout_uygula, tohum  # noqa: E402

PARAM = 4362434


def t1_oran():
    import torch
    n_b, B = 25000, 8
    say = {"goruntu": 0, "rgb": 0, "ir": 0, "ikisi": 0}
    for bi in range(n_b):
        m_rgb, m_ir, _ = maskeler(B, 0, bi // 1000, bi % 1000, 0.30)
        say["goruntu"] += B; say["rgb"] += int(m_rgb.sum()); say["ir"] += int(m_ir.sum()); say["ikisi"] += int((m_rgb & m_ir).sum())
    o_rgb, o_ir = say["rgb"] / say["goruntu"], say["ir"] / say["goruntu"]
    a1, _, _ = maskeler(64, 3, 5, 7, 0.30)
    a2, _, _ = maskeler(64, 3, 5, 7, 0.30)
    a3, _, _ = maskeler(64, 4, 5, 7, 0.30)
    # sentetik tensör: her kanal kendi indeksi+1 → hangi kanalın sıfırlandığı okunur
    img = torch.arange(1, 5, dtype=torch.float32).view(1, 4, 1, 1).repeat(6, 1, 3, 3)
    m_rgb = torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.bool)
    m_ir = torch.tensor([0, 1, 0, 0, 1, 0], dtype=torch.bool)
    modalite_dropout_uygula(img, m_rgb, m_ir)
    kanal_ok = (img[m_rgb, 0:3].abs().sum() == 0 and bool((img[m_rgb, 3] == 4).all())
                and img[m_ir, 3].abs().sum() == 0 and bool((img[m_ir, 0:3] == torch.tensor([1., 2., 3.]).view(3, 1, 1)).all())
                and bool((img[~(m_rgb | m_ir)] == torch.arange(1, 5, dtype=torch.float32).view(4, 1, 1)).all()))
    ok = (abs(o_rgb - 0.15) < 0.005 and abs(o_ir - 0.15) < 0.005 and say["ikisi"] == 0 and torch.equal(a1, a2)
          and not torch.equal(a1, a3) and kanal_ok)
    return ok, {"goruntu": say["goruntu"], "rgb_sifir": say["rgb"], "ir_sifir": say["ir"], "ikisi": say["ikisi"],
                "oran_rgb": round(o_rgb, 4), "oran_ir": round(o_ir, 4), "oran_toplam": round(o_rgb + o_ir, 4),
                "tekrar_uretilebilir": bool(torch.equal(a1, a2)), "farkli_seed_farkli": not torch.equal(a1, a3),
                "sentetik_kanal_dogru": bool(kanal_ok), "ornek_tohum_s0_e0_b0": tohum(0, 0, 0)}


def t2_kanal_kimligi(repo, veri):
    import cv2
    import numpy as np
    sys.path.insert(0, str(repo))
    from ultralytics.data.base import BaseDataset
    from ultralytics.data.augment import Format
    vis_dir = veri / "m3fd_duman" / "train" / "images_rgb"
    dosya = sorted(vis_dir.glob("*.png"))[0]
    ir_dosya = veri / "m3fd_duman" / "train" / "images_ir" / dosya.name
    if not ir_dosya.exists():
        aday = sorted((veri / "m3fd_duman" / "train").glob(f"*/{dosya.name}"))
        ir_dosya = next((p for p in aday if p.parent != vis_dir and "ir" in p.parent.name.lower()), ir_dosya)
    vis = cv2.imdecode(np.fromfile(str(dosya), np.uint8), cv2.IMREAD_COLOR)            # BGR (çatal imread ile aynı)
    ir = cv2.imdecode(np.fromfile(str(ir_dosya), np.uint8), cv2.IMREAD_GRAYSCALE)
    birlesik = BaseDataset._merge_channels(None, vis, ir)                              # çatal: (B, G, R, IR)
    t = Format()._format_img(birlesik).numpy()                                          # çatal: tensör kanalları
    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    esit = {"k0_R": bool(np.array_equal(t[0], rgb[..., 0])), "k1_G": bool(np.array_equal(t[1], rgb[..., 1])),
            "k2_B": bool(np.array_equal(t[2], rgb[..., 2])), "k3_IR": bool(np.array_equal(t[3], ir)),
            "k3_IR_degil_gri": not bool(np.array_equal(t[3], cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)))}
    return all(esit.values()), {"gorunur": str(dosya.relative_to(veri)), "ir": str(ir_dosya.relative_to(veri)),
                                "tensor_sekli": list(t.shape), **esit}


def t3_duman(duman_dir):
    s = json.loads((duman_dir / "birim_sayim.json").read_text(encoding="utf-8"))
    v = json.loads((duman_dir / "birim_validator.json").read_text(encoding="utf-8"))
    beklenen_cagri = s.get("batch_epoch_basina", 0) * s.get("epochs", 0)
    ok = (not s["ihlal"] and s["ikisi"] == 0 and s["preprocess_batch_cagri"] == beklenen_cagri and s["kanal_sayisi"] == 4
          and v["cagri"] > 0 and v["rgb_tamamen_0"] == 0 and v["ir_tamamen_0"] == 0 and v["kanal_sayisi"] == 4
          and (duman_dir / "ilk_batch.png").exists())
    return ok, {"egitim": {k: s[k] for k in ("goruntu", "rgb_sifir", "ir_sifir", "ikisi", "preprocess_batch_cagri",
                                              "batch_epoch_basina", "epochs")},
                "oran_rgb": round(s["rgb_sifir"] / max(1, s["goruntu"]), 4),
                "oran_ir": round(s["ir_sifir"] / max(1, s["goruntu"]), 4),
                "ihlal_sayisi": len(s["ihlal"]), "ihlal_ilk": s["ihlal"][:5],
                "preprocess_cagri_beklenen": beklenen_cagri, "dogrulayici": v,
                "gorsel": str((duman_dir / "ilk_batch.png").relative_to(WS).as_posix())}


def t4_metrics(run_dir):
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    ayar = json.loads((run_dir / "kosum_ayar.json").read_text(encoding="utf-8"))
    md = run_dir / "egitim" / "md_sayim.json"
    tur = ("val_map50_karartma_ort", "val_map50_paket_ort", "val_map50_gorulmemis_ort", "val_map50_ddil_ort")
    ok = (m.get("param_sayisi") == PARAM and any(k.startswith("val_") for k in m) and not any(k.startswith("test") for k in m)
          and all(k in m for k in tur) and ayar.get("modalite_dropout") == 0.30 and md.exists())
    return ok, {"run_id": run_dir.name, "param_sayisi": m.get("param_sayisi"), "val_map50": m.get("val_map50"),
                "turetilmis": {k: m.get(k) for k in tur}, "test_anahtari": [k for k in m if k.startswith("test")],
                "kosum_ayar_modalite_dropout": ayar.get("modalite_dropout"),
                "md_sayim": json.loads(md.read_text(encoding="utf-8")) if md.exists() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, help="damgalı duman koşumu (T4); yoksa T4 atlanır")
    ap.add_argument("--duman-dir", default=str(BURADA / "duman"))
    ap.add_argument("--veri", default=str(WS / "data"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    duman = Path(a.duman_dir).resolve()
    S = {}
    for ad, f in (("T1_oran", t1_oran), ("T2_kanal_kimligi", lambda: t2_kanal_kimligi(WS / "rakip" / "yolov11rgbt", Path(a.veri))),
                  ("T3_duman_enstruman", lambda: t3_duman(duman)),
                  ("T4_duman_metrics", (lambda: t4_metrics(Path(a.run_dir).resolve())) if a.run_dir else None)):
        if f is None:
            continue
        try:
            ok, d = f()
        except Exception as e:  # noqa: BLE001
            ok, d = False, {"hata": repr(e)}
        S[ad] = {"gecti": ok, **d}
        print(f"{ad:<20} {'GEÇTİ' if ok else 'KALDI'}  {json.dumps(d, ensure_ascii=False)[:600]}")
    S["hepsi_gecti"] = all(v["gecti"] for v in S.values() if isinstance(v, dict))
    duman.mkdir(parents=True, exist_ok=True)
    (duman / "birim_test_sonuc.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SONUÇ:", "HEPSİ GEÇTİ" if S["hepsi_gecti"] else "KALAN VAR", "→", duman / "birim_test_sonuc.json")
    return 0 if S["hepsi_gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
