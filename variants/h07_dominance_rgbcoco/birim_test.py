# -*- coding: utf-8 -*-
"""H07 birim testleri (kart H07.md 'Duman birim testleri'; GTX 1650 / CPU).
Sentetik (eğitimsiz; çatalın DetectionModel'i, yaml yolov8n-RGBT-midfusion, nc 6):
 (1) katman 2–10'un BÜTÜN tensörleri yolov8n.pt model.0–8 ile bit-bit aynı (BN running_mean/var, num_batches_tracked dahil)
 (2) katman 0–1 ve 11–37'nin bütün tensörleri, aynı seed'de kurulmuş ebeveyn (sıfırdan) modelinin başlangıç tensörleriyle bit-bit aynı
     (IR dalı rastgele başlangıcı değişmedi); yükleme küresel RNG'yi tüketmez
 (4) yalnız RGB girdisiyle (eval) RGB dalının katman-10 çıktısı = yolov8n.pt omurgasının aynı girdideki katman-8 çıktısı
     (kanal sırası 0:3 = RGB; IR kanalı değeri RGB dalını etkilemez)
 (5) param_sayisi 4.362.434 (BN kaynaşık; ebeveynle aynı) · eşleşmeyen/kullanılmayan anahtarlar raporu
 (T) tanı kolu (RGB-only, standart aktarım): aktarılan / atlanan anahtarlar (yalnız Detect sınıf konvları atlanmalı)
Duman karşılaştırmaları (--duman-*): (3) Kol D md_sayim.json ↔ H01 yerel dumanı bayt-aynı, train_batch* bayt-aynı (preprocess
 ve küresel RNG akışı H01 ile aynı); Kol N train_batch* ↔ taban yerel dumanı bayt-aynı; h07_yukleme.json denetimleri.
Kullanım: env/.venv/Scripts/python.exe variants/h07_dominance_rgbcoco/birim_test.py [--duman-n RUN --duman-taban RUN
          --duman-d RUN --duman-h01 RUN --duman-tani RUN]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
REPO = WS / "baselines" / "yolov11rgbt"
sys.path.insert(0, str(WS))
sys.path.insert(0, str(REPO))


def h(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def main():
    ap = argparse.ArgumentParser()
    for k in ("n", "taban", "d", "h01", "tani"):
        ap.add_argument(f"--duman-{k}", default=None)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import torch
    import ultralytics
    assert str(Path(ultralytics.__file__).resolve()).startswith(str(REPO.resolve())), ultralytics.__file__
    from ultralytics.nn.tasks import DetectionModel
    from variants.h07_dominance_rgbcoco import egit as E
    S = {}
    yaml_d = str(REPO / "ultralytics/cfg/models/v8-RGBT/yolov8n-RGBT-midfusion.yaml")
    yaml_r = str(REPO / "ultralytics/cfg/models/v8/yolov8n.yaml")
    coco, yol = E.coco_modeli()
    csd = coco.state_dict()

    def kur(yaml, seed=0):
        torch.manual_seed(seed)
        return DetectionModel(yaml, nc=6, verbose=False)
    ebeveyn = kur(yaml_d)
    model = kur(yaml_d)
    rng = torch.random.get_rng_state().clone()
    rapor = E.rgb_dalina_yukle(model, coco)
    S["rng_tuketilmedi"] = bool(torch.equal(rng, torch.random.get_rng_state()))
    msd, esd = model.state_dict(), ebeveyn.state_dict()
    rgb = [k for k in msd if E._katman(k) in E.RGB_DAL]
    S["1_rgb_dal_bit_esit_coco"] = all(torch.equal(msd[k], csd["model.%d.%s" % (E._katman(k) - 2, k.split(".", 2)[2])].to(msd[k].dtype))
                                       for k in rgb) and len(rgb) == rapor["yuklenen_tensor"]
    S["1_bn_istatistik_dahil"] = sum(1 for k in rgb if k.endswith(("running_mean", "running_var", "num_batches_tracked")))
    S["1_rgb_dal_ebeveynden_farkli"] = sum(1 for k in rgb if not torch.equal(msd[k], esd[k]))
    diger = [k for k in msd if k not in rgb]
    S["2_diger_bit_esit_ebeveyn"] = all(torch.equal(msd[k], esd[k]) for k in diger)
    S["2_diger_katmanlar"] = sorted({E._katman(k) for k in diger if E._katman(k) is not None})
    S["2_diger_tensor_sayisi"] = len(diger)
    # (4) RGB-only girdide katman-10 çıktısı = COCO katman-8
    model.eval(); coco.eval()
    g = torch.Generator().manual_seed(7)
    x = torch.rand(2, 4, 128, 160, generator=g)
    cikti = {}
    hk = model.model[10].register_forward_hook(lambda m, i, o: cikti.__setitem__("d", o.detach()))
    hc = coco.model[8].register_forward_hook(lambda m, i, o: cikti.__setitem__("c", o.detach()))
    with torch.no_grad():
        model(x); d1 = cikti["d"].clone()
        x2 = x.clone(); x2[:, 3] = torch.rand(2, 128, 160, generator=g)
        model(x2); d2 = cikti["d"].clone()
        coco(x[:, :3])
    hk.remove(); hc.remove()
    S["4_rgb_dal_cikti_esit_coco_k8_maksfark"] = float((d1 - cikti["c"]).abs().max())
    S["4_rgb_dal_cikti_esit"] = S["4_rgb_dal_cikti_esit_coco_k8_maksfark"] < 1e-5
    S["4_ir_kanali_rgb_dalini_etkilemez"] = bool(torch.equal(d1, d2))
    # ters kanal sırası (BGR) farklı çıktı vermeli → test gerçekten kanal sırasını ayırt ediyor
    hc = coco.model[8].register_forward_hook(lambda m, i, o: cikti.__setitem__("c", o.detach()))
    with torch.no_grad():
        coco(x[:, [2, 1, 0]])
    hc.remove()
    S["4_kanal_sirasi_ayirt_edici"] = float((d1 - cikti["c"]).abs().max()) > 1e-3
    fz = kur(yaml_d); E.rgb_dalina_yukle(fz, coco); fz.fuse()
    S["5_param_kaynasik"] = int(sum(p.numel() for p in fz.parameters()))
    S["5_param_dogru"] = S["5_param_kaynasik"] == 4362434
    S["5_yukleme_raporu"] = {k: rapor[k] for k in ("yuklenen_tensor", "rgb_dal_tensor", "katmanlar", "coco_kullanilmayan_anahtar",
                                                    "coco_kullanilmayan_katmanlar", "bit_esit_kopya", "toplam_tensor")}
    # (T) tanı kolu
    r = kur(yaml_r)
    rt = E.standart_yukle(r, coco)
    S["T_tani_aktarilan"] = rt["yuklenen_tensor"]; S["T_tani_toplam"] = rt["toplam_tensor"]
    S["T_tani_atlanan"] = rt["atlanan_anahtar"]
    # Detect sınıf dalı cv3'ün gizli genişliği c3 = max(ch0, min(nc, 100)): nc 80 → 80, nc 6 → 64 → dalın TAMAMI şekil
    # uyuşmazlığıyla atlanır (Ultralytics standart davranışı); başka hiçbir tensör atlanmamalı
    S["T_yalniz_sinif_dali_atlandi"] = bool(rt["atlanan_anahtar"]) and all(k.startswith("model.22.cv3.") for k in rt["atlanan_anahtar"])
    S["agirlik_sha256"] = E.CA.sha(yol); S["pin_ok"] = S["agirlik_sha256"] == E.CA.SHA256
    # duman karşılaştırmaları
    tb = [f"train_batch{i}{e}.jpg" for i in range(3) for e in ("", "_ir")]
    if a.duman_d and a.duman_h01:
        D, H = Path(a.duman_d) / "egitim", Path(a.duman_h01) / "egitim"
        S["3_kolD_md_sayim_bayt_h01"] = h(D / "md_sayim.json") == h(H / "md_sayim.json") is not None
        S["3_kolD_train_batch_bayt_h01"] = all(h(D / f) == h(H / f) and h(D / f) for f in tb)
        md = json.loads((Path(a.duman_d) / "metrics.json").read_text(encoding="utf-8"))
        S["3_kolD_yukleme"] = md.get("h07_yuklenen_tensor") == rapor["yuklenen_tensor"] and md.get("h07_agirlik_pin_ok") == 1
    if a.duman_n and a.duman_taban:
        N, T = Path(a.duman_n) / "egitim", Path(a.duman_taban) / "egitim"
        S["kolN_train_batch_bayt_taban"] = all(h(N / f) == h(T / f) and h(N / f) for f in tb)
        mn = json.loads((Path(a.duman_n) / "metrics.json").read_text(encoding="utf-8"))
        S["kolN_yukleme"] = mn.get("h07_yuklenen_tensor") == rapor["yuklenen_tensor"] and mn.get("h07_agirlik_pin_ok") == 1 \
            and mn.get("param_sayisi") == 4362434 and "val_baskinlik_D" in mn
    if a.duman_tani:
        mt = json.loads((Path(a.duman_tani) / "metrics.json").read_text(encoding="utf-8"))
        S["tani_yukleme"] = mt.get("h07_yuklenen_tensor") == rt["yuklenen_tensor"] and mt.get("h07_agirlik_pin_ok") == 1
    S["gecti"] = all(v for k, v in S.items() if isinstance(v, bool))
    (BURADA / "smoke").mkdir(exist_ok=True)
    (BURADA / "smoke" / "birim_test_sonuc.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(S, ensure_ascii=False, indent=1))
    return 0 if S["gecti"] else 1


if __name__ == "__main__":
    sys.exit(main())
