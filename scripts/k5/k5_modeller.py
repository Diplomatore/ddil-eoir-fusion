# -*- coding: utf-8 -*-
"""K5 FİNALİST KAYDI (makine okur) — results/k5-finalistler.md ile birebir; test kilidi açılmadan ÖNCE donduruldu (2026-12-09).
Listede olmayan model teste GİREMEZ (k5_degerlendir.py anahtarı burada arar). Sonradan EKLEME YOK; değişiklik = yeni sürüm +
gerekçe (k5-finalistler.md 'Değişiklik günlüğü') ve kilit belirteci yeniden üretilir (finalist sha256 değişir).

Anahtar = <model>_s<seed>. agirlik = WS'ye göreli yol (Colab'da KOK'a göreli, aynı ağaç). run None → 'bul' kuralıyla çözülür
(H05 s1/s2: k4-h05b Colab'da koşuyor; kimlik kuralı önceden: varyant + seed + kuyruk ailesi + rc=0, tek eşleşme şart).
"""
H02_MODUL = "variants.h02_spatial_gate.moduller"
SURUM = "k5-finalist-v1b (2026-12-09 ~14:30: OOD katman B kapsam dışı; model × seed listesi aynı)"


def _m(run, rakip, model, seed, grup, agirlik="best.pt", ek_modul=None, bul=None, ood=True, senaryo_kumesi="ana"):
    return {"run": run, "rakip": rakip, "model": model, "seed": seed, "grup": grup, "agirlik_dosya": agirlik,
            "ek_modul": ek_modul, "bul": bul, "ood": ood, "senaryo_kumesi": senaryo_kumesi}


# senaryo kümeleri (M3FD test): ana = 9 · dolgu = ana + H11 4 (gri/satır) · tam = dolgu + H14 2 (zaman)
SENARYO_KUMELERI = {
    "ana": ["temiz", "rgb_karartma", "ir_karartma", "paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik", "sis",
            "ir_kontrast_kaybi"],
    "dolgu": ["paket_kaybi_p30_gri", "paket_kaybi_p50_gri", "paket_kaybi_p30_satir", "paket_kaybi_p50_satir"],
    "zaman": ["paket_kaybi_p30_zaman", "paket_kaybi_p50_zaman"],
}


def senaryolar(kume):
    S = SENARYO_KUMELERI
    return {"ana": S["ana"], "dolgu": S["ana"] + S["dolgu"], "tam": S["ana"] + S["dolgu"] + S["zaman"]}[kume]


MODELLER = {}
for s, (d, r, i, h) in enumerate([
        ("20261206-145017_yolov8_dual_s0", "20261206-133058_yolov8_rgb_s0", "20261206-141059_yolov8_ir_s0", "20261207-044840_yolov8_dual_md_s0"),
        ("20261206-170559_yolov8_dual_s1", "20261206-154644_yolov8_rgb_s1", "20261206-162645_yolov8_ir_s1", "20261207-054530_yolov8_dual_md_s1"),
        ("20261206-192142_yolov8_dual_s2", "20261206-180202_yolov8_rgb_s2", "20261206-184217_yolov8_ir_s2", "20261207-064208_yolov8_dual_md_s2")]):
    MODELLER[f"dual_s{s}"] = _m(d, "yolov8_dual", "dual", s, "taban", senaryo_kumesi="tam")
    MODELLER[f"rgb_s{s}"] = _m(r, "yolov8_rgb", "rgb", s, "tek_modalite", senaryo_kumesi="tam")
    MODELLER[f"ir_s{s}"] = _m(i, "yolov8_ir", "ir", s, "tek_modalite", senaryo_kumesi="tam")
    MODELLER[f"h01_s{s}"] = _m(h, "yolov8_dual", "h01", s, "H01", senaryo_kumesi="tam")
for s, run in enumerate(["20261208-051836_yolov8_dual_kapi_s0", "20261208-121144_yolov8_dual_kapi_s1", "20261208-131106_yolov8_dual_kapi_s2"]):
    MODELLER[f"h02_s{s}"] = _m(run, "yolov8_dual", "h02", s, "H02_negatif", ek_modul=H02_MODUL, senaryo_kumesi="dolgu", ood=False)
MODELLER["h05_s0"] = _m("20261208-100019_yolov8_dual_md_dilim_s0", "yolov8_dual", "h05", 0, "H05_negatif", senaryo_kumesi="dolgu", ood=False)
for s in (1, 2):
    MODELLER[f"h05_s{s}"] = _m(None, "yolov8_dual", "h05", s, "H05_negatif", senaryo_kumesi="dolgu", ood=False,
                               bul={"varyant": "yolov8_dual_md_dilim", "seed": s, "kuyruk_aile": "k4-h05b"})
for s, (n, dd, t) in enumerate([
        ("20261208-210145_yolov8_dual_rgbcoco_s0", "20261209-014541_yolov8_dual_rgbcoco_md_s0", "20261208-234737_yolov8_rgb_coco_s0"),
        ("20261208-215730_yolov8_dual_rgbcoco_s1", "20261209-043907_yolov8_dual_rgbcoco_md_s1", "20261209-002655_yolov8_rgb_coco_s1"),
        ("20261208-225228_yolov8_dual_rgbcoco_s2", "20261209-053808_yolov8_dual_rgbcoco_md_s2", "20261209-010612_yolov8_rgb_coco_s2")]):
    MODELLER[f"h07N_s{s}"] = _m(n, "yolov8_dual", "h07N", s, "H07", ood=False)   # OOD kapsam dışı (şef 2026-12-09 ~14:30)
    MODELLER[f"h07D_s{s}"] = _m(dd, "yolov8_dual", "h07D", s, "H07", ood=False)
    MODELLER[f"h07tani_s{s}"] = _m(t, "yolov8_rgb", "h07tani", s, "H07_tani", ood=False)
for s, (c, a_, b_) in enumerate([
        ("20261207-081613_cft_s0", "20261207-220321_cft_ft20_md_s0", "20261207-230312_cft_ft20_s0"),
        ("20261207-124014_cft_s1", "20261208-000219_cft_ft20_md_s1", "20261208-010208_cft_ft20_s1"),
        ("20261207-170535_cft_s2", "20261208-020110_cft_ft20_md_s2", "20261208-030047_cft_ft20_s2")]):
    MODELLER[f"cft_s{s}"] = _m(c, "cft", "cft", s, "CFT_taban")
    MODELLER[f"kolA_s{s}"] = _m(a_, "cft", "kolA", s, "H04", agirlik="last.pt", senaryo_kumesi="dolgu")
    MODELLER[f"kolB_s{s}"] = _m(b_, "cft", "kolB", s, "H04", agirlik="last.pt", senaryo_kumesi="dolgu")

# D5 (H04 kartı 'Ağırlık seçim kuralı' ikincil satırı): YALNIZ VAL'de (k5-d5-val), TESTE GİRMEZ (k5-finalistler.md §D5)
D5_VAL = {f"{k}_best": {**v, "agirlik_dosya": "best.pt", "agirlik_klasor": "weights_ikincil", "grup": "H04_D5_val", "ood": False}
          for k, v in MODELLER.items() if v["model"] in ("kolA", "kolB")}

# K5 ek koşulları (aynı finalistler, ayrı satırlar):
KAHIN = {"modeller": ["h01", "dual"], "kollar": ["noop", "K0"], "seedler": [0, 1, 2]}            # H13 yan bilgi satırı
KODEK = {"modeller": ["dual", "h01", "rgb", "ir", "kolA", "kolB"], "seedler": [0, 1, 2],   # H15 birincil (H01|dual, GF) + ikincil (Kol A|B); CFT taban testte YOK (süre; val satırı tanı)
         "ek": ["h05_s0"], "kahin": {"kollar": ["K0"], "seedler": [0, 1, 2]},
         "senaryolar": ["kodek_temiz", "kodek_p30_U", "kodek_p50_U", "kodek_p30_Z", "kodek_p50_Z", "kodek_p30_sifir", "kodek_p50_sifir"]}
DAMSDET = {"run": None, "rakip": "damsdet", "agirlik": "baselines/agirliklar/damsdet/m3fd_best_model.pdparams",
           "agirlik_sha256": "e1a37c649d69437d3a35c545db395fdd02e18b94a8e40f0ebc70237b2a7624d3"}
OOD_VERI = ["llvip", "flir"]


def agirlik_yolu(M, kok):
    from pathlib import Path
    kok = Path(kok)
    run = M["run"] or bul(M, kok)
    return kok / "runs" / run / "egitim" / M.get("agirlik_klasor", "weights") / M["agirlik_dosya"], run


def bul(M, kok):
    """run None (H05 s1/s2) → runs/*/config.json varyant+seed+kuyruk ailesi, .done rc=0; TEK eşleşme şart."""
    import json
    from pathlib import Path
    B = M["bul"]
    aday = []
    for d in Path(kok, "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = json.loads(c.read_text(encoding="utf-8")), json.loads(dn.read_text(encoding="utf-8"))
        if (cj.get("varyant") == B["varyant"] and str(cj.get("seed")) == str(B["seed"]) and dj.get("rc") == 0
                and str(cj.get("kuyruk", "")).startswith(B["kuyruk_aile"])):
            aday.append(d.name)
    if len(aday) != 1:
        raise SystemExit(f"bul: {B} için {len(aday)} eşleşme ({aday}) — tek olmalı (k4-h05b bitmedi ya da zip yerele işlenmedi)")
    return aday[0]
