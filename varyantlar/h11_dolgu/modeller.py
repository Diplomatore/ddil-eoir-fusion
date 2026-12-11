# -*- coding: utf-8 -*-
"""H11 model kaydı (kart 'Ebeveyn' satırı AYNEN). Anahtar = <model>_s<seed>. Kuyruk satırları, ağırlık kopyalayıcı ve
özet bu tek kaynaktan okur. Ağırlık dosyası = koşumun kendi eval_ozet.json'ındaki 'agirlik' adı (H04 kolları: last.pt)."""

H02_MODUL = "varyantlar.h02_uzamsal_kapi.moduller"


def _m(run, rakip, model, seed, dalga, ek_modul=None):
    return {"run": run, "rakip": rakip, "model": model, "seed": seed, "dalga": dalga, "ek_modul": ek_modul}


MODELLER = {
    # Dalga 1 (öncelikli, şef)
    "h05_s0": _m("20261208-100019_yolov8_dual_md_dilim_s0", "yolov8_dual", "h05", 0, 1),
    "h01_s0": _m("20261207-044840_yolov8_dual_md_s0", "yolov8_dual", "h01", 0, 1),
    # Dalga 2
    "h01_s1": _m("20261207-054530_yolov8_dual_md_s1", "yolov8_dual", "h01", 1, 2),
    "h01_s2": _m("20261207-064208_yolov8_dual_md_s2", "yolov8_dual", "h01", 2, 2),
    "dual_s0": _m("20261206-145017_yolov8_dual_s0", "yolov8_dual", "dual", 0, 2),
    "dual_s1": _m("20261206-170559_yolov8_dual_s1", "yolov8_dual", "dual", 1, 2),
    "dual_s2": _m("20261206-192142_yolov8_dual_s2", "yolov8_dual", "dual", 2, 2),
    "rgb_s0": _m("20261206-133058_yolov8_rgb_s0", "yolov8_rgb", "rgb", 0, 2),
    "rgb_s1": _m("20261206-154644_yolov8_rgb_s1", "yolov8_rgb", "rgb", 1, 2),
    "rgb_s2": _m("20261206-180202_yolov8_rgb_s2", "yolov8_rgb", "rgb", 2, 2),
    "ir_s0": _m("20261206-141059_yolov8_ir_s0", "yolov8_ir", "ir", 0, 2),
    "ir_s1": _m("20261206-162645_yolov8_ir_s1", "yolov8_ir", "ir", 1, 2),
    "ir_s2": _m("20261206-184217_yolov8_ir_s2", "yolov8_ir", "ir", 2, 2),
    "h02_s0": _m("20261208-051836_yolov8_dual_kapi_s0", "yolov8_dual", "h02", 0, 2, H02_MODUL),
    # Dalga 3 (gelince; koşum kimlikleri henüz yok): h05_s1/s2, h02_s1/s2, h06_s0–s2 → buraya eklenir
    "h05_s1": _m("20261209-071317_yolov8_dual_md_dilim_s1", "yolov8_dual", "h05", 1, 3),
    "h05_s2": _m("20261209-081111_yolov8_dual_md_dilim_s2", "yolov8_dual", "h05", 2, 3),
    # Dalga 4 (isteğe bağlı, yerel uzun; CFT 206 M, FP32)
    "cft_s0": _m("20261207-081613_cft_s0", "cft", "cft", 0, 4),
    "cft_s1": _m("20261207-124014_cft_s1", "cft", "cft", 1, 4),
    "cft_s2": _m("20261207-170535_cft_s2", "cft", "cft", 2, 4),
    "kolA_s0": _m("20261207-220321_cft_ft20_md_s0", "cft", "kolA", 0, 4),
    "kolA_s1": _m("20261208-000219_cft_ft20_md_s1", "cft", "kolA", 1, 4),
    "kolA_s2": _m("20261208-020110_cft_ft20_md_s2", "cft", "kolA", 2, 4),
    "kolB_s0": _m("20261207-230312_cft_ft20_s0", "cft", "kolB", 0, 4),
    "kolB_s1": _m("20261208-010208_cft_ft20_s1", "cft", "kolB", 1, 4),
    "kolB_s2": _m("20261208-030047_cft_ft20_s2", "cft", "kolB", 2, 4),
}
DALGALAR = {d: [k for k, v in MODELLER.items() if v["dalga"] == d] for d in (1, 2, 3, 4)}
