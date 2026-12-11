# -*- coding: utf-8 -*-
"""H15 ön-kayıt: queues/k4-h15.beklenti.json (ÖNCE) + queues/k4-h15.jsonl (SK/kuyruk.py ekle ile). Koşum BAŞLATMAZ.
Dosyalar varsa üzerine YAZMAZ (ön-kayıt; düzeltme yeni adla: k4-h15-v2).
Kullanım: PYTHONUTF8=1 env/.venv/Scripts/python.exe variants/h15_codec/kuyruk_uret.py [--ad k4-h15]"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
SK = WS / "tools"
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import h11_padding as H11  # noqa: E402
from modeller import MODELLER  # noqa: E402

PY = (WS / "env" / ".venv" / "Scripts" / "python.exe").as_posix()
BET = "scripts/analysis/h15_codec.py"
KURAL = json.dumps({"nan_kes": True, "sabit_sn": 600, "ilerleme_zorunlu_sn": 600}, separators=(",", ":"))
KART = WS / "hypotheses" / "H15.md"
SEN9 = "kodek_temiz,kodek_p30_U,kodek_p50_U,kodek_p30_Z,kodek_p50_Z,kodek_p30_sifir,kodek_p50_sifir,kodek_p30_Udb0,kodek_p50_Udb0"
SEN7 = "kodek_temiz,kodek_p30_U,kodek_p50_U,kodek_p30_Z,kodek_p50_Z,kodek_p30_sifir,kodek_p50_sifir"
TAVAN_A = 0.01


def oku(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def beklenti(ad):
    man = oku(WS / "data" / "kodek_onbellek" / "yolo" / "manifest.json")
    gy = oku(WS / "results" / "analysis" / "h15_goruntu_yolo.json")
    ref = {}
    for mo in ("h01", "dual"):
        d = H11.kosum_bul(WS, f"h11_{mo}_ref", 0)
        ref[mo] = (d.name, float(oku(d / "metrics.json")["val_map50__paket_kaybi_p50"]))
    kz = man["kol_z"]
    kA = "hypotheses/H15.md tavan (a): H01 s0 / dual s0 paket_kaybi_p50 (sıfır) yeniden değerlendirmesi H11 yerel refinden > 0.01 → KIRMIZI BAYRAK, DUR"
    kC = "hypotheses/H15.md tavan (c) (kart AYNEN): kayıp satırların ± 4 satır dışı kodek-temizle bit-eşit; kayıplı karede gizleme satırı; iki çalıştırma bit-eşit; girdi sha"
    integ = [
        {"tur": "ikincil_aralik", "metrik": "h15_esleme_ihlal", "alt": 0, "ust": 0,
         "kaynak": "tavan (b)/(c): değerlendirme anı eşleme (girdi sha, kayıp kümesi, düşmeyen modalite = kodek-temiz, kS şerit dışı = kodek-temiz, U ± 16 satır (deblok kaskadı erimi) dışı = kodek-temiz)"},
        {"tur": "ikincil_aralik", "metrik": "h15_tp_tutarsiz", "alt": 0, "ust": 0, "kaynak": "gözlem kancası denetimi (H11 deseni)"},
        {"tur": "ikincil_aralik", "metrik": "h13_f_ihlal", "alt": 0, "ust": 0, "kaynak": "H13 (f) uygulama denetimi (kâhin kolları)"},
        {"tur": "ikincil_aralik", "metrik": "h13_maske_hash_esit", "alt": 1, "ust": 1,
         "kaynak": "tavan (b): H13 maskesi U/Z/kS'de bayt-aynı (alınan bit akışından türetilen harita = düşürülen liste, KodekKaynak eşlemesi)"},
        {"tur": "ikincil_aralik", "metrik": "h13_esleme_ihlal", "alt": 0, "ust": 0, "kaynak": "H13 eşleme"},
        {"tur": "ikincil_aralik", "metrik": "h15_C", "alt": -3.0, "ust": 1.0,
         "kaynak": "tavan (d): C(M) = temiz_kT − temiz ∉ [−3.0, +1.0] (kart seed ortalaması der; tek seed'de aşım da DUR → İNCELE, eşik aynı)"},
        {"tur": "ikincil_aralik", "metrik": "h15_f_tutma_maks", "alt": 0.0, "ust": 0.95, "kaynak": "tavan (f): kodek p50 / temiz(M) > 0.95"},
        {"tur": "ikincil_aralik", "metrik": "h15_f_temiz_fark_maks", "alt": -100.0, "ust": -1.0, "kaynak": "tavan (f): kodek p50 > temiz(M) − 1.0"},
        {"tur": "ikincil_aralik", "metrik": "h15_f_p50_maks", "alt": 0.0, "ust": 31.0, "kaynak": "tavan (f): H01 + K0 p50 > 31.0 (H13 (d)); yalnız kâhin K0 s0"},
    ]
    B = {
        "_aciklama": (
            f"ÖN-KAYIT (deney-yürütücü, {datetime.now():%Y-%m-%d %H:%M}; H15.md mtime'ından SONRA, hiçbir h15 MODEL değerlendirmesi yokken; "
            "YOLO aşama-1 görüntü önbelleği + öz-testi foreground'da koşuldu, Kol Z seçimi aşağıda). YEREL kuyruk (GTX 1650 + CPU, 0 L4). "
            "Aşama 1 (CPU): YOLO kapısı (dogrula: önceden üretilmiş önbellek + h15_goruntu_yolo.json) + CFT önbelleği + CFT öz-testi — kart "
            "geçerlilik kapısı aşama 1: (b), (c), (d)-PSNR, (e), Kol Z. Aşama 2 (GPU): H01 s0 + dual s0 (9 senaryo) + tavan (a) sıfır p50 "
            "yeniden değerlendirmesi + kâhin K0 s0 — kapı (a), (d), (f). Aşama 3: geri kalan (YOLO → kâhin → CFT → isteğe bağlı); "
            "kurallar bilgi amaçlı. Sonucun yönü durdurmaz (kart): yon_vs / tavan(yön) kuralı YOK; bantlar yalnız ön-kayıt kopyası. "
            "Etiketler, (g) ve blok-bootstrap `h15_codec.py ozet` ile (n = 3). "
            "BİLİNEN AÇIK İNCELE (aşama 1, YOLO, koşumdan önce ölçüldü): kartın AYNEN (c) ± 4 ölçüsü 840 kayıplı karenin 684'ünde tutmuyor "
            "(fark ≤ 3 gri düzey, kayıp satırdan +7 satıra kadar; deblok kapalıyken 0 ihlal → H.264 döngü-içi deblok kaskadı) ve (e) U p30 "
            "0.312, Z p30/p50 0.389/0.363 > 0.30 (sızıntı yapamayan S dolgusu aynı ölçüde 0.281/0.241 → düz bölge etkisi). Eşikler "
            "GEVŞETİLMEDİ: h15_bayrak_c / h15_bayrak_e kuralları kart AYNEN, kapı bu haliyle aşama 1'de DURUR. Şef İNCELE kararı (kapatma "
            "gerekçesi ya da H15b) olmadan aşama 2'ye geçilmez; kapatılırsa yeni kuyruk adıyla (k4-h15-v2) ve kaynaklı beklenti ile."),
        "kart": "hypotheses/H15.md",
        "kart_mtime": datetime.fromtimestamp(KART.stat().st_mtime).isoformat(timespec="seconds"),
        "metrik": "h15_ana",
        "metrik_tanim": ("aşama 1 satırları: 1 = yapısal kapı temiz (ffmpeg sha, kayıt sha, önbellek ihlali yok, öz-test (b)/(c)-yapısal/(d)-PSNR/(e) "
                         "temiz, deblok-kapalı denetim 0, Kol Z = beklenti, tam val); model satırları: paket_U = ort(p30_U, p50_U) mAP50; "
                         "sıfır-ref satırları: paket_kaybi_p50 mAP50"),
        "yon": "max",
        "kol_z": {"secim": kz["secim"], "gerekce": kz["gerekce"], "kaynak": "data/kodek_onbellek/yolo/manifest.json (val 420, aşama 1)",
                  "zamansal_pay_Za": kz["istatistik"]["Za"]["pay"], "zamansal_pay_Zb": kz["istatistik"]["Zb"]["pay"],
                  "esik": kz["esik"], "zamansal_mae_esik": kz["zamansal_mae_esik"],
                  "not": ("Kart karar ağacı AYNEN (Z-a ≥ 0.5 → Z-a). Duman alt kümesinde (30 kare) Z-b çıkmıştı; karar val 420'nin ölçümüdür. "
                          "Teşhis (karar dışı): Z-a'da kayıp satırları Kol U ile bit-eşit olan kare payı (ilk kareler hariç) 0.446 → karelerin "
                          "≈ %55'inde kod çözücü zamansal gizleme seçti. CFT önbelleği aynı seçimle (--z-secim Z-a) üretilir; kendi ağacı kayda geçer.")},
        "kart_beklenti_bantlari": {
            "_not": "Kartın 'Beklenen etki' bantları — KURAL DEĞİL (kart: sonucun yönü durdurmaz); tahlilci için ön-kayıt kopyası.",
            "C": [-2.0, 0.3], "C_merkez": -0.6, "PSNR_Y_RGB": [36, 44], "PSNR_Y_IR": [38, 46],
            "bayt_kayip_p30": [0.22, 0.40], "bayt_kayip_p50": [0.40, 0.60], "dilim_basi_paket": [1, 3],
            "D_U": {"dual": [2, 9], "rgb": [1, 5], "ir": [-0.5, 4], "kolB": [1.5, 7.5], "h01": [0.5, 6], "kolA": [0, 4.5], "GF": [-1, 3]},
            "D_U_pozitif_en_az": "18 zorunlu model-seed'in ≥ 15'i",
            "Delta_U_H01_dual": [1.4, 5.4], "Delta_U_merkez": 3.1, "R_U_H01_dual": [0.25, 0.95], "R_U_merkez": 0.55,
            "Delta_kS": "Δ̄_0 ± 1.0 (merkez −0.2)", "R_ic": [0.3, 1.0], "R_U_KolA_KolB": [0.2, 0.9],
            "D_Z_dual": [3, 12], "R_Z_H01_dual": [0.0, 0.9], "R_KM_U": [0.25, 0.9], "Delta_K0_U": [1.0, 5.0], "Delta_Kp_U": [0.5, 4.0],
            "basamak_U": [6, 25], "basamak_Z": [5, 20], "spearman_basamak_D_dual": "≤ −0.7 (P ≈ 0.7)",
            "onsel_yakinlik": {"GERÇEKÇİ-BENZERİ": 0.65, "SIFIR-BENZERİ": 0.20, "GERÇEKÇİDEN-SERT": 0.15},
            "onsel_etiket": {"BAĞIMSIZ": 0.25, "ARA": 0.55, "ÇÖKTÜ": 0.12, "ÇEVİRİR": 0.08},
            "aşama1_olculen_YOLO": {"PSNR_Y_ort": {k: v["ort"] for k, v in gy["psnr_y"].items()},
                                    "bayt_kayip_p30_p50": [gy["gercek_oranlar"]["p30_havuz"]["bayt_kayip_orani_kare_ort"],
                                                           gy["gercek_oranlar"]["p50_havuz"]["bayt_kayip_orani_kare_ort"]],
                                    "basamak_U_Z": [gy["basamak"]["U"]["ort"], gy["basamak"]["Z"]["ort"]],
                                    "_not": "betimleyici; basamak U/Z kart bandının altında (kural değil)"},
        },
        "tavan_a_teshis_proseduru": (
            "Tavan (a) tetiklenirse (h15_a_fark_maks > 0.01 ya da sıfır-ref h15_ana aralık dışı): (1) H11 d2 §2 preds testi — "
            "runs/<h15_{mo}_sifirref>/degerlendirme/preds_paket_kaybi_p50.json.gz ile H11 ref koşumunun ({ref}) aynı dosyası görüntü × kutu "
            "düzeyinde karşılaştırılır. (2) preds bayt-aynı ama mAP farklı → metrik/GT yolu (coco.json, bölüm klasörü) farkı; preds farklı → "
            "girdi (scripts/analysis/h14_asama0.py bayt testi ana 9 + H11 4 ek senaryoda val 420) ve cihaz/cuDNN/torch sürümü "
            "(env/ortam-yerel.json) incelenir. (3) Teşhis bitmeden eşik gevşetilmez, aşama 3 başlamaz.").replace(
            "{ref}", ", ".join(f"{k}: {v[0]}" for k, v in ref.items())),
        "asama": {
            "1": {"aciklama": "aşama 1 (CPU, model yok): kart geçerlilik kapısı (b), (c), (d)-PSNR, (e), Kol Z — DURDURUR",
                  "kurallar": [
                      {"tur": "sonlu"},
                      {"tur": "aralik", "alt": 1, "ust": 1, "kaynak": "hypotheses/H15.md geçerlilik kapısı aşama 1 (yapısal kapı = 1)"},
                      {"tur": "ikincil_aralik", "metrik": "h15_bayrak_b", "alt": 0, "ust": 0, "kaynak": "tavan (b) bit akışı"},
                      {"tur": "ikincil_aralik", "metrik": "h15_bayrak_c", "alt": 0, "ust": 0, "kaynak": kC},
                      {"tur": "ikincil_aralik", "metrik": "h15_bayrak_c_yapisal", "alt": 0, "ust": 0,
                       "kaynak": "tavan (c) yapısal kısım: kare sayısı, gizleme satırı, düşmeyen modalite, iki çalıştırma, girdi sha"},
                      {"tur": "ikincil_aralik", "metrik": "h15_c_deblok_kapali_ihlal", "alt": 0, "ust": 0,
                       "kaynak": "(c) teşhisi: -skip_loop_filter all ile kayıp satırlar dışı bit-eşit (sızıntı/eşleme hatası yok)"},
                      {"tur": "ikincil_aralik", "metrik": "h15_ikinci_calisma_ihlal", "alt": 0, "ust": 0, "kaynak": "tavan (c): iki çalıştırma bit-eşit"},
                      {"tur": "ikincil_aralik", "metrik": "h15_onbellek_ihlal", "alt": 0, "ust": 0, "kaynak": "tavan (b)/(c) önbellek üretimi"},
                      {"tur": "ikincil_aralik", "metrik": "h15_bayrak_e", "alt": 0, "ust": 0,
                       "kaynak": "hypotheses/H15.md tavan (e) (kart AYNEN): kayıp satırlarda |fark| ≤ 1 payı > 0.30 (U: kodek-temize, Z: özgün aynı kareye)"},
                      {"tur": "ikincil_aralik", "metrik": "h15_bayrak_d_psnr", "alt": 0, "ust": 0, "kaynak": "tavan (d): PSNR_Y < 32 dB"},
                      {"tur": "ikincil_aralik", "metrik": "h15_psnr_y_min", "alt": 32.0, "ust": 99.0, "kaynak": "tavan (d): PSNR_Y < 32 dB"},
                      {"tur": "ikincil_aralik", "metrik": "h15_kol_z_beklentiyle_ayni", "alt": 1, "ust": 1,
                       "kaynak": "kart Kol Z karar ağacı: seçim model değerlendirmesinden önce beklentiye yazıldı"},
                      {"tur": "min_kosum", "n": 3}]},
            "2": {"aciklama": "aşama 2 (GPU): H01 s0 + dual s0 (9 senaryo), sıfır p50 yeniden değerlendirmesi, kâhin K0 s0 — kapı (a), (d), (f); DURDURUR",
                  "kurallar": [
                      {"tur": "sonlu"},
                      {"tur": "kollar_farkli"},
                      {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı"},
                      {"tur": "aralik", "varyant": "h15_h01_sifirref", "alt": ref["h01"][1] - TAVAN_A, "ust": ref["h01"][1] + TAVAN_A,
                       "kaynak": f"{kA}; çıpa {ref['h01'][0]} val_map50__paket_kaybi_p50 = {ref['h01'][1]:.6f}"},
                      {"tur": "aralik", "varyant": "h15_dual_sifirref", "alt": ref["dual"][1] - TAVAN_A, "ust": ref["dual"][1] + TAVAN_A,
                       "kaynak": f"{kA}; çıpa {ref['dual'][0]} val_map50__paket_kaybi_p50 = {ref['dual'][1]:.6f}"},
                      {"tur": "ikincil_aralik", "metrik": "h15_a_fark_maks", "alt": 0.0, "ust": TAVAN_A, "kaynak": kA},
                      *integ,
                      {"tur": "min_kosum", "n": 5}]},
            "3": {"aciklama": "aşama 3 (tam; son aşama, kurallar bilgi amaçlı): YOLO → kâhin → CFT → isteğe bağlı",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"}, {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı"},
                               *integ, {"tur": "min_kosum", "n": 25}]},
        },
        "ozel_kurallar": ("(g) ve etiketler n = 3 sonrası `h15_codec.py ozet` (KIRMIZI BAYRAK → etiket yok, İNCELE). "
                          "Kart (d) 'seed ortalaması' der: kapıda tek seed C aşımı da DUR → İNCELE (eşik aynı, yalnız erken)."),
    }
    return B


def satirlar():
    R = []

    def ek(asama, varyant, seed, etiket, ebeveyn, gpu, dk, komut):
        R.append(dict(asama=asama, varyant=varyant, seed=str(seed), etiket=etiket, ebeveyn=ebeveyn, gpu=gpu, dk=dk, komut=komut))

    ffr = "env/araclar/ffmpeg (ffmpeg.exe sha ed8f66cb…)"
    ek(1, "h15_dogrula_yolo", 0, "H15 a1 YOLO kapısı: önbellek (val 420) + h15_goruntu_yolo.json bayrakları + Kol Z", ffr, False, 10,
       [PY, BET, "dogrula", "--boru", "yolo", "--run-dir", "{RUN_DIR}"])
    ek(1, "h15_hazirla_cft", 0, "H15 a1 CFT önbelleği (val 420, CFT yeniden boyutlandırması, Kol Z = Z-a)", ffr, False, 30,
       [PY, BET, "hazirla", "--boru", "cft", "--z-secim", "Z-a", "--run-dir", "{RUN_DIR}"])
    ek(1, "h15_oztest_cft", 0, "H15 a1 CFT öz-testi (b)(c)(d-PSNR)(e) + kapı", ffr, False, 30,
       [PY, BET, "oztest", "--boru", "cft", "--n-gorsel", "0", "--run-dir", "{RUN_DIR}"])

    def model(asama, mo, sd, sen, dk=15):
        ek(asama, f"h15_{mo}", sd, f"H15 {mo} s{sd} × {sen.count(',') + 1} kodek senaryosu (U/Z/kS{'/Udb0' if 'Udb0' in sen else ''})",
           MODELLER[f"{mo}_s{sd}"]["run"], True, dk, [PY, BET, "degerlendir", "--model", f"{mo}_s{sd}", "--senaryolar", sen, "--run-dir", "{RUN_DIR}"])

    def kahin(asama, kol, sd):
        ek(asama, f"h15_kahin_{kol}", sd, f"H15 kâhin H01 s{sd} + {kol} × 6 kodek senaryosu (H13 kancası AYNEN)",
           H11.kosum_bul(WS, f"h13_h01_{kol}", sd).name, True, 15, [PY, BET, "kahin", "--seed", str(sd), "--kol", kol, "--run-dir", "{RUN_DIR}"])

    model(2, "h01", 0, SEN9)
    model(2, "dual", 0, SEN9)
    for mo in ("h01", "dual"):
        ek(2, f"h15_{mo}_sifirref", 0, f"H15 tavan (a): {mo} s0 paket_kaybi_p50 (sıfır) yeniden değerlendirmesi, H11 yerel refiyle ± 0.01",
           H11.kosum_bul(WS, f"h11_{mo}_ref", 0).name, True, 10,
           [PY, BET, "degerlendir", "--model", f"{mo}_s0", "--senaryolar", "paket_kaybi_p50", "--run-dir", "{RUN_DIR}"])
    kahin(2, "K0", 0)
    for sd in (1, 2):
        model(3, "h01", sd, SEN9)
        model(3, "dual", sd, SEN9)
    for mo in ("rgb", "ir"):
        for sd in (0, 1, 2):
            model(3, mo, sd, SEN7)
    for sd in (1, 2):
        kahin(3, "K0", sd)
    for sd in (0, 1, 2):
        kahin(3, "Kp", sd)
    for mo in ("kolA", "kolB"):
        for sd in (0, 1, 2):
            model(3, mo, sd, SEN7, dk=25)
    model(3, "h05", 0, SEN7)
    for sd in (0, 1, 2):
        model(3, "cft", sd, SEN7, dk=25)
    return R


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ad", default="k4-h15")
    a = p.parse_args()
    bp, kp = WS / "queues" / f"{a.ad}.beklenti.json", WS / "queues" / f"{a.ad}.jsonl"
    if bp.exists() or kp.exists():
        raise SystemExit(f"VAR: {bp.name} / {kp.name} — ön-kayıt üzerine yazılmaz (yeni ad: {a.ad}-v2)")
    if list((WS / "runs").glob("*_h15_*")):
        raise SystemExit("h15 koşumu zaten var — beklenti koşumdan ÖNCE yazılmalı")
    bp.write_text(json.dumps(beklenti(a.ad), ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı", bp)
    for r in satirlar():
        cmd = [sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "ekle", a.ad, "--asama", str(r["asama"]), "--varyant", r["varyant"],
               "--seed", r["seed"], "--hipotez", "H15", "--ebeveyn", r["ebeveyn"], "--etiket", r["etiket"],
               "--zaman-siniri-dk", str(r["dk"]), "--kural", KURAL] + (["--gpu-zorunlu"] if r["gpu"] else []) + ["--"] + r["komut"]
        subprocess.run(cmd, check=True, cwd=WS)
    n = sum(1 for _ in kp.open(encoding="utf-8"))
    print(f"yazıldı {kp} · {n} satır")


if __name__ == "__main__":
    main()
