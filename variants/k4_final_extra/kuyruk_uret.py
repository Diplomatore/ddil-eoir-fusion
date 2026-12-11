# -*- coding: utf-8 -*-
"""k4-ek-son ön-kaydı: queues/k4-ek-son.beklenti.json (ÖNCE) + queues/k4-ek-son.jsonl (SK/kuyruk.py ekle). Koşum BAŞLATMAZ.
Kullanıcı onayı 2026-12-09: iki eğitimsiz val tamamlaması, tek yerel kuyruk (GTX 1650, 0 L4):
  (1) H15 kodek × H05 s1/s2 (kartta önceden yazılı isteğe bağlı satır: "H05 s0 (+ H05b s1/s2 gelirse)"; 7 senaryo, s0 ile AYNI komut)
  (2) taban dual × T s0–s2 (H14 aşama-0 hattı, H13 makinesi noop; tahlil-H14-a0.md §7: betimleyici, ÖN-KAYITSIZ, etiket yok)
Dosyalar varsa üzerine YAZMAZ; ilgili koşum varsa DURUR (beklenti koşumdan önce).
Kullanım: PYTHONUTF8=1 env/.venv/Scripts/python.exe variants/k4_final_extra/kuyruk_uret.py"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
SK = WS / "tools"
AD = "k4-ek-son"
PY = (WS / "env" / ".venv" / "Scripts" / "python.exe").as_posix()
KOS = "variants/k4_final_extra/kos.py"
KURAL = json.dumps({"nan_kes": True, "sabit_sn": 600, "ilerleme_zorunlu_sn": 600}, separators=(",", ":"))
SEN7 = "kodek_temiz,kodek_p30_U,kodek_p50_U,kodek_p30_Z,kodek_p50_Z,kodek_p30_sifir,kodek_p50_sifir"   # k4-h15-v2 h15_h05 s0 satırıyla AYNI
H05 = {1: "20261209-071317_yolov8_dual_md_dilim_s1", 2: "20261209-081111_yolov8_dual_md_dilim_s2"}
DUAL = {0: "20261206-145017_yolov8_dual_s0", 1: "20261206-170559_yolov8_dual_s1", 2: "20261206-192142_yolov8_dual_s2"}
KARTLAR = ("hypotheses/H15.md", "hypotheses/H14.md")


def mtime(p):
    return datetime.fromtimestamp((WS / p).stat().st_mtime).isoformat(timespec="seconds")


def beklenti():
    j = lambda p: json.loads((WS / p).read_text(encoding="utf-8"))  # noqa: E731
    h15_on = j("runs/20261209-130955_h15_h05_s0/metrics.json")
    ag = j("variants/h11_padding/agirliklar.json")
    bilgi_s0 = {"h15_h05_s0_sure_sn": 341.5, "h14a0_h01_noop_sure_sn_ort": 139.0,
                "_not": "süre çıpası (damgalı .done); değer/yön çıpası DEĞİL"}
    h15_k = [
        {"tur": "ikincil_aralik", "metrik": "h15_esleme_ihlal", "alt": 0, "ust": 0,
         "kaynak": "H15 tavan (b)/(c) değerlendirme anı eşlemesi (k4-h15-v2 ile aynı)"},
        {"tur": "ikincil_aralik", "metrik": "h15_tp_tutarsiz", "alt": 0, "ust": 0, "kaynak": "gözlem kancası denetimi (H11 deseni)"},
        {"tur": "ikincil_aralik", "metrik": "h15_C", "alt": -3.0, "ust": 1.0,
         "kaynak": "hypotheses/H15.md tavan (d): C(M) = temiz_kT − temiz ∉ [−3.0, +1.0] (tek seed'de de DUR → İNCELE; eşik aynı)"},
        {"tur": "ikincil_aralik", "metrik": "h15_f_tutma_maks", "alt": 0.0, "ust": 0.95, "kaynak": "hypotheses/H15.md tavan (f): p50 tutması > 0.95"},
        {"tur": "ikincil_aralik", "metrik": "h15_f_temiz_fark_maks", "alt": -100.0, "ust": -1.0,
         "kaynak": "hypotheses/H15.md tavan (f): kodek p50 > temiz(M) − 1.0"},
    ]
    h14_k = [
        {"tur": "ikincil_aralik", "metrik": m, "alt": 0, "ust": 0, "kaynak": f"uygulama denetimi ({m}; H13 makinesi, k4-h14-a0 ile aynı)"}
        for m in ("h13_f_ihlal", "h13_esleme_ihlal", "h13_tp_tutarsiz")] + [
        {"tur": "ikincil_aralik", "metrik": "h13_c_oran_fark_maks", "alt": 0.0, "ust": 0.001,
         "kaynak": "H13 tavan (c) eşiği (k4-h14-a0 aşama 2/3 ile aynı)"},
        {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p50_zaman", "alt": 0.0, "ust": 0.95,
         "kaynak": "hypotheses/H14.md tavan (d): herhangi bir dolguda tutma > 0.95"},
        {"tur": "ikincil_aralik", "metrik": "h13_temiz_fark__paket_kaybi_p50_zaman", "alt": -100.0, "ust": -1.0,
         "kaynak": "hypotheses/H14.md tavan (d): p50_f(M) > temiz(M) − 1.0"},
    ]
    B = {
        "_aciklama": (
            f"ÖN-KAYIT (deney-yürütücü, {datetime.now():%Y-%m-%d %H:%M}; H15.md ve H14.md mtime'larından SONRA, k4-ek-son'un hiçbir "
            "koşumu yokken; h15_h05_s1/s2 ve h14a0_dual_noop koşumu yok). Kullanıcı onayı 2026-12-09: eğitimsiz iki val tamamlaması, "
            "YEREL kuyruk (GTX 1650 + CPU, 0 L4). (1) H15 kodek × H05 s1/s2: kartın 'İsteğe bağlı (betimleyici): H05 s0 (+ H05b s1/s2 "
            "gelirse)' satırı; k4-h15-v2'deki h15_h05 s0 satırıyla AYNI komut ve 7 senaryo; H05|H01 çifti h15_codec.py ozet'te n = 1 → 3 "
            "(kart: isteğe bağlı, tanısal; etiket kuralı çift için yazılmadı → betimleyici). (2) Taban dual × T (paket_kaybi_p{30,50}_zaman) "
            "s0–s2: H14 aşama-0 hattı (h14_asama0.py degerlendir --model dual --kol noop; H13 makinesi, H01 T satırıyla aynı boru). "
            "tahlil-H14-a0.md §7: BETİMLEYİCİ, ÖN-KAYITSIZ, karar etiketi üretmez; R_T = Δ̄_T(H01|dual) / Δ̄_0 h14_gf_T.py 'dual_T_betimleyici'. "
            "REFERANS KURALI (tahlil-H11-d2 emsali, L4 ↔ GTX farkı): bütün D/Δ/R paydaları YEREL GTX 1650 koşumlarından — H05 için "
            "h11_h05_ref_s1/s2 (20261209-135003 / 135118), H01/dual için h11_*_ref d2-v2 ve h11_* d2-v3; L4 eğitim koşumlarının val "
            "metrikleri payda/ref olmaz (yalnız tavan (f)'nin 'temiz' değeri H15 betiğinin kendi tanımıyla ebeveyn metrics.json'dan, k4-h15-v2 "
            "ile aynı). Aşama kapıları yalnız mekanik/uygulama + kart tavanları; SONUCUN YÖNÜ DURDURMAZ (H15 kartı; H14 §7 betimleyici) → "
            "yon_vs / referanslı tavan kuralı yok, gerekçe: iki satır da ön-kayıtlı yön içermiyor."),
        "kartlar": {k: {"mtime": mtime(k)} for k in KARTLAR},
        "metrik": "ek_son_ana",
        "metrik_tanim": ("variants/k4_final_extra/kos.py ekler: h15_h05 satırlarında = h15_ana = paket_U = ort(kodek_p30_U, kodek_p50_U) mAP50; "
                         "h14a0_dual_noop satırlarında = h14_ana = paket_T = ort(p30_T, p50_T) mAP50; aşama 1'de 1 = ön-kontrol geçti"),
        "yon": "max",
        "agirlik_sha256": {f"h05_s{s}": ag[r]["sha256"] for s, r in H05.items()} | {f"dual_s{s}": ag[r]["sha256"] for s, r in DUAL.items()},
        "agirlik_kaynak": "H05 s1/s2: k4-h05b (Colab L4) → Drive <DRIVE_KOK>\\DDIL-eoir-guvenilirlik-fuzyon\\runs → yerel kopya (agirliklar.json; Drive sha256 eşitliği aşama 1'de yeniden denetlenir)",
        "cipalar": {"sure": bilgi_s0,
                    "h15_h05_s0_betimleyici": {"h15_C": h15_on["h15_C"], "h15_f_tutma_maks": h15_on["h15_f_tutma_maks"],
                                               "_not": "s0 değerleri yalnız 'tavan bantları s0'da tuttu' bilgisi; kural değil"}},
        "asama": {
            "1": {"aciklama": "ön-kontrol (CPU, model yok): ağırlık sha (yerel + Drive), modeller.py kimlikleri, yerel GTX ref'leri, kodek önbelleği, komşu sha, H01 T eşi — DURDURUR",
                  "kurallar": [{"tur": "sonlu"},
                               {"tur": "aralik", "alt": 1, "ust": 1, "kaynak": "variants/k4_final_extra/on_kontrol.py (1 = bütün denetimler tuttu)"},
                               {"tur": "ikincil_aralik", "metrik": "ek_son_ihlal", "alt": 0, "ust": 0, "kaynak": "on_kontrol.py ihlal sayısı"},
                               {"tur": "min_kosum", "n": 1}]},
            "2": {"aciklama": "ön-uçuş (GPU): h15_h05 s1 + h14a0_dual_noop s0 — mekanik + kart tavanları — DURDURUR",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"},
                               {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı (yüzde)"},
                               *h15_k, *h14_k,
                               {"tur": "sure_orani", "referans": "h14a0_dual_noop", "en_cok": 4.5,
                                "kaynak": "damgalı süreler: h15_h05_s0 341.5 s / h14a0_h01_noop ort ≈ 139 s → ≈ 2.5×; > 4.5× = takılma/CPU'ya düşme şüphesi"},
                               {"tur": "min_kosum", "n": 2}]},
            "3": {"aciklama": "tam (son aşama; kurallar bilgi amaçlı): h15_h05 s2 + h14a0_dual_noop s1/s2",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"},
                               {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı (yüzde)"},
                               *h15_k, *h14_k, {"tur": "min_kosum", "n": 3}]},
        },
        "ozel_kurallar": (
            "Kuyruk sonrası (CPU, şef/tahlilci): `h15_codec.py ozet` (H05|H01 çifti n = 3; kart: isteğe bağlı tanısal, etiket kuralı "
            "birincil çift için) ve `h14_gf_T.py` (dual × T hücresi + dual_T_betimleyici: Δ_T seed-eşli, R_T, R_G, R_S; tavan_bilgi "
            "R_T > 1.3 ya da Δ̄_T > Δ̄_0 + 2.0 → eşleme hatası şüphesi, İNCELE). Okuma kuru testi: variants/k4_final_extra/ozet_kuru_test.py."),
        "_degisiklik_gunlugu": [],
    }
    return B


def satirlar():
    R = []

    def ek(asama, varyant, seed, etiket, ebeveyn, gpu, dk, komut):
        R.append(dict(asama=asama, varyant=varyant, seed=str(seed), etiket=etiket, ebeveyn=ebeveyn, gpu=gpu, dk=dk, komut=komut))

    ek(1, "ek_son_onkontrol", 0, "k4-ek-son a1: ağırlık sha (yerel+Drive), yerel GTX ref'leri, kodek önbelleği, komşu sha", None, False, 10,
       [PY, "variants/k4_final_extra/on_kontrol.py", "--run-dir", "{RUN_DIR}"])

    def h05(asama, sd):
        ek(asama, "h15_h05", sd, f"H15 h05 s{sd} × 7 kodek senaryosu (U/Z/kS) — kartın isteğe bağlı H05b satırı (k4-h15-v2 s0 ile aynı komut)",
           H05[sd], True, 15, [PY, KOS, "--ana", "h15_ana", "--", "scripts/analysis/h15_codec.py", "degerlendir", "--model", f"h05_s{sd}",
                               "--senaryolar", SEN7, "--run-dir", "{RUN_DIR}"])

    def dualT(asama, sd):
        ek(asama, "h14a0_dual_noop", sd, f"H14 a0 hattı (betimleyici, ön-kayıtsız): taban dual s{sd} + noop × T (paket_kaybi_p{{30,50}}_zaman)",
           DUAL[sd], True, 15, [PY, KOS, "--ana", "h14_ana", "--", "scripts/analysis/h14_asama0.py", "degerlendir", "--model", "dual",
                                "--seed", str(sd), "--kol", "noop", "--run-dir", "{RUN_DIR}"])

    h05(2, 1)
    dualT(2, 0)
    h05(3, 2)
    dualT(3, 1)
    dualT(3, 2)
    return R


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    bp, kp = WS / "queues" / f"{AD}.beklenti.json", WS / "queues" / f"{AD}.jsonl"
    if bp.exists() or kp.exists():
        raise SystemExit(f"VAR: {bp.name} / {kp.name} — ön-kayıt üzerine yazılmaz (yeni ad: {AD}-v2)")
    for sd in (1, 2):
        if list((WS / "runs").glob(f"*_h15_h05_s{sd}")):
            raise SystemExit(f"h15_h05_s{sd} koşumu zaten var — beklenti koşumdan ÖNCE yazılmalı")
    if list((WS / "runs").glob("*_h14a0_dual_noop_*")) or list((WS / "runs").glob("*_ek_son_*")):
        raise SystemExit("h14a0_dual_noop / ek_son koşumu zaten var — beklenti koşumdan ÖNCE yazılmalı")
    bp.write_text(json.dumps(beklenti(), ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı", bp)
    for r in satirlar():
        cmd = [sys.executable, str(SK / "kuyruk.py"), "--kok", str(WS), "ekle", AD, "--asama", str(r["asama"]), "--varyant", r["varyant"],
               "--seed", r["seed"], "--hipotez", "H15" if r["varyant"] == "h15_h05" else ("H14" if "h14" in r["varyant"] else "EK"),
               "--etiket", r["etiket"], "--zaman-siniri-dk", str(r["dk"]), "--kural", KURAL] \
            + (["--ebeveyn", r["ebeveyn"]] if r["ebeveyn"] else []) + (["--gpu-zorunlu"] if r["gpu"] else []) + ["--"] + r["komut"]
        subprocess.run(cmd, check=True, cwd=WS)
    n = sum(1 for _ in kp.open(encoding="utf-8"))
    print(f"yazıldı {kp} · {n} satır")


if __name__ == "__main__":
    main()
