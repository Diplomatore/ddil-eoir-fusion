# -*- coding: utf-8 -*-
"""H14 aşama 0 (yerel, 0 L4) kuyruğu + beklentisi: queues/k4-h14-a0.jsonl + queues/k4-h14-a0.beklenti.json.
Ön-kayıt: hypotheses/H14.md mtime'ından SONRA, k4-h14-a0'ın hiçbir koşumundan ÖNCE (koşum ya da dosya varsa DURUR).
Kart eşikleri AYNEN: adım 3 kapısı Δ̄_kâhin(T) ≥ 2.15 (results/analysis/h14_asama0.json, `h14_asama0.py ozet`).
Kullanım: env/.venv/Scripts/python.exe variants/h14_blind_estimator/beklenti_uret_a0.py
"""
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
AD = "k4-h14-a0"
PY = str(WS / "env" / ".venv" / "Scripts" / "python.exe").replace("\\", "/")
H01 = {0: "20261207-044840_yolov8_dual_md_s0", 1: "20261207-054530_yolov8_dual_md_s1", 2: "20261207-064208_yolov8_dual_md_s2"}
GF = {"rgb": {0: "20261206-133058_yolov8_rgb_s0", 1: "20261206-154644_yolov8_rgb_s1", 2: "20261206-180202_yolov8_rgb_s2"},
      "ir": {0: "20261206-141059_yolov8_ir_s0", 1: "20261206-162645_yolov8_ir_s1", 2: "20261206-184217_yolov8_ir_s2"}}
T = "paket_kaybi_p30_zaman,paket_kaybi_p50_zaman"
KURAL = json.dumps({"nan_kes": True, "sabit_sn": 600, "ilerleme_zorunlu_sn": 600})


def satir(varyant, seed, asama, komut, etiket, gpu=True, dk=15.0, ebeveyn=None):
    return {"varyant": varyant, "seed": str(seed), "etiket": etiket, "hipotez": "H14", "ebeveyn": ebeveyn, "gpu_zorunlu": gpu,
            "asama": asama, "zaman_siniri_dk": dk, "kural": KURAL, "komut": [PY] + komut}


def main():
    jq, bq = WS / "queues" / f"{AD}.jsonl", WS / "queues" / f"{AD}.beklenti.json"
    if jq.exists() or bq.exists() or any((WS / "runs").glob("*_h14a0_*")):
        raise SystemExit(f"DUR: {AD} kuyruğu/beklentisi ya da koşumu zaten var (ön-kayıt bir kez yazılır)")
    kart = WS / "hypotheses" / "H14.md"
    komsu = WS / "data" / "splits" / "m3fd_sahne_val_komsu.json"
    assert komsu.exists(), "önce: h14_asama0.py komsu"
    L = [satir("h14a0_bayt", 0, 1, ["scripts/analysis/h14_asama0.py", "bayt", "--run-dir", "{RUN_DIR}"],
               "H14 aşama 0: T yaması bayt testi (9 ana + 4 H11 ek eski↔yeni bayt-aynı, 420 val karesi; T şerit = komşu konumdaş, "
               "şerit dışı = ana; Colab dolgu.py ↔ yerel bozulma.py)", gpu=False, dk=15.0)]
    for asama, seedler in ((2, [0]), (3, [1, 2])):
        for s in seedler:
            for kol in ("noop", "K0"):
                L.append(satir(f"h14a0_h01_{kol}", s, asama,
                               ["scripts/analysis/h14_asama0.py", "degerlendir", "--seed", str(s), "--kol", kol, "--run-dir", "{RUN_DIR}"],
                               f"H14 aşama 0: H01 s{s} + {kol} (H13 kancası) × T (paket_kaybi_p{{30,50}}_zaman) — Δ_kâhin(T) paydası",
                               ebeveyn=H01[s]))
    for s in (0, 1, 2):
        for m in ("rgb", "ir"):
            L.append(satir(f"h14a0_gf_{m}", s, 3,
                           ["scripts/analysis/h11_padding.py", "degerlendir", "--model", f"{m}_s{s}", "--kume", "ek", "--senaryolar", T,
                            "--run-dir", "{RUN_DIR}"],
                           f"H14 aşama 0 (betimleyici): {m.upper()}-only s{s} × T → GF (∪+NMS) T satırı", ebeveyn=GF[m][s]))
    jq.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in L), encoding="utf-8")
    mek = [{"tur": "ikincil_aralik", "metrik": k, "alt": 0, "ust": 0, "kaynak": f"uygulama denetimi ({k}; H13 makinesi)"}
           for k in ("h13_f_ihlal", "h13_esleme_ihlal", "h13_tp_tutarsiz")]
    c = {"tur": "ikincil_aralik", "metrik": "h13_c_oran_fark_maks", "alt": 0.0, "ust": 0.001,
         "kaynak": "H13 tavan (c) eşiği: T'de maske (ana senaryonun şerit kümesi) H09b H01-K0 değişen hücre oranından ± 0.001 — T şeritleri "
                   "ana senaryoyla aynı (kart 'bayt-aynı')"}
    B = {"_aciklama": (f"ÖN-KAYIT (deney-yürütücü, {datetime.now():%Y-%m-%d %H:%M}; hypotheses/H14.md mtime'ından SONRA, {AD}'ın hiçbir "
                       "koşumundan ÖNCE). H14 kartı 'Açılma koşulu' adım 3 (yerel, 0 L4): T senaryosu yaması + bayt testi; H01 + noop / "
                       "H01 + K0 (H13'ün seçtiği kanca: KR ÜSTÜN tutmadı → K0) × T × s0–s2; GF için RGB/IR-only × T (betimleyici). "
                       "Kapı: Δ̄_kâhin(T) = ort_s[paket_T(H01+K0) − paket_T(H01+noop)] ≥ 2.15 → eğitim açılır; değilse açılmaz "
                       "(results/analysis/h14_asama0.json, `scripts/analysis/h14_asama0.py ozet`; betik kararı, bu dosya değil). "
                       "Aşama kapıları yalnız mekanik/uygulama; sonucun yönü durdurmaz."),
         "kart": "hypotheses/H14.md", "kart_mtime": datetime.fromtimestamp(os.path.getmtime(kart)).isoformat(timespec="seconds"),
         "komsu_esleme": {"yol": "data/splits/m3fd_sahne_val_komsu.json",
                          "sha256": hashlib.sha256(komsu.read_bytes()).hexdigest(), "dondurma": "ilk değerlendirmeden önce (kart)"},
         "metrik": "h14_ana", "metrik_tanim": "bayt satırında 1 = geçti; değerlendirme satırlarında paket_T = ort(p30_T, p50_T) mAP50",
         "yon": "max",
         "kapi_adim3": {"olcu": "Δ̄_kâhin(T)", "esik": 2.15, "kaynak": "hypotheses/H14.md 'Açılma koşulu' adım 3 (MDE_paket)"},
         "asama": {
             "1": {"aciklama": "T yaması bayt testi (CPU)", "kurallar": [
                 {"tur": "sonlu"},
                 {"tur": "aralik", "varyant": "h14a0_bayt", "alt": 1, "ust": 1, "kaynak": "hypotheses/H14.md uygulama notu: ana 9 + H11 4 "
                  "senaryo BAYT-AYNI kalmalı (H11 bayt testi genişletilir); duman testi (6)"},
                 {"tur": "ikincil_aralik", "metrik": "h14_T_ihlal", "alt": 0, "ust": 0, "kaynak": "kart duman testi (6)"},
                 {"tur": "ikincil_aralik", "metrik": "h14_dolgu_modulu_farkli", "alt": 0, "ust": 0,
                  "kaynak": "Colab dolgu.py yerel bozulma.py ile bayt-aynı (s0 kapısı maske kalitesi aynı dolguyla ölçülsün)"},
                 {"tur": "min_kosum", "n": 1}]},
             "2": {"aciklama": "H01 s0 noop/K0 × T — mekanik + uygulama", "kurallar": [
                 {"tur": "sonlu"}, {"tur": "kollar_farkli"},
                 {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı (yüzde)"}, *mek, c, {"tur": "min_kosum", "n": 2}]},
             "3": {"aciklama": "H01 s1/s2 noop/K0 × T + GF tek-modalite × T — mekanik", "kurallar": [
                 {"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"},
                 {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı (yüzde)"}, *mek, c, {"tur": "min_kosum", "n": 4}]}},
         "_degisiklik_gunlugu": []}
    bq.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı: {jq} ({len(L)} satır), {bq}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
