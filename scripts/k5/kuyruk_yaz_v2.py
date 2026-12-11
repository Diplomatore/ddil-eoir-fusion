# -*- coding: utf-8 -*-
"""K5 kuyrukları v2 (2026-12-09 ~14:30, şef/kullanıcı süre kararı: K5 en geç 10 Aralık ~08:00 bitsin; Colab ve yerel paralel).
kuyruk_yaz.py'nin satır ve beklenti üreticilerini YENİDEN KULLANIR (aynı komutlar, aynı aralık kaynakları); yalnız bölüşüm değişir:
  k5-l4         Colab L4, --paralel N: M3FD test MODEL satırları (36) + H13 kâhin (12) + OOD katman A (42) — M3FD model/kâhin
                tablolarının TAMAMI tek cihazda (L4). Kodek PNG/ffmpeg gerektirmez.
  k5-yerel-yolo yerel GTX 1650, --paralel 3: H15 kodek önbelleği (YOLO) + kodek YOLO satırları (13) + kodek×kâhin (3)
  k5-yerel-cft  yerel GTX 1650, --paralel 1: H15 kodek önbelleği (CFT) + kodek Kol A/B (6) + D5 (s0, 5 senaryo, val, 2 satır)
  k5-damsdet-v2 (değişmedi) yerel, --paralel 1
H15 kodek tablosu (bütün kodek satırları + DAMSDet kodek) yerelde: FFmpeg ikilisi pinli (ffmpeg.exe sha ed8f66cb…, H15 val ile aynı);
Colab'ın Linux ffmpeg'i farklı yapı → bayt-aynı kodek önbelleği verilemez. Kodek tablosu kendi içinde karşılaştırılır (tek cihaz: GTX 1650).
Eski (başlatılmamış) k5-m3fd-test / k5-d5-val / k5-ood dosyaları '.IPTAL-2026-12-09b' son ekiyle kapatılır.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kuyruk_yaz as KY  # noqa: E402

WS = KY.WS
KAP = {}


def yakala():
    """kuyruk_yaz üreticilerini dosyaya yazmadan çalıştırır → {ad: (beklenti, satırlar)}."""
    B, S = {}, {}
    KY.yaz_beklenti = lambda ad, b: B.__setitem__(ad, b)
    KY.ekle = lambda ad, *x: S.setdefault(ad, []).append(x)
    KY.m3fd_test()
    KY.ood()
    return B, S


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import importlib
    B, S = yakala()
    importlib.reload(KY)   # gerçek yaz_beklenti/ekle geri
    for ad in ("k5-l4", "k5-yerel-yolo", "k5-yerel-cft"):   # aynı oturumda, HİÇ BAŞLATILMADAN yeniden üretim (kâhin dumanı eklendi)
        if not (WS / "runs" / "kuyruklar" / f"{ad}.baslat.json").exists():
            for uz in (".jsonl", ".beklenti.json"):
                (WS / "queues" / f"{ad}{uz}").unlink(missing_ok=True)
    for ad in ("k5-m3fd-test", "k5-d5-val", "k5-ood"):
        for uz in (".jsonl", ".beklenti.json"):
            p = WS / "queues" / f"{ad}{uz}"
            if p.exists():
                p.rename(p.with_name(p.name + ".IPTAL-2026-12-09b"))
    m3 = S["k5-m3fd-test"]
    oo = S["k5-ood"]
    katman_a = ("dual", "rgb", "ir", "h01", "cft", "kolA", "kolB")

    def colab(x):
        x = list(x)
        x[4] = ["python"] + x[4][1:] if x[4][0] == KY.PY else x[4]
        return tuple(x)
    l4_a1 = [x for x in oo if x[3] == 1] + [colab(x) for x in m3 if x[0] == "k5_duman_kahin"]   # + H13 kâhin dumanı (L4)
    l4_m3 = [colab(x) for x in m3 if x[3] == 3 and (x[0].startswith("k5_kahin_") or
                                                     (x[4][2] == "model"))]
    l4_ood = [x for x in oo if x[3] == 3 and x[0].split("_")[3].split("-")[0] in katman_a]
    l4 = l4_a1 + l4_m3 + l4_ood
    yolo = [x for x in m3 if x[0] in ("k5_kodek_hazirla_yolo-test",) or
            (x[0].startswith("k5_kodek_") and x[0] not in ("k5_kodek_hazirla_cft-test", "k5_kodek_hazirla_yolo-test")
             and not x[0].startswith(("k5_kodek_kolA", "k5_kodek_kolB")))]
    cft = [x for x in m3 if x[0] in ("k5_kodek_hazirla_cft-test", "k5_kodek_kolA-test", "k5_kodek_kolB-test")]
    d5 = []
    for m in ("kolA", "kolB"):
        d5.append((f"k5_d5_{m}_best", 0, f"H04 D5 ikincil satır (best.pt; karar VERMEZ) {m} s0 · val 420 × 5 (temiz + DDIL 4)", 3,
                   [KY.PY, KY.KOPRU, "d5", "--model", f"{m}_s0_best", "--veri", "m3fd_val", "--senaryolar",
                    "temiz,rgb_karartma,ir_karartma,paket_kaybi_p30,paket_kaybi_p50", "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"],
                   True, 30, KY.KURAL, "H04", KY.KM.MODELLER[f"{m}_s0"]["run"]))
    cft += d5
    hepsi = l4 + yolo + cft
    assert len(set((x[0], x[1]) for x in hepsi)) == len(hepsi)
    assert len([x for x in m3 if x[3] == 3]) == len(l4_m3) + len(yolo) + len([x for x in cft if x not in d5]), "M3FD satırı kayıp"

    R_m3 = B["k5-m3fd-test"]["asama"]["3"]["kurallar"]
    R_oo = B["k5-ood"]["asama"]["3"]["kurallar"]

    def kurallar(satir, kaynaklar, genel):
        vs = {x[0] for x in satir if x[3] == 3}
        R = [dict(r) for r in genel]
        R.append({"tur": "min_kosum", "n": max(1, len(vs and [x for x in satir if x[3] == 3]) - 2)})
        for r in kaynaklar:
            if r["tur"] == "aralik" and r.get("varyant") in vs and r not in R:
                R.append(r)
        return R
    G_m3 = [r for r in R_m3 if r["tur"] in ("sonlu", "farkli_seedler_farkli", "kollar_farkli")]
    TUTMA = [r for r in R_m3 if r["tur"] == "ikincil_aralik" and r["metrik"] in ("test_tutma__paket_kaybi_p50", "test_rpc")]
    N831 = [r for r in R_m3 if r["tur"] == "ikincil_aralik" and r["metrik"] == "k5_n_goruntu"][0]
    R_l4 = kurallar(l4, R_m3 + R_oo, G_m3 + [{"tur": "ikincil_aralik", "metrik": "k5_n_goruntu", "alt": 831, "ust": 3463,
                                               "kaynak": "M3FD test 831 · FLIR 1013 · LLVIP 3463 (köprü ayrıca tam sayıyı assert eder)"},
                                              {**TUTMA[0], "ust": 1.0, "kaynak": TUTMA[0]["kaynak"] + "; OOD satırları da yazar → ≤ 1"}])
    D5R = []
    for m in ("kolA", "kolB"):
        (o, n), _ = KY.model_val(m)
        D5R.append({"tur": "aralik", "varyant": f"k5_d5_{m}_best", "alt": round(o - 5, 2), "ust": round(o + 5, 2),
                    "kaynak": f"aynı koşumun last.pt val temiz ort {o:.2f} (n={n}) ± 5 (ft20 val salınımı, tahlil-H04 §3.4)"})
    R_y = kurallar(yolo, R_m3, G_m3)
    R_c = kurallar(cft, R_m3 + D5R, [r for r in G_m3 if r["tur"] != "farkli_seedler_farkli"] + [{"tur": "farkli_seedler_farkli"}])
    ortak = ("v2 bölüşüm (2026-12-09 ~14:30, şef/kullanıcı süre kararı); satır komutları ve aralık kaynakları kuyruk_yaz.py v1 ile AYNI "
             "(v1 dosyaları başlatılmadan '.IPTAL-2026-12-09b' oldu). Test satırları DDIL_TEST_KILIDI=ACIK + queues/K5_TEST_KILIDI.json ister. ")
    A1 = [dict(r, n=4) if r["tur"] == "min_kosum" else r for r in B["k5-ood"]["asama"]["1"]["kurallar"]]
    yaz = [("k5-l4", l4, {"_aciklama": ortak + "Colab L4 --paralel N (sonuç-nötr: değerlendirme yalnız çıkarım; aynı GPU'da eşzamanlı süreçler "
                          "deterministik çıktıyı değiştirmez — yerel ölçüm 2026-12-09: YOLO N=1/2/3 eşzamanlı, val mAP50 aynı 33.35). "
                          "Sıra: a1 köprü dumanı → M3FD model (katman A, CFT, kâhin, H07/H02/H05) → OOD FLIR A → OOD LLVIP A. "
                          "OOD katman B (H02/H05/H07) KAPSAM DIŞI (k5-finalistler.md §1).",
                          "asama": {"1": {"aciklama": "köprü dumanı (L4)", "kurallar": A1}, "3": {"aciklama": "M3FD model + kâhin + OOD A", "kurallar": R_l4}}}),
           ("k5-yerel-yolo", yolo, {"_aciklama": ortak + "Yerel GTX 1650 --paralel 3: kodek önbelleği (YOLO, CPU/FFmpeg) önce; kodek satırları "
                                    "önbellek manifestini bekler (k5_degerlendir.onbellek_bekle).",
                                    "asama": {"3": {"aciklama": "H15 kodek (YOLO)", "kurallar": R_y}}}),
           ("k5-yerel-cft", cft, {"_aciklama": ortak + "Yerel GTX 1650 --paralel 1 (CFT bellek): kodek önbelleği (CFT) + kodek Kol A/B + "
                                  "H04 D5 (s0, val, temiz + DDIL 4 senaryo; ≤15 dk/satır).",
                                  "asama": {"3": {"aciklama": "H15 kodek (CFT) + D5", "kurallar": R_c}}})]
    for ad, satir, b in yaz:
        KY.yaz_beklenti(ad, b)
        for x in satir:
            KY.ekle(ad, *x)
        print(f"{ad}: {len(satir)} satır (a1 {sum(1 for x in satir if x[3] == 1)}, a3 {sum(1 for x in satir if x[3] == 3)})")


if __name__ == "__main__":
    main()
