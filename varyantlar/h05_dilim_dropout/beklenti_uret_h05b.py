# -*- coding: utf-8 -*-
"""kuyruk/k4-h05b.jsonl + kuyruk/k4-h05b.beklenti.json ÖN-KAYIT üreticisi (H05-tamamlama: s1, s2; bir kez, k4-h05b'nin HİÇBİR
koşumu yokken). Tetik: hipotezler/BUDAMA.md §2 madde 1 geri dönüş koşulu (H11 d2: "dolgu biçimi sonucu çevirir" n = 3 çiftte durmuyor).
H05'in kararı (ÖLDÜR (vi), n = 1; sonuclar/tahlil-H11-d1.md) DEĞİŞMEZ; amaç olumsuz bulgunun (sıfır-imza) n = 3 tekrarı.

Kaynaklar (kopya, formül değişmez): kuyruk/k4-h05.jsonl (satır komutları, kurallar, zaman sınırları AYNEN) ve
kuyruk/k4-h05.beklenti.json (aşama 1 kuralları aynen; k4-h05 aşama 3 seed-başı kuralları; ozel_kurallar aşama 3 aynen,
YALNIZ tavan (b) seviyesi İHLAL → UYARI). H05 s0 değerleri runs/20261208-100019_yolov8_dual_md_dilim_s0/metrics.json.

Aşama eşlemesi: 1 = Colab duman (yeni paket k4c'de kol aynı mı), 2 = s1 tam (PATOLOJİ KAPISI: geçmezse s2 başlamaz),
3 = s2 tam (son aşama). k4-h05'te s1 ve s2 aynı aşamadaydı (3; son aşamada kapı koşmaz) → patoloji s1↔s2 arasında
durduramıyordu; şef kararı "patoloji kuralları DURDURUCU kalsın" bunu ister. Komut/kural/zaman sınırı satır başına AYNEN.

Dosya varsa ya da k4-h05b koşumu varsa DURUR. Kullanım: <python> varyantlar/h05_dilim_dropout/beklenti_uret_h05b.py [--kuru <kök>]
"""
import argparse
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
AD = "k4-h05b"
V = "yolov8_dual_md_dilim"
REF = "yolov8_dual_md"
H05_S0 = "20261208-100019_yolov8_dual_md_dilim_s0"
TEMIZ_PATOLOJI = -3.0   # ONCELIK K.1 "temiz çöküşü durdurur"; sayı H06.md s0 kapısı (portföydeki tek sayısal patoloji temiz eşiği)
ON_EK = ("H05-tamamlama (BUDAMA §2 geri dönüş; karar ÖLDÜR (vi) n=1 DEĞİŞMEZ; amaç sıfır-imza bulgusunun n=3 tekrarı + "
         "H11 dolgu ek değerlendirmesi) · ")
GUNLUK = (
    "{t} (deney-yürütücü): ilk ön-kayıt; kuyruk k4-h05b (3 satır: a1 duman, a2 s1, a3 s2), hiçbir k4-h05b koşumu yokken. "
    "k4-h05'e göre FARKLAR ve gerekçe: (1) TAVAN (b) (Δ̄ paket > +8.0) kuralı AYNEN durur ama seviyesi İHLAL → UYARI "
    "('karar dışı, teşhis tahlil-H11-d1'de kapalı'). Gerekçe: k4-h05 s0'da tavan (b) tetiklendi (Δ_s0 paket +8.15); İNCELE teşhisi "
    "H11 d1'de yapıldı ve kapandı: kazanç sıfır-dolgu imzası (Δ_0 +8.16 → gri −1.22 / önceki satır −0.57, R_G −0.15, R_S −0.07; "
    "uygulama hatası yok). Tamamlamanın amacı bu olumsuz bulgunun n=3'ü; s1/s2'de aynı imzanın yine > +8 vermesi beklenen sonuçtur, "
    "kuyruğu durdurması amacı boşa çıkarır. Seed-başı s1 tavan (b) (s0'daki yerleşik 'aralik' üst sınırının karşılığı) bu yüzden "
    "yerleşik kapıya KONMADI; yalnız ozel_kurallar'da UYARI. (2) PATOLOJİ kuralları DURDURUCU: s1 aşama 2'ye alındı (k4-h05'te 3), "
    "kapısı = NaN/sonlu (+ satırda nan_kes), şans düzeyi (satırda alt_sinir val_map50 ≥ 2.0, min_adim 30 — AYNEN), temiz çöküşü "
    "(val_map50 ≥ H01 eşli seed − 3.0; ONCELIK K.1 + H06 kart patoloji eşiği), epoch süresi (1–75 s, k4-h05 aşama 3 patoloji tavanı "
    "AYNEN), param, md_* plasebo sayaçları (k4-h05 sınırları AYNEN). İhlalde s2 BAŞLAMAZ (rc=3) → teşhis (beklenti-ihlali.md), "
    "ÖLDÜR değil. (3) Diğer tavanlar (a), (c)–(f) ve öldürme kuralları (i)–(v) ozel_kurallar'da k4-h05'teki seviyeleriyle AYNEN "
    "(özel kurallar kuyruğu hiçbir zaman durdurmaz: defter hücre 6, bilgi); tavan (a) seed-başı kuralı s1 kapısına KONMADI (k4-h05'te "
    "de son aşamadaydı = durdurucu değildi; H05 s0 tutma p30 0.907 eşiğe yakın, aynı imza). (4) k4-h05'in s0 kapısı (Δ_s0 paket ≥ +0.8, "
    "karartma ≥ −3, temiz ≥ −2, epoch ≤ 1.25×) tamamlamada UYGULANMAZ (ONCELIK K.4 H02-tamamlama emsali: 'kartın s0 kapısı uygulanmaz'). "
    "Temiz çöküşü eşiğinin yanlış durdurma riski (kural DEĞİŞMEDİ, bilgi): eşli temiz farkı σ ≈ √2 × 1.38 ≈ 1.95 (H01 σ); H05 s0 Δ temiz "
    "−1.01 merkez alınırsa P(Δ < −3) ≈ %15, merkez 0 ise ≈ %6. Durursa şef teşhisle s2'yi elle açabilir (patoloji yoksa).")


def oku(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kuru", default=None, help="çıktıları bu köke yaz (test; gerçek kuyruk/ dokunulmaz)")
    a = ap.parse_args()
    hedef_kok = Path(a.kuru) if a.kuru else WS
    jl, bj = hedef_kok / "kuyruk" / f"{AD}.jsonl", hedef_kok / "kuyruk" / f"{AD}.beklenti.json"
    for p in (jl, bj):
        if p.exists():
            raise SystemExit(f"DUR: {p} zaten var (ön-kayıt ezilmez)")
    for c in (WS / "runs").glob("*/config.json"):
        if str(oku(c).get("kuyruk") or "").startswith(AD):
            raise SystemExit(f"DUR: {AD} koşumu var ({c.parent.name}); ön-kayıt sonradan yazılmaz")

    satirlar = [json.loads(l) for l in (WS / "kuyruk" / "k4-h05.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    duman = [s for s in satirlar if s["asama"] == 1]
    tam = {s["seed"]: s for s in satirlar if s["asama"] == 3}
    assert len(duman) == 1 and sorted(tam) == ["1", "2"], "k4-h05.jsonl beklenen biçimde değil"
    yeni = []
    for s, asama in ((duman[0], 1), (tam["1"], 2), (tam["2"], 3)):
        y = copy.deepcopy(s)
        y["etiket"] = ON_EK + s["etiket"]
        y["asama"] = asama
        for k in ("varyant", "seed", "hipotez", "ebeveyn", "gpu_zorunlu", "zaman_siniri_dk", "kural", "komut"):
            assert y[k] == s[k]
        yeni.append(y)

    B5 = oku(WS / "kuyruk" / "k4-h05.beklenti.json")
    E = B5["ebeveyn_degerleri"]
    m0 = oku(WS / "runs" / H05_S0 / "metrics.json")
    anahtar = [k for k in E["s0"] if k != "paket_p30_eksi_p50"]
    h05_s0 = {k: m0[k] for k in anahtar if k in m0}
    h05_s0["paket_p30_eksi_p50"] = m0["val_map50_paket_p30_eksi_p50"]

    a3_eski = B5["asama"]["3"]["kurallar"]
    patoloji_turleri = {"param_sayisi", "md_oran_rgb_tam", "md_oran_rgb_blok", "md_oran_ir_tam", "md_oran_ir_blok", "md_ikisi_birden",
                        "md_blok_piksel_orani_ort", "md_oran_temiz", "md_tam_genislik_bant_orani", "epoch_sure_sn"}
    patoloji = [copy.deepcopy(r) for r in a3_eski if r["tur"] == "ikincil_aralik" and r["metrik"] in patoloji_turleri]
    assert len(patoloji) == len(patoloji_turleri)
    mekanik = {"tur": "aralik", "varyant": V, "alt": 0.0, "ust": 100.0,
               "kaynak": "mekanik (metrik tanımı, yüzde). Tavan (b) bilerek burada DEĞİL → ozel_kurallar (UYARI; _degisiklik_gunlugu)"}

    def temiz(seed):
        h = E[f"s{seed}"]["val_map50"]
        return {"tur": "ikincil_aralik", "metrik": "val_map50", "alt": h + TEMIZ_PATOLOJI, "ust": 100.0,
                "kaynak": f"PATOLOJİ temiz çöküşü (ONCELIK K.1 'temiz çöküşü durdurur'; eşik H06.md s0 kapısı Δ temiz ≥ −3.0): "
                          f"H01 s{seed} {h:.6f} − 3.0 (seed-eşli). k4-h05'in s0 kapısı (−2.0) tamamlamada uygulanmaz (ONCELIK K.4 emsali)"}

    a2 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 1}, mekanik, temiz("1")] + patoloji
    a3 = [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"}, {"tur": "min_kosum", "n": 1}, mekanik, temiz("2")] + \
         [copy.deepcopy(r) for r in a3_eski if r["tur"] == "ikincil_aralik" and r["metrik"].startswith("val_tutma__")] + patoloji

    ozel = []
    for r in B5["ozel_kurallar"]:
        if 3 not in r.get("asamalar", []):
            continue
        y = copy.deepcopy(r)
        y["asamalar"] = [3]
        if y["tur"] == "esli_fark" and y["metrik"] == "val_map50_paket_ort" and y.get("ust") == 8.0:
            assert y["seviye"] == "İHLAL"
            y["seviye"] = "UYARI"
            y["kaynak"] += (" — SEVİYE UYARI (k4-h05'te İHLAL): karar dışı; teşhis tahlil-H11-d1'de kapalı (sıfır-imza). "
                            "Kural ve eşik aynen. _degisiklik_gunlugu (1)")
        ozel.append(y)
    assert sum(1 for r in ozel if r.get("seviye") == "UYARI" and r["metrik"] == "val_map50_paket_ort" and r.get("ust") == 8.0) == 1

    t = datetime.now().strftime("%Y-%m-%d %H:%M")
    B = {
        "_aciklama": (
            f"ÖN-KAYIT (deney-yürütücü, {t}; hipotezler/H05.md mtime'ından (2026-12-08 23:21) SONRA, k4-h05b hiç başlatılmadan ÖNCE; "
            "üretici varyantlar/h05_dilim_dropout/beklenti_uret_h05b.py). H05-TAMAMLAMA: s1, s2 (sahne, 100 ep), Colab L4. Tetik "
            "hipotezler/BUDAMA.md §2 madde 1 (H11 d2: 'dolgu biçimi sonucu çevirir' n = 3 çiftte durmuyor → H05 protokol iddiasının tek "
            "dayanağı, ≥ 3 seed kuralı ONCELIK K.1). H05 KARARI (ÖLDÜR (vi), n = 1, s0 kapısı; sonuclar/tahlil-H11-d1.md) DEĞİŞMEZ; H05.md "
            "üst kısmı ve k4-h05.beklenti.json değiştirilmedi. Satırlar k4-h05.jsonl'ün duman ve s1/s2 satırlarıyla komut, kural (satır içi "
            "erken durdurma) ve zaman sınırı bakımından BİREBİR aynı (yalnız etiket öneki ve aşama numarası); seed kümesi ebeveyn H01 ile eşli "
            "{1, 2} (s0 k4-h05'te: runs/" + H05_S0 + "). Aşama 1 = Colab duman (paket k4c: k4b + EKLEME; bozulma.py/rakip_degerlendir.py "
            "k4b sürümüne pinli), k4-h05 aşama 1 kuralları AYNEN. Aşama 2 = s1 = PATOLOJİ KAPISI (geçmezse s2 başlamaz). Aşama 3 = s2 (son "
            "aşama; kuyruk sonrasında kapı koşmaz, kurallar tahlilciye girdi). Sonucun yönü (paket, DDIL, karartma) hiçbir aşamada "
            "DURDURMAZ. Tavanlar ve öldürme kuralları ozel_kurallar'da 3 seed üzerinden (s0 k4-h05 + s1/s2 k4-h05b; ebeveyn k4-h01, tek-modalite "
            "k3-yolo-v3; defter hücre 6: --kuyruklar k4-h05b,k4-h05,k4-h01,k3-yolo-v3) — bilgi; TUT/ÖLDÜR/İNCELE yazılmaz (karar değişmez). "
            "Sonraki adım (yerel, 0 L4): kuyruk/k4-h11-h05t.jsonl (H11 dolgu ek değerlendirmesi, s1/s2 ağırlıkları)."),
        "metrik": B5["metrik"],
        "yon": B5["yon"],
        "ebeveyn_degerleri": {
            "kaynak": E["kaynak"] + "; H05 s0 runs/" + H05_S0 + "/metrics.json (k4-h05 aşama 2, L4)",
            **{k: E[k] for k in ("s0", "s1", "s2", "ort_3seed", "std_3seed", "MDE_paket", "tek_modalite_ort_3seed", "param_sayisi")},
            "H05_s0": h05_s0,
        },
        "asama": {
            "1": {"aciklama": "DUMAN (Colab L4) — k4-h05 aşama 1 ile AYNI kurallar (kol yeni pakette aynı çalışıyor; param, md sayaçları, "
                              "test_ yok).", "kurallar": copy.deepcopy(B5["asama"]["1"]["kurallar"])},
            "2": {"aciklama": "s1 TAM (sahne, 100 ep) — YALNIZ PATOLOJİ KAPISI: sonlu, mekanik aralık, temiz çöküşü (H01 s1 − 3.0), epoch "
                              "süresi 1–75 s, param, md_* plasebo sayaçları (sınırlar k4-h05 aşama 3 AYNEN). İHLAL → s2 BAŞLAMAZ (rc=3), "
                              "teşhis (ÖLDÜR değil). Tavan (a)/(b) ve yön kuralı YOK (bkz. _degisiklik_gunlugu).", "kurallar": a2},
            "3": {"aciklama": "s2 TAM (sahne, 100 ep) — son aşama (kapı koşmaz; defter hücre 6 ve tahlilci okur). k4-h05 aşama 3 seed-başı "
                              "kuralları (tavan (a) dahil) + temiz çöküşü (H01 s2 − 3.0). beklenti_kontrol yalnız bu aşamanın koşumunu sayar "
                              "(n = 1); farkli_seedler_farkli s1↔s2 tahlilde (n = 1'de boş geçer).", "kurallar": a3},
        },
        "ozel_kurallar": ozel,
        "_degisiklik_gunlugu": [GUNLUK.format(t=t)],
    }
    jl.parent.mkdir(parents=True, exist_ok=True)
    jl.write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in yeni), encoding="utf-8")
    bj.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", jl, f"({len(yeni)} satır)")
    print("yazıldı:", bj, f"(aşama 2: {len(a2)} kural, aşama 3: {len(a3)} kural, ozel: {len(ozel)})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
