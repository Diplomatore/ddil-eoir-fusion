# -*- coding: utf-8 -*-
"""kuyruk/k4-h05.beklenti.json ÖN-KAYIT üreticisi (bir kez; k4-h05'in HİÇBİR koşumu yokken). Eşikler hipotezler/H05.md'den
AYNEN (s0 kapısı, tavanlar (a)–(f), öldürme (i)–(v), MDE_paket); sayısal sınırlar ebeveyn H01'in gerçek metrics.json
değerlerinden (k4-h01, runs/20261207-*_yolov8_dual_md_s{0,1,2}) ve tek-modalite tabanlarından (k3-yolo-v3) formülle.
Dosya varsa ya da k4-h05 koşumu varsa DURUR (ön-kayıt üzerine yazılmaz).

Kullanım: <python> varyantlar/h05_dilim_dropout/beklenti_uret.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
CIKTI = WS / "kuyruk" / "k4-h05.beklenti.json"
V = "yolov8_dual_md_dilim"
REF = "yolov8_dual_md"
PARAM = 4362434
H01_RUN = {"0": "20261207-044840_yolov8_dual_md_s0", "1": "20261207-054530_yolov8_dual_md_s1",
           "2": "20261207-064208_yolov8_dual_md_s2"}
ANAHTAR = ["val_map50_paket_ort", "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50", "val_map50_karartma_ort",
           "val_map50__ir_karartma", "val_map50__rgb_karartma", "val_map50", "val_map50_ddil_ort", "val_map50_bozulma_ort",
           "val_map50_foto_ort", "val_map50_gorulmemis_ort", "val_tutma__paket_kaybi_p30", "val_tutma__paket_kaybi_p50",
           "epoch_sure_sn", "gecikme_ms", "param_sayisi"]


def kuyruk_metrikleri(kuyruk, varyant):
    out = {}
    for c in (WS / "runs").glob("*/config.json"):
        cj = json.loads(c.read_text(encoding="utf-8"))
        dn = c.parent / ".done"
        if cj.get("kuyruk") == kuyruk and cj.get("varyant") == varyant and dn.exists():
            dj = json.loads(dn.read_text(encoding="utf-8"))
            if dj.get("rc") == 0:
                out[str(cj["seed"])] = (c.parent.name, dj["metrics"])
    assert sorted(out) == ["0", "1", "2"], (kuyruk, varyant, sorted(out))
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if CIKTI.exists():
        raise SystemExit(f"DUR: {CIKTI} zaten var (ön-kayıt üzerine yazılmaz)")
    for c in (WS / "runs").glob("*/config.json"):
        if str(json.loads(c.read_text(encoding="utf-8")).get("kuyruk") or "").startswith("k4-h05"):
            raise SystemExit(f"DUR: k4-h05 koşumu var ({c.parent.name}) → beklenti artık ön-kayıt olamaz")
    H = kuyruk_metrikleri("k4-h01", REF)
    for s, rid in H01_RUN.items():
        assert H[s][0] == rid, (s, H[s][0], rid)          # kartın adlandırdığı ebeveyn koşumları
    h = {s: {k: H[s][1][k] for k in ANAHTAR} for s in H}
    for s in h:
        h[s]["paket_p30_eksi_p50"] = h[s]["val_map50__paket_kaybi_p30"] - h[s]["val_map50__paket_kaybi_p50"]
    rgb = kuyruk_metrikleri("k3-yolo-v3", "yolov8_rgb"); ir = kuyruk_metrikleri("k3-yolo-v3", "yolov8_ir")
    rgb_ort = mean(rgb[s][1]["val_map50"] for s in rgb); ir_ort = mean(ir[s][1]["val_map50"] for s in ir)
    s0 = h["0"]
    sig_paket = stdev(h[s]["val_map50_paket_ort"] for s in h)
    mde_hesap = max(1.3, 3.04 * sig_paket)
    MDE = 2.15                                           # kart değeri (ön-kayıtlı; hesap 2.145 → kartta 2.15)
    assert abs(mde_hesap - 2.145) < 0.001, mde_hesap
    ort3 = {k: mean(h[s][k] for s in h) for k in ("epoch_sure_sn", "gecikme_ms", "val_map50_paket_ort", "val_map50_ddil_ort",
                                                    "val_map50", "val_map50_karartma_ort", "val_map50_bozulma_ort")}
    IR_TAVAN, RGB_TAVAN = 27.88, 33.83                   # kart (c) (= RGB-only 25.88 + 2, IR-only 31.83 + 2; cipa §6 kural 1)
    assert abs(rgb_ort + 2 - IR_TAVAN) < 0.01 and abs(ir_ort + 2 - RGB_TAVAN) < 0.01, (rgb_ort, ir_ort)
    EPOCH_UST = 1.25 * s0["epoch_sure_sn"]
    md_kural = lambda alt, ust, pik, kaynak_ek: [  # noqa: E731
        *[{"tur": "ikincil_aralik", "metrik": f"md_oran_{m}", "alt": alt, "ust": ust,
           "kaynak": f"H05.md 'Değişen tek şey' + 'Plasebo denetimi': {m} ≈ 0.075 (u bandı genişliği). {kaynak_ek}"}
          for m in ("rgb_tam", "rgb_blok", "ir_tam", "ir_blok")],
        {"tur": "ikincil_aralik", "metrik": "md_ikisi_birden", "alt": 0, "ust": 0,
         "kaynak": "H05.md 'Değişen tek şey': iki modalite asla birlikte bozulmaz"},
        {"tur": "ikincil_aralik", "metrik": "md_blok_piksel_orani_ort", "alt": pik[0], "ust": pik[1],
         "kaynak": f"H05.md 'Plasebo denetimi': blok modunda sıfırlanan piksel oranı ort ≈ 0.4 (= E[q], q ~ U(0.2, 0.6); "
                   f"birim_test T3 sentetik 20k: 0.4007). {kaynak_ek}"}]
    B = {
        "_aciklama": (
            "ÖN-KAYIT (deney-yürütücü, " + datetime.now().strftime("%Y-%m-%d %H:%M") + "; hipotezler/H05.md mtime'ından (2026-12-08 10:56) "
            "SONRA, kuyruk k4-h05 hiç başlatılmadan ÖNCE; üretici varyantlar/h05_dilim_dropout/beklenti_uret.py, değerler ebeveyn H01'in "
            "metrics.json'larından formülle). Kaynak: H05.md 's0 kapısı', 'Literatürde görülmemiş kadar iyi eşiği' (a)–(f), "
            "'Öldürme kuralı' (i)–(vi), 'Yan etkiler' (param, plasebo denetimi) ve uygulama notu (duman birim testleri). Aşama eşlemesi "
            "(H02/H04 deseni): 1 = Colab duman (yolov8_dual_md_dilim_duman, m3fd_duman, 2 ep, 320); 2 = s0 tam (sahne, 100 ep) = KARTIN "
            "s0 KAPISI; 3 = s1, s2 tam. KAPI METRİĞİ ('metrik') = val_map50_paket_ort = kartın ANA metriği. Ebeveyn H01 bu kuyrukta YOK "
            "(k4-h01'de) → yerleşik 'yon_vs'/'tavan' kullanılamaz; s0 kapısı H01 s0 değerlerinden sabit sınırlara çevrildi "
            "(ebeveyn_degerleri.s0; kart: 'Δ_s0 ... H01 s0'a göre'). KURAL AYRIMI (tur-1 dersi, H02 ile aynı): seed-başı tanımlı kurallar "
            "(s0 kapısı; n=1'de tavanlar s0-eşli; tavan (a) 'herhangi bir seed'de'; param; plasebo sayaçları; epoch süresi) "
            "beklenti_kontrol'de. Δ̄ (seed-ortalaması farkı) tanımlı tavanlar (b),(d),(e),(f) ve ortalama tanımlı (c) ile öldürme "
            "kuralları YALNIZ ozel_kurallar'da (scripts/beklenti_ozel.py; esli_fark / esli_fark_fark / esli_oran seed-eşli, ebeveyn "
            "k4-h01, tek-modalite k3-yolo-v3; defter hücre 6: --kuyruklar k4-h05,k4-h01,k3-yolo-v3). Aşama 2 ozel kuralları s0 "
            "kapısının seed-eşli ÇAPRAZ DENETİMİDİR (yerleşik kapıyla aynı eşikler, gerçek H01 s0 metriğinden). Aşama 3 son aşamadır: "
            "kuyruk.py ondan sonra kapı koşmaz; aşama 3 kuralları tahlilciye kırmızı bayrak / öldürme girdisidir, TUT/ÖLDÜR/İNCELE "
            "kararı deney-tahlilci'de. Tavan (f) (Δ̄p30 − Δ̄p50 > +3) s0'da yerleşik kapıda metrics.json'daki "
            "val_map50_paket_p30_eksi_p50 (= p30 − p50, yalnız H05 kolu yazar) ile: Δ_s0p30 − Δ_s0p50 = (p30 − p50)_H05 − (p30 − p50)_H01s0 "
            "≤ 3 ⇔ val_map50_paket_p30_eksi_p50 ≤ 3 + (p30 − p50)_H01s0. 'Ebeveynden gerçekten farklı' (plasebo): md_oran_rgb_blok / "
            "md_oran_ir_blok > 0 (blok modu devrede; sayaçlar egitim/md_sayim.json → metrics.json) + s0 alt sınırı Δ_s0(paket) ≥ +0.8. "
            "Temiz görüntüler ve bozulan görüntü kümesi H01 ile birebir aynı (birim_test T1: H01 s0/s1/s2 md_sayim 100 ep eşleşti)."),
        "metrik": "val_map50_paket_ort",
        "yon": "max",
        "ebeveyn_degerleri": {
            "kaynak": "runs/" + ", runs/".join(H01_RUN.values()) + " (metrics.json; kuyruk k4-h01, L4); kart H05.md s0 kapısı satırı",
            **{f"s{s}": {**{k: h[s][k] for k in ANAHTAR}, "paket_p30_eksi_p50": h[s]["paket_p30_eksi_p50"]} for s in ("0", "1", "2")},
            "ort_3seed": ort3,
            "std_3seed": {"val_map50_paket_ort": sig_paket, "val_map50": stdev(h[s]["val_map50"] for s in h),
                          "val_map50_ddil_ort": stdev(h[s]["val_map50_ddil_ort"] for s in h)},
            "MDE_paket": {"deger": MDE, "hesap": mde_hesap,
                          "formul": f"max(1.3, 3.04 · σ_paket(H01, n=3)) = max(1.3, 3.04 · {sig_paket:.4f} = {mde_hesap:.4f}) → kart 2.15",
                          "kaynak": "H05.md 'Öldürme kuralı' (H02 kartındaki formülün aynısı; H01 seed değerleri 22.297 / 20.890 / 21.686); "
                                    "karar kuralı (i) — deney-tahlilci uygular, kapı değil (ozel_kurallar'da UYARI)"},
            "tek_modalite_ort_3seed": {"yolov8_rgb.val_map50": rgb_ort, "yolov8_ir.val_map50": ir_ort,
                                       "kaynak": "k3-yolo-v3; H05.md tavan (c) 27.88 = RGB-only + 2, 33.83 = IR-only + 2"},
            "param_sayisi": {"deger": PARAM, "kaynak": "H05.md 'Yan etkiler': değişmemeli (mimari H01 ile aynı); yerel duman "
                                                       "20261208-110921_yolov8_dual_md_dilim_duman_yerel_s0"},
        },
        "asama": {
            "1": {
                "aciklama": ("DUMAN (Colab L4) — yeni kol (yolov8_dual_md_dilim → varyantlar/h05_dilim_dropout/egit.py DilimTrainer) Colab "
                             "ortamında çalışıyor mu; metrics.json standart şemada, türetilmiş + md_* alanları var, test_ anahtarı yok "
                             "(rakip_kos assert), param 4.362.434, blok modu devrede. 2 epoch'ta mAP ≈ 0 beklenir. Maskeler yalnız "
                             "(seed, epoch, batch, B, H, W)'ye bağlı → Colab dumanı yerel dumanla aynı sayımları verir (yerel: rgb_tam 0.0625, "
                             "rgb_blok 0.1016, ir_tam 0.0938, ir_blok 0.0547, blok piksel 0.428). n=128 → oran sınırları mekanik (geniş)."),
                "kurallar": [
                    {"tur": "sonlu"},
                    {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "metrik tanımı gereği mAP50 ∈ [0,100] (yüzde); 2 epoch'ta ~0 (yerel duman 0.00)"},
                    {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM, "kaynak": "H05.md 'Yan etkiler' (değişmemeli)"},
                    *md_kural(0.02, 0.15, (0.2, 0.6), "Duman n=128 (σ ≈ 0.023) → mekanik sınır."),
                    {"tur": "ikincil_aralik", "metrik": "val_map50_paket_p30_eksi_p50", "alt": -100.0, "ust": 100.0,
                     "kaynak": "mekanik: tavan (f) için türetilmiş alan yazılıyor"},
                    {"tur": "min_kosum", "n": 1}]},
            "2": {
                "aciklama": ("ÖN-UÇUŞ = s0 TAM KOŞUM (sahne, 100 ep) = H05.md 's0 kapısı' AYNEN, H01 s0'a göre (seed-eşli Δ_s0): "
                             "Δ_s0(paket ort.) ≥ +0.8, Δ_s0(karartma ort.) ≥ −3.0, Δ_s0(temiz) ≥ −2.0, tavan bayrağı (a)–(f) yok (n=1'de "
                             "s0-eşli), epoch_sure_sn ≤ 1.25 × 30.74. H01 s0 değerleri sabit sınırlara çevrildi. Ek: param ve plasebo "
                             "sayaçları (blok modu devrede, oranlar ≈ 0.075, ikisi birden 0, blok piksel ≈ 0.4, tam genişlik bant < %1). "
                             "İHLAL → kuyruk DURUR (s1/s2 başlamaz); kart: s0 koşulu → ÖLDÜR (n=1, erken durdurma), tavan bayrağı → İNCELE "
                             "(teşhis) — kararı deney-tahlilci yazar. Kartın risk notu (kural DEĞİŞMEDİ): temiz koşulu H01 temiz σ 1.38 "
                             "yüzünden gürültülü, gerçek etki sıfırken rastgele kalma ≈ %9–15."),
                "kurallar": [
                    {"tur": "sonlu"},
                    {"tur": "aralik", "varyant": V, "alt": s0["val_map50_paket_ort"] + 0.8, "ust": s0["val_map50_paket_ort"] + 8.0,
                     "kaynak": (f"ALT: H05.md s0 kapısı Δ_s0(paket ort.) ≥ +0.8 → H01 s0 {s0['val_map50_paket_ort']:.6f} + 0.8 (kart: tek-seed "
                                "paket farkı σ ≈ 1.0; etki +2.5 ise geçme ≈ %96, sıfırsa ≈ %21). ÜST: tavan (b) Δ paket > +8.0 (n=1'de s0-eşli; "
                                "GF paket açığı 4.90 × 1.6; HA-MLPD en büyük göreli etki ≈ +7.6)")},
                    {"tur": "ikincil_aralik", "metrik": "val_map50_karartma_ort", "alt": s0["val_map50_karartma_ort"] - 3.0, "ust": 100.0,
                     "kaynak": f"H05.md s0 kapısı Δ_s0(karartma ort.) ≥ −3.0 → H01 s0 {s0['val_map50_karartma_ort']:.6f} − 3.0"},
                    {"tur": "ikincil_aralik", "metrik": "val_map50", "alt": s0["val_map50"] - 2.0, "ust": s0["val_map50"] + 3.0,
                     "kaynak": (f"ALT: H05.md s0 kapısı Δ_s0(temiz) ≥ −2.0 → H01 s0 {s0['val_map50']:.6f} − 2.0. ÜST: tavan (d) Δ temiz > +3 "
                                "(n=1'de s0-eşli)")},
                    {"tur": "ikincil_aralik", "metrik": "val_map50_ddil_ort", "alt": 0.0, "ust": s0["val_map50_ddil_ort"] + 5.0,
                     "kaynak": f"H05.md tavan (e) Δ DDIL > +5.0 (n=1'de s0-eşli) → H01 s0 {s0['val_map50_ddil_ort']:.6f} + 5.0"},
                    {"tur": "ikincil_aralik", "metrik": "val_map50_paket_p30_eksi_p50", "alt": -100.0, "ust": 3.0 + s0["paket_p30_eksi_p50"],
                     "kaynak": (f"H05.md tavan (f) Δp30 − Δp50 > +3 (n=1'de s0-eşli) ⇔ (p30 − p50)_H05 > 3 + (p30 − p50)_H01s0 = 3 + "
                                f"{s0['paket_p30_eksi_p50']:.6f}")},
                    {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p30", "alt": 0.0, "ust": 0.95,
                     "kaynak": "H05.md tavan (a): herhangi bir seed'de val_tutma__paket_kaybi_p30 > 0.95 (cipa §6 kural 2; H01 en çok 0.66)"},
                    {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 0.95,
                     "kaynak": "H05.md tavan (a): herhangi bir seed'de val_tutma__paket_kaybi_p50 > 0.95 (cipa §6 kural 2)"},
                    {"tur": "ikincil_aralik", "metrik": "val_map50__ir_karartma", "alt": 0.0, "ust": IR_TAVAN,
                     "kaynak": "H05.md tavan (c): IR karartma > 27.88 (RGB-only + 2; cipa §6 kural 1; H01 kartıyla aynı)"},
                    {"tur": "ikincil_aralik", "metrik": "val_map50__rgb_karartma", "alt": 0.0, "ust": RGB_TAVAN,
                     "kaynak": "H05.md tavan (c): RGB karartma > 33.83 (IR-only + 2; cipa §6 kural 1)"},
                    {"tur": "ikincil_aralik", "metrik": "epoch_sure_sn", "alt": 1, "ust": EPOCH_UST,
                     "kaynak": f"H05.md s0 kapısı epoch_sure_sn ≤ 1.25 × H01 s0 30.74 = {EPOCH_UST:.3f} (kart gösterimi 38.4)"},
                    {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM, "kaynak": "H05.md 'Yan etkiler' (değişmemeli: 4.362.434)"},
                    *md_kural(0.065, 0.085, (0.38, 0.42), "100 ep ≈ 294.800 görüntü → σ ≈ 0.0005; sınır mekanik (yalnız uygulama hatasını yakalar)."),
                    {"tur": "ikincil_aralik", "metrik": "md_oran_temiz", "alt": 0.68, "ust": 0.72,
                     "kaynak": "H05.md 'Değişen tek şey': temiz oran 0.70 (H01 ile aynı)"},
                    {"tur": "ikincil_aralik", "metrik": "md_tam_genislik_bant_orani", "alt": 0.0, "ust": 0.01,
                     "kaynak": "H05.md uygulama notu duman birim testi (4): ≥16 ardışık tam-sıfır satır içeren blok görüntü oranı < %1 (640; birim_test T4 0.0020)"},
                    {"tur": "min_kosum", "n": 1}]},
            "3": {
                "aciklama": ("TAM — s1, s2 (sahne, 100 ep). Son aşama (kuyruk.py bundan sonra kapı koşmaz; defter hücre 6 bilgi amaçlı koşar). "
                             "Burada YALNIZ seed-başı tanımlı kurallar: mekanik (sonlu, seed'ler farklı, koşum sayısı), tavan (a) (kart: "
                             "'herhangi bir seed'de'), param, plasebo sayaçları, epoch süresi patoloji tavanı. Tavanlar (b)–(f) ve öldürme "
                             "(i)–(v) Δ̄ / ortalama üzerinden tanımlı → ozel_kurallar (aşama 3, s0+s1+s2, ebeveyn k4-h01). beklenti_kontrol "
                             "yalnız bu aşamanın koşumlarını sayar (s0 aşama 2'de) → min_kosum 2 = toplam 3 seed. Seed-eşli Δ̄, t-testi, blok "
                             "tutarlılığı, MDE ve ÖLDÜR/TUT/İNCELE kararı deney-tahlilci'de."),
                "kurallar": [
                    {"tur": "sonlu"},
                    {"tur": "farkli_seedler_farkli"},
                    {"tur": "min_kosum", "n": 2},
                    {"tur": "aralik", "varyant": V, "alt": 0.0, "ust": 100.0,
                     "kaynak": "mekanik (metrik tanımı, yüzde). Δ̄ tavanı (b) bilerek burada DEĞİL → ozel_kurallar (3 seed, ebeveyn k4-h01)"},
                    {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p30", "alt": 0.0, "ust": 0.95,
                     "kaynak": "H05.md tavan (a): herhangi bir seed'de > 0.95"},
                    {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 0.95,
                     "kaynak": "H05.md tavan (a): herhangi bir seed'de > 0.95"},
                    {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM, "kaynak": "H05.md 'Yan etkiler'; deterministik"},
                    *md_kural(0.065, 0.085, (0.38, 0.42), "Her seed (100 ep)."),
                    {"tur": "ikincil_aralik", "metrik": "md_oran_temiz", "alt": 0.68, "ust": 0.72, "kaynak": "H05.md: temiz oran 0.70"},
                    {"tur": "ikincil_aralik", "metrik": "md_tam_genislik_bant_orani", "alt": 0.0, "ust": 0.01,
                     "kaynak": "H05.md duman birim testi (4) (< %1)"},
                    {"tur": "ikincil_aralik", "metrik": "epoch_sure_sn", "alt": 1, "ust": 75,
                     "kaynak": "patoloji tavanı (k4-h01/k4-h02 ile aynı). Kartın 1.25× öldürme eşiği (v) ortalama üzerinden → ozel_kurallar"}]},
        },
    }
    S3 = {"seedler": ["0", "1", "2"], "min_n": 3, "eksik_seviye": "UYARI"}
    S0 = {"seedler": ["0"], "min_n": 1, "eksik_seviye": "İHLAL"}
    ek = lambda m, **k: {"varyant": V, "referans": REF, "metrik": m, **k}  # noqa: E731
    B["ozel_kurallar"] = [
        # --- aşama 2: s0 kapısının seed-eşli çapraz denetimi (gerçek H01 s0 metriğinden; yerleşik kapıyla aynı eşikler)
        {"tur": "esli_fark", "asamalar": [2], **ek("val_map50_paket_ort", alt=0.8, ust=8.0), **S0, "seviye": "İHLAL",
         "kaynak": "H05.md s0 kapısı Δ_s0(paket ort.) ≥ +0.8; tavan (b) ≤ +8 (s0-eşli)"},
        {"tur": "esli_fark", "asamalar": [2], **ek("val_map50_karartma_ort", alt=-3.0), **S0, "seviye": "İHLAL",
         "kaynak": "H05.md s0 kapısı Δ_s0(karartma ort.) ≥ −3.0"},
        {"tur": "esli_fark", "asamalar": [2], **ek("val_map50", alt=-2.0, ust=3.0), **S0, "seviye": "İHLAL",
         "kaynak": "H05.md s0 kapısı Δ_s0(temiz) ≥ −2.0; tavan (d) ≤ +3 (s0-eşli)"},
        {"tur": "esli_fark", "asamalar": [2], **ek("val_map50_ddil_ort", ust=5.0), **S0, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (e) Δ DDIL ≤ +5 (s0-eşli)"},
        {"tur": "esli_fark_fark", "asamalar": [2], **ek("val_map50__paket_kaybi_p30", metrik2="val_map50__paket_kaybi_p50", ust=3.0), **S0,
         "seviye": "İHLAL", "kaynak": "H05.md tavan (f) Δp30 − Δp50 ≤ +3 (s0-eşli)"},
        {"tur": "esli_oran", "asamalar": [2], **ek("epoch_sure_sn", ust=1.25), **S0, "seviye": "İHLAL",
         "kaynak": "H05.md s0 kapısı epoch_sure_sn ≤ 1.25 × H01 s0"},
        # --- aşama 3: tavanlar (kırmızı bayrak → TUT yok, İNCELE) — Δ̄ seed-eşli (n = 3), ebeveyn k4-h01
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50_paket_ort", ust=8.0), **S3, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (b): Δ̄(paket ort.) > +8.0"},
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50", ust=3.0), **S3, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (d): Δ̄(temiz) > +3 (tek seed farkı tetiklemez — tur-1 dersi)"},
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50_ddil_ort", ust=5.0), **S3, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (e): Δ̄(DDIL) > +5.0"},
        {"tur": "esli_fark_fark", "asamalar": [3], **ek("val_map50__paket_kaybi_p30", metrik2="val_map50__paket_kaybi_p50", ust=3.0), **S3,
         "seviye": "İHLAL", "kaynak": "H05.md tavan (f) geometri tutarlılığı: Δ̄p30 − Δ̄p50 > +3"},
        {"tur": "capraz_tavan", "asamalar": [3], "varyant": V, "metrik": "val_map50__ir_karartma", "referans": "yolov8_rgb",
         "referans_metrik": "val_map50", "en_cok": 2.0, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (c) IR karartma > 27.88 = RGB-only + 2 (ortalamalar; referans k3-yolo-v3)"},
        {"tur": "capraz_tavan", "asamalar": [3], "varyant": V, "metrik": "val_map50__rgb_karartma", "referans": "yolov8_ir",
         "referans_metrik": "val_map50", "en_cok": 2.0, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (c) RGB karartma > 33.83 = IR-only + 2 (ortalamalar; referans k3-yolo-v3)"},
        {"tur": "seed_aralik", "asamalar": [3], "varyant": V, "metrik": "val_tutma__paket_kaybi_p30", "ust": 0.95, **S3, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (a): herhangi bir seed'de > 0.95"},
        {"tur": "seed_aralik", "asamalar": [3], "varyant": V, "metrik": "val_tutma__paket_kaybi_p50", "ust": 0.95, **S3, "seviye": "İHLAL",
         "kaynak": "H05.md tavan (a): herhangi bir seed'de > 0.95"},
        # --- aşama 3: öldürme kuralları (karar kuralı → UYARI; ÖLDÜR/TUT/İNCELE kararını deney-tahlilci verir)
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50_paket_ort", alt=MDE), **S3, "seviye": "UYARI",
         "kaynak": f"H05.md ÖLDÜR (i): Δ̄(paket ort.) < MDE_paket {MDE} (formül ebeveyn_degerleri.MDE_paket)"},
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50_ddil_ort", alt=0.0), **S3, "seviye": "UYARI",
         "kaynak": "H05.md ÖLDÜR (ii): Δ̄(DDIL) < 0"},
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50_karartma_ort", alt=-2.0), **S3, "seviye": "UYARI",
         "kaynak": "H05.md ÖLDÜR (iii): Δ̄(karartma ort.) < −2.0 (eşit bütçe bedelinin üst sınırı)"},
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50", alt=-1.0), **S3, "seviye": "UYARI",
         "kaynak": "H05.md ÖLDÜR (iv): Δ̄(temiz) < −1.0 (koruma)"},
        {"tur": "esli_oran", "asamalar": [3], **ek("epoch_sure_sn", ust=1.25), **S3, "seviye": "UYARI",
         "kaynak": "H05.md ÖLDÜR (v): epoch_sure_sn > 1.25 × H01"},
        {"tur": "esli_oran", "asamalar": [3], **ek("gecikme_ms", ust=1.5), **S3, "seviye": "UYARI",
         "kaynak": "H05.md ÖLDÜR (v): gecikme_ms > 1.5 × H01"},
        {"tur": "esli_fark", "asamalar": [3], **ek("val_map50_bozulma_ort", alt=0.0), **S3, "seviye": "UYARI",
         "kaynak": "H05.md TUT koşulu Δ̄(mPC) ≥ 0 (bilgi; durma sayacı: mPC < +1.0 → konu.md K5 kuralı)"},
        {"tur": "metrik_aralik", "asamalar": [2, 3], "varyant": V, "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM, "seviye": "İHLAL",
         "kaynak": "H05.md 'Yan etkiler' (değişmemeli)"},
    ]
    B["_degisiklik_gunlugu"] = [
        f"{datetime.now():%Y-%m-%d %H:%M} (deney-yürütücü): ilk ön-kayıt; kuyruk k4-h05 (4 satır: a1 duman, a2 s0, a3 s1+s2) ile birlikte, "
        "hiçbir k4-h05 koşumu yokken. Kuru doğrulama: varyantlar/h05_dilim_dropout/beklenti_kuru_test.py."]
    CIKTI.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", CIKTI)
    print(f"s0 kapısı: paket ∈ [{s0['val_map50_paket_ort'] + 0.8:.4f}, {s0['val_map50_paket_ort'] + 8:.4f}] · karartma ≥ "
          f"{s0['val_map50_karartma_ort'] - 3:.4f} · temiz ∈ [{s0['val_map50'] - 2:.4f}, {s0['val_map50'] + 3:.4f}] · DDIL ≤ "
          f"{s0['val_map50_ddil_ort'] + 5:.4f} · p30−p50 ≤ {3 + s0['paket_p30_eksi_p50']:.4f} · epoch ≤ {EPOCH_UST:.3f} · MDE {MDE} ({mde_hesap:.4f})")


if __name__ == "__main__":
    main()
