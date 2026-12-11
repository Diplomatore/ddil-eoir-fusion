# -*- coding: utf-8 -*-
"""H11 dalga 3 (H05 s1/s2) — yerel kuyruk k4-h11-h05t'nin ÖN KOŞULLARI. Colab k4-h05b sonucu gelip sonuç zip'i WS'ye açıldıktan
SONRA, kuyruk başlatılmadan ÖNCE bir kez (şef) koşulur:

  1. runs/ içinde k4-h05b (ya da -devamN) kuyruğunun rc=0 yolov8_dual_md_dilim s1 ve s2 koşumlarını bulur (metrics.json +
     degerlendirme/eval_ozet.json yerelde olmalı). Biri yoksa DURUR.
  2. modeller.py'ye h05_s1 / h05_s2'yi dalga 3 olarak ekler (kart 'Ebeveyn' satırı: "Dalga 3 (gelince): H05 s1/s2"). Zaten varsa ve
     koşum kimliği aynıysa dokunmaz; farklıysa DURUR.
  3. queues/k4-h11-h05t.beklenti.json ön-kaydını yazar: beklenti_uret.py'nin AYNI formülleri (asama_sifir: tavan (a) ± 0.01, modelin
     KENDİ Colab metrics.json'ından; asama_ek: tavan (c), (d)); aşama 1 = ağırlık sayısı; ozel = tavan (e) seed-başı (H05 s1/s2 ↔ H01
     s1/s2; H01 ek koşumları k4-h11-d2-v3'te). Dosya varsa ya da k4-h11-h05t koşumu varsa DURUR (ön-kayıt sonradan yazılmaz/ezilmez).

Kullanım (env/.venv ya da uv Python; torch gerekmez):
  <python> variants/h11_padding/h05t_hazirla.py              # gerçek
  <python> variants/h11_padding/h05t_hazirla.py --kuru <kök>  # test: <kök>/runs okunur, modeller.py ve beklenti <kök>'e yazılır
"""
import argparse
import importlib
import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
sys.path.insert(0, str(BURADA))
AD = "k4-h11-h05t"
KAYNAK_KUYRUK = "k4-h05b"
VARYANT = "yolov8_dual_md_dilim"
SEEDLER = ("1", "2")
DALGA3_ISARET = "    # Dalga 3 (gelince; koşum kimlikleri henüz yok): h05_s1/s2, h02_s1/s2, h06_s0–s2 → buraya eklenir\n"


def oku(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def h05b_kosumlari(kok):
    out = {}
    for d in sorted((kok / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj, dj = oku(c), oku(dn)
        kq = str(cj.get("kuyruk") or "")
        if (kq == KAYNAK_KUYRUK or kq.startswith(KAYNAK_KUYRUK + "-devam")) and cj.get("varyant") == VARYANT \
                and str(cj.get("seed")) in SEEDLER and dj.get("rc") == 0:
            out[str(cj["seed"])] = d.name          # ad sırası → en yeni kazanır (beklenti_ozel ile aynı)
    eksik = [s for s in SEEDLER if s not in out]
    if eksik:
        raise SystemExit(f"DUR: {KAYNAK_KUYRUK} rc=0 {VARYANT} seed {eksik} yerelde yok (sonuç zip'i açıldı mı?)")
    for s, r in out.items():
        for f in ("metrics.json", "degerlendirme/eval_ozet.json"):
            if not (kok / "runs" / r / f).exists():
                raise SystemExit(f"DUR: runs/{r}/{f} yok")
    return out


def modeller_ekle(yol, kosum):
    s = yol.read_text(encoding="utf-8")
    eklenecek = []
    for sd, run in sorted(kosum.items()):
        m = re.search(rf'"h05_s{sd}": _m\("([^"]+)"', s)
        if m:
            if m.group(1) != run:
                raise SystemExit(f"DUR: modeller.py h05_s{sd} = {m.group(1)} ≠ {run}")
            continue
        eklenecek.append(f'    "h05_s{sd}": _m("{run}", "yolov8_dual", "h05", {sd}, 3),\n')
    if eklenecek:
        assert s.count(DALGA3_ISARET) == 1, "modeller.py dalga 3 işaret satırı bulunamadı"
        s = s.replace(DALGA3_ISARET, DALGA3_ISARET + "".join(eklenecek))
        yol.write_text(s, encoding="utf-8")
    print(f"modeller.py: {len(eklenecek)} satır eklendi ({yol})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kuru", default=None)
    a = ap.parse_args()
    kok = Path(a.kuru).resolve() if a.kuru else WS
    hedef = kok / "queues" / f"{AD}.beklenti.json"
    if hedef.exists():
        raise SystemExit(f"DUR: {hedef} zaten var (ön-kayıt ezilmez)")
    for c in (kok / "runs").glob("*/config.json"):
        if str(oku(c).get("kuyruk") or "").startswith(AD):
            raise SystemExit(f"DUR: {AD} koşumu var ({c.parent.name}); beklenti sonradan yazılmaz")
    kosum = h05b_kosumlari(kok)
    myol = BURADA / "modeller.py"
    if a.kuru:
        (kok / "kod").mkdir(exist_ok=True)
        kopya = kok / "kod" / "modeller.py"
        if not kopya.exists():
            kopya.write_text(myol.read_text(encoding="utf-8"), encoding="utf-8")
        myol = kopya
    modeller_ekle(myol, kosum)
    spec = importlib.util.spec_from_file_location("modeller_h05t", myol)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    import beklenti_uret as BU
    BU.MODELLER = M.MODELLER
    BU.ref = lambda k: oku(kok / "runs" / M.MODELLER[k]["run"] / "metrics.json")
    anahtar = [f"h05_s{s}" for s in SEEDLER]
    d3 = M.DALGALAR[3]
    ozel = []
    for sd in SEEDLER:
        for f in ("gri", "satir"):
            ozel.append({"tur": "esli_fark", "varyant": "h11_h05", "referans": "h11_h01", "metrik": f"h11_D__{f}", "seedler": [sd],
                         "ust": 2.0, "eksik_seviye": "UYARI", "seviye": "İHLAL", "asamalar": [3],
                         "kaynak": f"H11.md tavan (e): D_{f}(H05) − D_{f}(H01) > +2.0 → imza dışı hata (seed {sd}; H01 ek koşumu k4-h11-d2-v3)"})
    t = datetime.now().strftime("%Y-%m-%d %H:%M")
    B = {"_aciklama": (
            f"ÖN-KAYIT (deney-yürütücü üreticisi variants/h11_padding/h05t_hazirla.py, {t}; H11.md mtime'ından SONRA, {AD}'nin hiçbir koşumu "
            "yokken). YEREL kuyruk (GTX 1650, 0 L4), kademeli: H11 dalga 3 = H05 s1/s2 (Colab k4-h05b: "
            + ", ".join(f"s{s} {r}" for s, r in sorted(kosum.items())) + "). aşama 1 = ağırlık kopyası (Drive → runs/<id>/egitim/weights/, "
            "sha256 → agirliklar.json; dalga 3 kaydı); aşama 2 = sıfır-dolgu yeniden değerlendirme (tavan (a), DURDURUR — L4↔GTX farkı d1/d2'de "
            "tetiklemişti, eşik gevşetilmez, preds testiyle İNCELE); aşama 3 = 4 ek senaryo (son aşama, bilgi). Sonucun yönü durdurmaz. "
            "H01 s1/s2 eşleri k4-h11-d2-v2/-v3'te (tekrar koşulmaz). Etiket H05 | H01 n = 3: `scripts/analysis/h11_padding.py ozet --dalga 3`. "
            "Özel kurallar: beklenti_ozel.py --kuyruklar k4-h11-h05t,k4-h11-d2-v3,k4-h11-d1-v2 --asama 3."),
         "metrik": "h11_ana", "yon": "max", "kart_beklenti_bantlari": BU.KART_BANTLARI,
         "asama": {
             "1": {"aciklama": "ağırlık kopyası + sha256 (agirlik_kopyala.py --dalga 3)", "kurallar": [
                 {"tur": "sonlu"},
                 {"tur": "aralik", "varyant": "h11_agirlik_h05t", "alt": len(d3), "ust": len(d3),
                  "kaynak": f"modeller.py dalga 3 = {len(d3)} model ({', '.join(d3)}) bu beklenti yazılırken"},
                 {"tur": "min_kosum", "n": 1}]},
             "2": {"aciklama": "sıfır-dolgu yeniden değerlendirme — tavan (a): H05 s1, s2", "kurallar": BU.asama_sifir(anahtar)},
             "3": {"aciklama": "4 ek senaryo — son aşama, kurallar bilgi amaçlı: H05 s1, s2", "kurallar": BU.asama_ek(anahtar, None)}},
         "ozel_kurallar": ozel,
         "_degisiklik_gunlugu": [f"{t} (h05t_hazirla.py): ilk ön-kayıt, {AD} kuyruğunun hiçbir koşumu yokken; modeller.py dalga 3'e "
                                 + ", ".join(f"h05_s{s}" for s in sorted(kosum)) + " eklendi."]}
    hedef.parent.mkdir(parents=True, exist_ok=True)
    hedef.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", hedef)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
