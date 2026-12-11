# -*- coding: utf-8 -*-
"""H07 ÖN-KAPI — kartın (hipotezler/H07.md) 's0 kapıları' satırının Kol D tarafı (yalnız stdlib).

Neden ayrı betik: kartın MANİPÜLASYON KAPISI bir VEYA kuralı ("ΔD_s0 ≤ −0.05 YA DA n = 3'te ΔD̄ ≤ −0.10") ve
kapanma oranı c / K gibi türetilmiş büyüklükler içeriyor; `beklenti_ozel.py` kuralları VE ile birleştirir ve c'yi
hesaplamaz. Bu yüzden kart sabitleri burada (kart metninden aynen) ve kuyruk/k4-h07.beklenti.json 'on_kapi'
alanında yazılıdır; ikisi `--denetle-beklenti` ile karşılaştırılır (farklıysa rc 3).

Kuyruktaki yeri: k4-h07 aşama 4 = Kol D (D_s0, D_s1, D_s2). Her Kol D satırı (varyant_kos.py --on-kapi ...)
eğitime başlamadan ÖNCE bu kapıyı koşar; GEÇMEZSE eğitim yok (0 L4), rc 3, RUN_DIR/ON_KAPI_IHLAL.json.
  --on-kapi d0  (D_s0'dan önce):  MANİPÜLASYON KAPISI
  --on-kapi d12 (D_s1, D_s2'den önce): MANİPÜLASYON KAPISI + D_s0 PATOLOJİ KAPISI (+ tavan (a)–(e) D_s0 üzerinde)
N_s0 patoloji kapısı yerleşik aşama-2 kapısıdır (beklenti_kontrol.py, kuyruk.py çağırır).

MANİPÜLASYON KAPISI (kart): ΔD_s0 = D(N_s0) − 0.285 ≤ −0.05 → GEÇ. Tutmazsa ve N_s0, N_s1, N_s2 üçü de bittiyse
  ΔD̄ = ort_s D(N_s) − 0.319 ≤ −0.10 → GEÇ (kartın önceden yazılmış kurtarma dalı). İkisi de tutmazsa Kol D KOŞMAZ
  (kart etiketi: MANİPÜLASYON BAŞARISIZ). D = val_tutma__rgb_karartma − val_tutma__ir_karartma (seed başına).
  NOT (sıra sapması, beyanlı): kartın 'Sıra' satırı N_s0 → kapı → D_s0 → N_s1, D_s1, … der; kurtarma dalının
  (n = 3) aynı kuyrukta otomatik çalışabilmesi için N_s1/N_s2 Kol D'den ÖNCE koşar (aşama 3). Seed kümesi ve
  kapı eşikleri değişmez; yalnız sıra.
PATOLOJİ (D_s0): temiz(D_s0) ≥ 35.28 − 3.0 = 32.28 · epoch_sure_sn ≤ 1.25 × 30.74 = 38.425 · tavan (a) temiz ≤ 43.7 ·
  (b) karartma ort. tutma ≤ 0.92 ve her karartma tutması ≤ 1.00 · (c) paket p30/p50 tutma ≤ 0.95 · (d) RGB karartma
  ≤ 33.83 ve IR karartma ≤ ort(tanı kolu temiz) + 2 (tanı kolu 3 seed bittiyse; değilse atlanır, kart) ·
  (e) c ∈ [−0.20, 1.20] (RGB ve IR karartma, D_s0 − N_s0 eşli) ve |K(RGB-COCO)_s0 − 0.317| ≤ 1.0 · yükleme
  birim testi geçti (h07_agirlik_pin_ok = 1, h07_yuklenen_tensor = 150).

Kullanım:  python on_kapi.py --on-kapi d0|d12 [--kok WS] [--kuyruk k4-h07]   Çıkış: 0 GEÇTİ · 3 GEÇMEDİ/veri yok
"""
import argparse
import json
import math
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]

# Kart sabitleri (hipotezler/H07.md; 'Bilinen değerler' ve 's0 kapıları' satırları) — beklenti.json 'on_kapi' ile aynı olmalı
SABIT = {
    "D_taban_s0": 0.285, "D_taban_ort": 0.319, "manip_s0_esik": -0.05, "manip_n3_esik": -0.10,
    "K_sifirdan_ort": 0.317,
    "temiz_D_s0_alt": 32.28, "epoch_D_ust": 38.425,
    "tavan_a_temiz": 43.7, "tavan_b_kar_ort_tutma": 0.92, "tavan_b_tek_tutma": 1.00, "tavan_c_paket_tutma": 0.95,
    "tavan_d_rgbkar": 33.83, "tavan_d_irkar_tani_pay": 2.0, "tavan_e_c_alt": -0.20, "tavan_e_c_ust": 1.20,
    "tavan_e_dK": 1.0, "param": 4362434, "yuklenen_tensor": 150,
}
TOL = 1e-9  # kayan nokta: eşik "≤" kapsayıcı (ör. 0.235 − 0.285 = −0.04999…)
N, D, T = "yolov8_dual_rgbcoco", "yolov8_dual_rgbcoco_md", "yolov8_rgb_coco"


def kosumlar(kok: Path, kuyruk: str):
    """varyant → seed → (run_id, metrics) (rc 0; kuyruk adı birebir ya da '-devamN'; aynı (varyant, seed) → en yeni)."""
    out = {}
    for d in sorted((kok / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        try:
            cj = json.loads(c.read_text(encoding="utf-8")); dj = json.loads(dn.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        kq = str(cj.get("kuyruk") or "")
        if not (kq == kuyruk or kq.startswith(kuyruk + "-devam")):
            continue
        if dj.get("rc") == 0 and dj.get("metrics"):
            out.setdefault(cj["varyant"], {})[str(cj.get("seed"))] = (d.name, dj["metrics"])
    return out


def _f(m, k):
    x = m.get(k)
    return float(x) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None


def D_degeri(m):
    a, b = _f(m, "val_tutma__rgb_karartma"), _f(m, "val_tutma__ir_karartma")
    return None if a is None or b is None else a - b


def manipulasyon(K, bul):
    n = K.get(N, {})
    if "0" not in n:
        bul.append(("YOK", "manipülasyon", "N_s0 (yolov8_dual_rgbcoco s0, rc 0) yok")); return False
    d0 = D_degeri(n["0"][1])
    if d0 is None:
        bul.append(("YOK", "manipülasyon", "N_s0 D hesaplanamadı (tutma alanları yok)")); return False
    dd0 = d0 - SABIT["D_taban_s0"]
    if dd0 <= SABIT["manip_s0_esik"] + TOL:
        bul.append(("OK", "manipülasyon", f"ΔD_s0 = {d0:.4f} − {SABIT['D_taban_s0']} = {dd0:+.4f} ≤ {SABIT['manip_s0_esik']} → Kol D açık"))
        return True
    bul.append(("BİLGİ", "manipülasyon", f"ΔD_s0 = {dd0:+.4f} > {SABIT['manip_s0_esik']} → kurtarma dalı (n = 3) denetleniyor"))
    if not all(s in n for s in ("0", "1", "2")):
        bul.append(("İHLAL", "manipülasyon", f"N seed'leri eksik ({sorted(n)}) → n = 3 kurtarma dalı değerlendirilemez; Kol D KOŞMAZ"))
        return False
    ds = [D_degeri(n[s][1]) for s in ("0", "1", "2")]
    if any(x is None for x in ds):
        bul.append(("İHLAL", "manipülasyon", "N seed'lerinde D hesaplanamadı")); return False
    ddn = sum(ds) / 3 - SABIT["D_taban_ort"]
    ok = ddn <= SABIT["manip_n3_esik"] + TOL
    bul.append(("OK" if ok else "İHLAL", "manipülasyon",
                f"ΔD̄(n=3) = ort({', '.join(f'{x:.4f}' for x in ds)}) − {SABIT['D_taban_ort']} = {ddn:+.4f} "
                + ("≤" if ok else ">") + f" {SABIT['manip_n3_esik']}" + ("" if ok else " → MANİPÜLASYON BAŞARISIZ; Kol D KOŞMAZ (kart)")))
    return ok


def patoloji_D0(K, bul):
    d, n, t = K.get(D, {}), K.get(N, {}), K.get(T, {})
    if "0" not in d:
        bul.append(("İHLAL", "patoloji", "D_s0 (yolov8_dual_rgbcoco_md s0, rc 0) yok → D_s1/D_s2 başlamaz")); return False
    m, mn = d["0"][1], n["0"][1]
    iyi = True

    def kontrol(ad, x, alt=None, ust=None):
        nonlocal iyi
        if x is None:
            bul.append(("İHLAL", ad, "değer yok")); iyi = False; return
        ok = (alt is None or x >= alt) and (ust is None or x <= ust)
        bul.append(("OK" if ok else "İHLAL", ad, f"{x:.4f} ∈ [{alt}, {ust}]" if ok else f"{x:.4f} ∉ [{alt}, {ust}]"))
        iyi = iyi and ok

    temiz = _f(m, "val_map50")
    kontrol("patoloji temiz(D_s0) ≥ H01 s0 − 3", temiz, alt=SABIT["temiz_D_s0_alt"])
    kontrol("patoloji epoch_sure_sn ≤ 1.25 × H01", _f(m, "epoch_sure_sn"), ust=SABIT["epoch_D_ust"])
    kontrol("yükleme pin", _f(m, "h07_agirlik_pin_ok"), alt=1, ust=1)
    kontrol("yükleme tensör", _f(m, "h07_yuklenen_tensor"), alt=SABIT["yuklenen_tensor"], ust=SABIT["yuklenen_tensor"])
    kontrol("param_sayisi", _f(m, "param_sayisi"), alt=SABIT["param"], ust=SABIT["param"])
    kontrol("tavan (a) temiz", temiz, ust=SABIT["tavan_a_temiz"])
    kar = [_f(m, "val_map50__rgb_karartma"), _f(m, "val_map50__ir_karartma")]
    kontrol("tavan (b) karartma ort. tutma", None if None in kar or not temiz else (sum(kar) / 2) / temiz, ust=SABIT["tavan_b_kar_ort_tutma"])
    for k in ("val_tutma__rgb_karartma", "val_tutma__ir_karartma"):
        kontrol(f"tavan (b) {k}", _f(m, k), ust=SABIT["tavan_b_tek_tutma"])
    for k in ("val_tutma__paket_kaybi_p30", "val_tutma__paket_kaybi_p50"):
        kontrol(f"tavan (c) {k}", _f(m, k), ust=SABIT["tavan_c_paket_tutma"])
    kontrol("tavan (d) RGB karartma ≤ IR-only + 2", kar[0], ust=SABIT["tavan_d_rgbkar"])
    if all(s in t for s in ("0", "1", "2")):
        tt = [_f(t[s][1], "val_map50") for s in ("0", "1", "2")]
        if None in tt:
            kontrol("tavan (d) IR karartma ≤ tanı temiz + 2", None)
        else:
            kontrol("tavan (d) IR karartma ≤ tanı temiz + 2", kar[1], ust=round(sum(tt) / 3 + SABIT["tavan_d_irkar_tani_pay"], 4))
    else:
        bul.append(("BİLGİ", "tavan (d) IR karartma", f"tanı kolu 3 seed bitmedi ({sorted(t)}) → kart: yalnız (a)–(c), (e)"))
    # (e) kapanma oranları, D_s0 − N_s0 eşli; açık = N temiz − N senaryo
    c = {}
    tN = _f(mn, "val_map50")
    for sen in ("rgb_karartma", "ir_karartma"):
        xN, xD = _f(mn, f"val_map50__{sen}"), _f(m, f"val_map50__{sen}")
        acik = None if tN is None or xN is None else tN - xN
        c[sen] = None if acik is None or xD is None or abs(acik) < 1e-9 else (xD - xN) / acik
        kontrol(f"tavan (e) c({sen})", c[sen], alt=SABIT["tavan_e_c_alt"], ust=SABIT["tavan_e_c_ust"])
    if None not in c.values():
        Ks0 = c["rgb_karartma"] - c["ir_karartma"]
        kontrol("tavan (e) |ΔK_s0| = |K(RGB-COCO)_s0 − K̄(sıfırdan)|", abs(Ks0 - SABIT["K_sifirdan_ort"]), ust=SABIT["tavan_e_dK"])
    return iyi


def beklenti_denetle(kok: Path, kuyruk: str, bul):
    bp = kok / "kuyruk" / f"{kuyruk}.beklenti.json"
    if not bp.exists():
        bul.append(("YOK", "beklenti", f"{bp} yok")); return False
    B = json.loads(bp.read_text(encoding="utf-8"))
    S = (B.get("on_kapi") or {}).get("sabitler")
    if S != SABIT:
        bul.append(("YOK", "beklenti", "beklenti.json on_kapi.sabitler ≠ on_kapi.py SABIT (ön-kayıt tutarsız)")); return False
    return True


def kontrol(kok=WS, kuyruk="k4-h07", mod="d0"):
    """Dönüş: (gecti, bulgular)."""
    kok = Path(kok); bul = []
    if not beklenti_denetle(kok, kuyruk, bul):
        return False, bul
    K = kosumlar(kok, kuyruk)
    ok = manipulasyon(K, bul)
    if mod == "d12":
        ok = patoloji_D0(K, bul) and ok
    return ok, bul


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--on-kapi", choices=["d0", "d12"], required=True)
    ap.add_argument("--kok", default=str(WS))
    ap.add_argument("--kuyruk", default="k4-h07")
    a = ap.parse_args()
    g, bul = kontrol(a.kok, a.kuyruk, a.on_kapi)
    for s, k, m in bul:
        print(f"[{s}] {k}: {m}")
    print("ÖN-KAPI", "GEÇTİ" if g else "GEÇMEDİ", f"({a.on_kapi})")
    return 0 if g else 3


if __name__ == "__main__":
    sys.exit(main())
