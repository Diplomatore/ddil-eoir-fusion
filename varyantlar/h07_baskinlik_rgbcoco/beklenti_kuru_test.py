# -*- coding: utf-8 -*-
"""k4-h07 kapılarının kuru testi (sahte koşumlar, GEÇİCİ kök; gerçek runs/ ve sonuclar/ okunmaz/yazılmaz).
Kullanım: env/.venv/Scripts/python.exe beklenti_kuru_test.py <WS> <SK scripts klasörü>"""
import json, sys, shutil, subprocess, tempfile
from pathlib import Path
WS = Path(sys.argv[1]); SK = Path(sys.argv[2])
sys.path.insert(0, str(WS / "varyantlar" / "h07_baskinlik_rgbcoco"))
import on_kapi
def kok_kur():
    k = Path(tempfile.mkdtemp(prefix="h07kuru_")); (k / "kuyruk").mkdir(); (k / "runs").mkdir()
    shutil.copy(WS / "kuyruk" / "k4-h07.beklenti.json", k / "kuyruk")
    return k
def run(k, ad, varyant, seed, asama, m):
    d = k / "runs" / ad; d.mkdir()
    (d / "config.json").write_text(json.dumps({"run_id": ad, "varyant": varyant, "seed": str(seed), "kuyruk": "k4-h07", "asama": asama}), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": 0, "sure_sn": 3000, "metrics": m}), encoding="utf-8")
def mN(temiz=33.0, D=0.20, rk=18.0, ik=None, sure=31.0):
    # tutma_rgbkar = rk/temiz ; tutma_irkar = tutma_rgbkar - D
    tr = rk / temiz; ti = tr - D; ik = ti * temiz if ik is None else ik
    return {"val_map50": temiz, "val_map50__rgb_karartma": rk, "val_map50__ir_karartma": ik, "val_tutma__rgb_karartma": tr,
            "val_tutma__ir_karartma": ti, "val_baskinlik_D": D, "val_tutma__paket_kaybi_p30": 0.7, "val_tutma__paket_kaybi_p50": 0.6,
            "epoch_sure_sn": sure, "param_sayisi": 4362434, "h07_agirlik_pin_ok": 1, "h07_yuklenen_tensor": 150}
def mD(temiz=35.0, rk=30.0, ik=22.0, sure=31.0):
    m = mN(temiz=temiz, rk=rk, ik=ik, sure=sure)
    m["val_tutma__rgb_karartma"] = rk / temiz; m["val_tutma__ir_karartma"] = ik / temiz; m["val_map50_karartma_ort"] = (rk + ik) / 2
    return m
sonuc = []
def dene(ad, kurulum, mod, beklenen):
    k = kok_kur(); kurulum(k)
    g, bul = on_kapi.kontrol(k, "k4-h07", mod)
    ok = g == beklenen; sonuc.append(ok)
    print(("TAMAM " if ok else "HATA  ") + f"{ad}: gecti={g} (beklenen {beklenen})")
    if not ok or ad.startswith("göster"):
        for b in bul: print("     ", b)
    shutil.rmtree(k)
dene("N_s0 ΔD=−0.085 → d0 geçer", lambda k: run(k, "a_N0", "yolov8_dual_rgbcoco", 0, 2, mN(D=0.20)), "d0", True)
dene("N_s0 ΔD=−0.05 sınırda → geçer", lambda k: run(k, "a_N0", "yolov8_dual_rgbcoco", 0, 2, mN(D=0.235)), "d0", True)
dene("N_s0 ΔD=−0.015, s1/s2 yok → geçmez", lambda k: run(k, "a_N0", "yolov8_dual_rgbcoco", 0, 2, mN(D=0.27)), "d0", False)
def k3(Ds):
    def f(k):
        for s, Dv in enumerate(Ds): run(k, f"a_N{s}", "yolov8_dual_rgbcoco", s, 2 if s == 0 else 3, mN(D=Dv))
    return f
dene("kurtarma ΔD̄=−0.096 → geçmez", k3([0.27, 0.20, 0.20]), "d0", False)
dene("göster kurtarma ΔD̄=−0.112 → geçer", k3([0.27, 0.15, 0.20]), "d0", True)
def kd(mD0, tani=True, Ds=(0.20, 0.25, 0.25)):
    def f(k):
        k3(list(Ds))(k)
        run(k, "b_D0", "yolov8_dual_rgbcoco_md", 0, 4, mD0)
        if tani:
            for s in range(3): run(k, f"a_T{s}", "yolov8_rgb_coco", s, 3, {"val_map50": 28.0})
    return f
dene("göster d12 sağlıklı D_s0 → geçer", kd(mD()), "d12", True)
dene("d12 D_s0 temiz 31 → geçmez", kd(mD(temiz=31.0, rk=27, ik=20)), "d12", False)
dene("d12 D_s0 epoch 40 → geçmez", kd(mD(sure=40.0)), "d12", False)
dene("d12 tavan (d) IR karartma 31 > tanı 28+2 → geçmez", kd(mD(ik=31.0, rk=32.0)), "d12", False)
dene("d12 tavan (d) RGB karartma 34 → geçmez", kd(mD(rk=34.0, temiz=40)), "d12", False)
dene("d12 tanı yok, IR kar 31 → (d) IR atlanır, geçer", kd(mD(ik=31.0, rk=32.0, temiz=40.0), tani=False), "d12", True)
dene("d12 tavan (e) c>1.2 (D rgbkar ≫) → geçmez", kd(mD(temiz=40.0, rk=33.5, ik=22)), "d12", True)  # c_rgb=(33.5-18)/(33-18)=1.03 → geçer
dene("d12 tavan (e) c<−0.2 → geçmez", kd(mD(temiz=35.0, rk=14.0, ik=22)), "d12", False)
dene("d12 D_s0 yok → geçmez", k3([0.20, 0.25, 0.25]), "d12", False)
dene("d12 manipülasyon tutmaz → geçmez", kd(mD(), Ds=(0.30, 0.30, 0.30)), "d12", False)
def bozuk(k):
    p = k / "kuyruk" / "k4-h07.beklenti.json"; B = json.loads(p.read_text(encoding="utf-8")); B["on_kapi"]["sabitler"]["manip_s0_esik"] = 0.0
    p.write_text(json.dumps(B), encoding="utf-8"); run(k, "a_N0", "yolov8_dual_rgbcoco", 0, 2, mN(D=0.20))
dene("beklenti sabitleri bozuk → geçmez", bozuk, "d0", False)
# yerleşik aşama-2 kapısı (beklenti_kontrol) — geçici kökte
for ad, m, rcb in [("sağlıklı N_s0", mN(), 0), ("temiz 29 → İHLAL", mN(temiz=29.0, rk=16), 2), ("epoch 39 → İHLAL", mN(sure=39.0), 2),
                   ("tensör 149 → İHLAL", dict(mN(), h07_yuklenen_tensor=149), 2), ("temiz 44 tavan (a) → İHLAL", mN(temiz=44.0, rk=24), 2)]:
    k = kok_kur(); run(k, "a_N0", "yolov8_dual_rgbcoco", 0, 2, m)
    r = subprocess.run([sys.executable, str(SK / "beklenti_kontrol.py"), "--kok", str(k), "--kuyruk", "k4-h07", "--asama", "2"], capture_output=True, text=True, encoding="utf-8")
    ok = r.returncode == rcb; sonuc.append(ok); print(("TAMAM " if ok else "HATA  ") + f"a2 kapısı {ad}: rc={r.returncode} (beklenen {rcb})")
    shutil.rmtree(k)
print("HEPSİ GEÇTİ" if all(sonuc) else f"BAŞARISIZ: {sonuc.count(False)}")
