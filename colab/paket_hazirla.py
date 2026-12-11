#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
paket_hazirla.py — Colab (hedef D, L4) için Drive'a konacak kod paketini üretir: WS/colab/k4c-paket.zip
ve onu (defterler + OKU-BENI ile) Drive for desktop klasörüne kopyalar:
  2026-12-09 (K4c): çıktı YENİ ADLA (k4c-paket.zip); k4b-paket.zip (sürüm 545b129aeffd; k4_h02b/k4_h07/k4_h06 ona bağlı) ARTIK
  YAZILMAZ. k4c = k4b + YALNIZ EKLEME (k4-h05b kuyruğu + beklenti, h05_slice_dropout/beklenti_uret_h05b.py, defter k4_h05b).
  H11 yaması alan scripts/bozulma.py, rakip_degerlendir.py, DEGRADATION.md Colab paketinde k4b SÜRÜMÜNE PİNLİ (PIN_K4B: baytlar
  k4b-paket.zip'ten colab/pin_k4b/'ye çıkarılır, sha256 k4b PAKET.json ile doğrulanır) → H05 s1/s2, s0 ve H01 ile aynı
  değerlendirme koduyla ölçülür; Colab'da açılan k4c, koşan/devam eden k4b defterlerinin dosyalarını DEĞİŞTİRMEZ (main'de denetlenir).
  2026-12-08 (K4b): çıktı YENİ ADLA (k4b-paket.zip). k3-paket.zip (sürüm eef690140d51; k4_h05 onu kullanır) bu betikle
  ARTIK YAZILMAZ. Sürüm = colab/ HARİÇ içerik özeti (defterler BEKLENEN_PAKET olarak sürümü gömdüğü için; tam özet
  'surum_tam'). 'kapsar' = bu paketin bayt-aynı davranışla içerdiği eski sürümler (KAPSAR; defter koruması onları kabul eder).
  Eklenenler: k4-h02b, k4-h06 (+ uret_k4_h06_beklenti.py; beklenti seçmeli), k4-h07 kuyrukları; varyantlar h06_slice_gate,
  h07_dominance_rgbcoco (+ agirlik/yolov8n.pt, sha256 doğrulanır); defterler k4_h02b/k4_h06/k4_h07 (+ korumalı k4_h05).
  k4-h09 (yerel GTX) ve h09_gate_intervention pakete GİRMEZ.
  <DRIVE_KOK>\\DDIL-eoir-guvenilirlik-fuzyon\\  (Colab: <DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon)

İçerik (zip kökü = Drive'daki çalışma kökü KOK):
  scripts/          rakip_kos.py, rakip_degerlendir.py, bozulma.py, m3fd_gorunum.py, _egit_cft.py, _egit_rgbt.py,
                    beklenti_ozel.py, veri_hazirla.py (K2), DEGRADATION.md
  baselines/            cft/ (@fb591c9) ve yolov11rgbt/ (@9cc2e20) — .git HARİÇ, baytlar aynen; agirliklar/yolov5l.pt
                    (CFT README ön-eğitim ağırlığı, sha256 doğrulanır); SETUP.md, PATCHES.md
  queues/           k3-yolo.jsonl/.beklenti.json, k3-cft.jsonl/.beklenti.json, k4-h01.jsonl/.beklenti.json,
                    k4-h02.jsonl/.beklenti.json, k4-h05.jsonl/.beklenti.json (ön-kayıt); k4-h04.jsonl + uret_k4_h04_beklenti.py (beklenti.json CFT taban
                    bitince şef tarafından üretilir → varsa pakete girer, yoksa defter k4_h04 hücre 1'de DURUR)
  variants/       K4 varyant kodu: h01_modality_dropout/ (egit.py, birim_test.py, README.md), h02_spatial_gate/
                    (moduller.py, egit.py, degerlendir.py, testler, README.md), h04_cft_finetune/ (egit.py, varyant_kos.py,
                    on_kapi.py, testler, README.md), h05_slice_dropout/ (egit.py, beklenti_uret.py, testler, README.md);
                    smoke/ çıktıları HARİÇ
  orkestra/         SK kopyası: kosum.py, kuyruk.py, beklenti_kontrol.py, leaderboard.py, replikasyon_kapisi.py
                    (dashboard_guncelle.py BİLEREK yok)
  data/splits/      bölme listeleri (küçük; veri_hazirla.py bunları OKUR, yeniden üretmez) + data_manifest.{json,md}
  env/              requirements.lock, requirements-colab.txt
  colab/            k3_baseline.ipynb, k3_cft.ipynb, k4_h01.ipynb, k4_h02.ipynb, k4_h04.ipynb, k4_h05.ipynb, OKU-BENI.md
  PAKET.json        sürüm (içerik özeti) + dosya SHA256 listesi
HARİÇ: data/ görüntüleri ve raw zip (Colab'da Drive'daki M3FD_Detection.zip ya da gdown), env/.venv, runs/, cache/,
       __pycache__, .git, *.pt (yolov5l.pt dışında)

Drive'a kopyalama: k3-paket.zip her zaman; defterler (Drive kökündeki .ipynb) YALNIZ Drive'da yoksa kopyalanır. Var olan bir
defter (Colab'da açık/koşan defter çıktılarıyla otomatik kaydedilir; ör. koşan CFT oturumunun k3_cft.ipynb'si) üzerine
YAZILMAZ — farklıysa uyarı verilir; bilerek değiştirmek için --defter-uzerine-yaz (2026-12-07, K4 H02).

Kullanım (uv Python 3.11):
  PYTHONIOENCODING=utf-8 <uv-python> colab/paket_hazirla.py [--drive "<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon"] [--drive-yok]
      [--defter-uzerine-yaz]
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WS = Path(__file__).resolve().parents[1]
SK = WS / "tools"
CIKTI = WS / "colab" / "k4c-paket.zip"   # k3-paket.zip (k4_h05 → eef690140d51) ve k4b-paket.zip (→ 545b129aeffd) dokunulmaz
KAPSAR = ["eef690140d51", "545b129aeffd"]   # k3: mevcut kollar bayt-aynı (h06 geriye_uyum_testi); k4b: k4c = k4b + yalnız ekleme (main denetler)
K4B_ZIP, K4B_SURUM = WS / "colab" / "k4b-paket.zip", "545b129aeffd"
PIN_K4B = ["scripts/bozulma.py", "scripts/rakip_degerlendir.py", "scripts/DEGRADATION.md"]   # H11 yaması Colab'a GİRMEZ (k4b baytları)
PIN_DIR = WS / "colab" / "pin_k4b"
DRIVE_VARSAYILAN = Path("<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon")
ORKESTRA = ["kosum.py", "kuyruk.py", "beklenti_kontrol.py", "leaderboard.py", "replikasyon_kapisi.py"]
SCRIPTS = ["rakip_kos.py", "rakip_degerlendir.py", "bozulma.py", "m3fd_gorunum.py", "_egit_cft.py", "_egit_rgbt.py",
           "beklenti_ozel.py", "veri_hazirla.py", "DEGRADATION.md"]
HARIC_PARCA = {"__pycache__", ".git", ".venv"}
HARIC_UZANTI = {".pyc", ".pth", ".pt", ".ckpt", ".npz", ".tmp", ".cache"}
YOLOV5L_SHA = "3edc11d910d99b744b01138c2f05c58e81f91d9a307d5ee1409e01ac6857ddbf"
YOLOV8N_SHA = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"   # H07 (coco_agirlik.SHA256)
DEFTERLER = ["k3_baseline.ipynb", "k3_cft.ipynb", "k4_h01.ipynb", "k4_h02.ipynb", "k4_h04.ipynb", "k4_h05.ipynb",
             "k4_h02b.ipynb", "k4_h06.ipynb", "k4_h07.ipynb", "k4_h05b.ipynb", "OKU-BENI.md"]
VARYANTLAR = {"h01_modality_dropout": {"duman"}, "h02_spatial_gate": {"duman"},
              "h04_cft_finetune": {"duman"}, "h05_slice_dropout": {"duman"},
              "h06_slice_gate": {"duman"}, "h07_dominance_rgbcoco": {"duman", "agirlik"}}   # varyant klasörü → pakete GİRMEYEN alt klasörler (yerel duman çıktıları)
SECMELI_BEKLENTI = {"k4-h04", "k4-h06"}   # beklenti.json'u sonradan (taban sonuçlarından) üretilen kuyruklar: varsa girer, yoksa atlanır


def k4b_meta():
    with zipfile.ZipFile(K4B_ZIP) as z:
        m = json.loads(z.read("PAKET.json"))
    assert m["surum"] == K4B_SURUM, f"k4b-paket.zip sürümü {m['surum']} ≠ {K4B_SURUM}"
    return m


def pin_hazirla():
    """PIN_K4B dosyalarını k4b-paket.zip'ten colab/pin_k4b/'ye çıkarır (yoksa); sha256 k4b PAKET.json ile doğrulanır."""
    m = k4b_meta()
    with zipfile.ZipFile(K4B_ZIP) as z:
        for ad in PIN_K4B:
            hedef = PIN_DIR / ad
            if not hedef.exists():
                hedef.parent.mkdir(parents=True, exist_ok=True)
                hedef.write_bytes(z.read(ad))
            assert hashlib.sha256(hedef.read_bytes()).hexdigest() == m["dosyalar"][ad], f"pin sha256 uyuşmuyor: {ad}"
    return {ad: PIN_DIR / ad for ad in PIN_K4B}


def topla(defterler=True):
    girdiler = []
    pin = pin_hazirla()

    def agac(kok: Path, onek: str):
        for p in sorted(kok.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(kok)
            if HARIC_PARCA & set(rel.parts) or p.suffix in HARIC_UZANTI:
                continue
            girdiler.append((p, f"{onek}/{rel.as_posix()}"))

    for ad in SCRIPTS:
        girdiler.append((pin.get(f"scripts/{ad}", WS / "scripts" / ad), f"scripts/{ad}"))
    agac(WS / "baselines" / "cft", "baselines/cft")
    agac(WS / "baselines" / "yolov11rgbt", "baselines/yolov11rgbt")
    w = WS / "baselines" / "agirliklar" / "yolov5l.pt"
    if w.exists():
        assert hashlib.sha256(w.read_bytes()).hexdigest() == YOLOV5L_SHA, "yolov5l.pt sha256 uyuşmuyor"
        girdiler.append((w, "baselines/agirliklar/yolov5l.pt"))
    for ad in ("SETUP.md", "PATCHES.md"):
        girdiler.append((WS / "baselines" / ad, f"baselines/{ad}"))
    for ad in ("k3-yolo", "k3-yolo-v2", "k3-teshis-v1", "k3-yolo-v3", "k3-cft", "k3-cft-v2", "k4-h01", "k4-h02", "k4-h04", "k4-h05",
               "k4-h02b", "k4-h06", "k4-h07", "k4-h05b"):
        girdiler.append((WS / "queues" / f"{ad}.jsonl", f"queues/{ad}.jsonl"))
        if ad not in SECMELI_BEKLENTI or (WS / "queues" / f"{ad}.beklenti.json").exists():
            girdiler.append((WS / "queues" / f"{ad}.beklenti.json", f"queues/{ad}.beklenti.json"))
    girdiler.append((WS / "queues" / "uret_k4_h04_beklenti.py", "queues/uret_k4_h04_beklenti.py"))
    girdiler.append((WS / "queues" / "uret_k4_h06_beklenti.py", "queues/uret_k4_h06_beklenti.py"))
    for ad in ORKESTRA:
        girdiler.append((SK / ad, f"orkestra/{ad}"))
    for ad, haric in VARYANTLAR.items():
        kok = WS / "variants" / ad
        for p in sorted(kok.rglob("*")):
            rel = p.relative_to(kok)
            if p.is_file() and not (haric & set(rel.parts[:1])) and not (HARIC_PARCA & set(rel.parts))                     and p.suffix not in HARIC_UZANTI:
                girdiler.append((p, f"variants/{ad}/{rel.as_posix()}"))
    w8 = WS / "variants" / "h07_dominance_rgbcoco" / "agirlik" / "yolov8n.pt"
    assert hashlib.sha256(w8.read_bytes()).hexdigest() == YOLOV8N_SHA, "yolov8n.pt sha256 uyuşmuyor (H07 pin)"
    girdiler.append((w8, "variants/h07_dominance_rgbcoco/agirlik/yolov8n.pt"))
    agac(WS / "data" / "splits", "data/splits")
    for ad in ("data_manifest.json", "data_manifest.md"):
        if (WS / "data" / ad).exists():
            girdiler.append((WS / "data" / ad, f"data/{ad}"))
    girdiler.append((WS / "env" / "requirements.lock", "env/requirements.lock"))
    girdiler.append((WS / "env" / "requirements-colab.txt", "env/requirements-colab.txt"))
    for ad in (DEFTERLER if defterler else []):
        girdiler.append((WS / "colab" / ad, f"colab/{ad}"))
    eksik = [str(k) for k, _ in girdiler if not k.exists()]
    if eksik:
        raise SystemExit("HATA: eksik dosya(lar):\n  " + "\n  ".join(eksik))
    return girdiler


def surum_hesapla(girdiler):
    """Sürüm = colab/ HARİÇ dosyaların SHA256 listesinin özeti (defterler sürümü gömer → döngü olmasın)."""
    d = {ad: hashlib.sha256(k.read_bytes()).hexdigest() for k, ad in girdiler if not ad.startswith("colab/")}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def defter_surumleri():
    """Korumalı defterlerin gömülü BEKLENEN_PAKET'i → {defter: (paket adı, sürüm)}."""
    import re
    out = {}
    for ad in DEFTERLER:
        if not ad.endswith(".ipynb"):
            continue
        kod = "".join("".join(c["source"]) for c in json.loads((WS / "colab" / ad).read_text(encoding="utf-8"))["cells"])
        b = re.search(r"BEKLENEN_PAKET = '([0-9a-f]+)'", kod)
        p = re.search(r"PAKET = KOK / '([^']+)'", kod)
        if b:
            out[ad] = (p.group(1), b.group(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default=str(DRIVE_VARSAYILAN))
    ap.add_argument("--drive-yok", action="store_true", help="yalnız WS/colab/k3-paket.zip üret, Drive'a kopyalama")
    ap.add_argument("--defter-uzerine-yaz", action="store_true",
                    help="Drive'da var olan defterlerin üzerine yaz (vars.: yazma — Colab'da açık defterin çıktıları korunur)")
    ap.add_argument("--defter-guncelle", default="",
                    help="virgüllü defter adları: Drive'da varsa da üzerine yazılır (ör. k4_h05.ipynb; korumalı yeniden üretim)")
    a = ap.parse_args()
    assert CIKTI.name not in ("k3-paket.zip", "k4b-paket.zip"), "k3/k4b paketleri bu betikle yazılmaz (defterler sürümlerine bağlı)"
    girdiler = topla()
    dosyalar = {ad: hashlib.sha256(k.read_bytes()).hexdigest() for k, ad in girdiler}
    # K4c: k4b + YALNIZ EKLEME — k4b'deki her colab/ dışı dosya bayt-aynı olmalı ('kapsar' iddiasının denetimi)
    k4b = k4b_meta()["dosyalar"]
    farkli = [ad for ad, h in k4b.items() if not ad.startswith("colab/") and dosyalar.get(ad) != h]
    assert not farkli, f"k4c, k4b dosyalarını değiştiriyor/siliyor (kapsar geçersiz): {farkli}"
    eklenen = sorted(ad for ad in dosyalar if ad not in k4b)
    print("k4b'ye göre eklenen:", eklenen)
    print("k4b'ye göre değişen colab/:", sorted(ad for ad, h in k4b.items() if ad.startswith("colab/") and dosyalar.get(ad) != h))
    surum = surum_hesapla(girdiler)
    surum_tam = hashlib.sha256(json.dumps(dosyalar, sort_keys=True).encode()).hexdigest()[:12]
    gomulu = defter_surumleri()
    yanlis = {d: v for d, v in gomulu.items() if v[0] == CIKTI.name and v[1] != surum}
    assert not yanlis, f"defterlere gömülü BEKLENEN_PAKET bu paketin sürümü ({surum}) değil: {yanlis} → önce colab/defter_uret.py"
    meta = {"surum": surum, "surum_tam": surum_tam, "surum_kapsami": "colab/ hariç içerik özeti", "kapsar": KAPSAR,
            "olusturma": datetime.now().isoformat(timespec="seconds"), "defter_paketleri": gomulu,
            "konu": "DDIL EO/IR güvenilirlik füzyonu",
            "kuyruklar": ["k3-cft-v2", "k4-h01", "k4-h02", "k4-h04", "k4-h05", "k4-h02b", "k4-h06", "k4-h07", "k4-h05b"],
            "pin_k4b": {ad: dosyalar[ad] for ad in PIN_K4B},
            "k4_h06_beklenti": (WS / "queues" / "k4-h06.beklenti.json").exists(),
            "k4_h04_beklenti": (WS / "queues" / "k4-h04.beklenti.json").exists(),
            "rakip": {"cft": "DocF/multispectral-object-detection@fb591c9b163177c0e950db08e213e24ddc912d41",
                      "yolov11rgbt": "wandahangFY/YOLOv11-RGBT@9cc2e208a3d3e8452e15b5ef47e1c536766aa1f7"},
            "dosyalar": dosyalar}
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(CIKTI, "w", zipfile.ZIP_DEFLATED) as z:
        for k, ad in girdiler:
            z.write(k, ad)
        z.writestr("PAKET.json", json.dumps(meta, ensure_ascii=False, indent=1))
    with zipfile.ZipFile(CIKTI) as z:
        bozuk = [ad for ad, h in dosyalar.items() if hashlib.sha256(z.read(ad)).hexdigest() != h]
        assert not bozuk, f"zip doğrulaması başarısız: {bozuk}"
        adlar = z.namelist()
    assert not any(x.startswith(("runs/", "cache/")) or "/.git/" in x or "/.venv/" in x for x in adlar)
    assert not any(x.startswith("data/") and not (x.startswith("data/splits/") or x.startswith("data/data_manifest"))
                   for x in adlar), "veri görüntüsü pakete girmemeli"
    print(f"yazıldı: {CIKTI}")
    print(f"sürüm {surum} · {len(adlar)} dosya · {CIKTI.stat().st_size / 1e6:.1f} MB")
    for ust in sorted({x.split('/')[0] for x in adlar}):
        print(f"  {ust:<10} {sum(1 for x in adlar if x.split('/')[0] == ust)} dosya")
    if not a.drive_yok:
        d = Path(a.drive)
        if not d.parent.exists():
            print(f"UYARI: Drive klasörü yok/bağlı değil: {d.parent} → elle yükle (OKU-BENI.md)")
            return 0
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CIKTI, d / CIKTI.name)
        h_yerel, h_drive = (hashlib.sha256(p.read_bytes()).hexdigest() for p in (CIKTI, d / CIKTI.name))
        assert h_yerel == h_drive, f"Drive kopyası sha256 farklı: {h_drive} ≠ {h_yerel}"
        print(f"Drive kopyası sha256 eşleşti: {h_yerel}")
        kopya, atlanan = [CIKTI.name], []
        for ad in DEFTERLER:
            hedef = d / ad
            if hedef.exists() and not a.defter_uzerine_yaz and ad not in set(filter(None, a.defter_guncelle.split(","))):
                ayni = hedef.read_bytes() == (WS / "colab" / ad).read_bytes()
                atlanan.append(f"{ad} ({'aynı' if ayni else 'FARKLI — Colab kaydı olabilir; üzerine yazılmadı'})")
                continue
            shutil.copy2(WS / "colab" / ad, hedef)
            kopya.append(ad)
        print(f"Drive'a kopyalandı: {d} ← {', '.join(kopya)}")
        if atlanan:
            print("Drive'da zaten var, dokunulmadı: " + "; ".join(atlanan))
    return 0


if __name__ == "__main__":
    sys.exit(main())
