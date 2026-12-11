# -*- coding: utf-8 -*-
"""M3FD bölmelerinden rakiplerin beklediği dizin düzenini kurar (K2'nin data/ alanına YAZMAZ; yalnız okur).

K2 düzeni (kaynak):   <veri>/m3fd/<sema>/<bolum>/{images_rgb,images_ir,labels}/<id>.{png,txt} + coco.json
                      <veri>/m3fd_duman/<bolum>/...
Görünüm (hedef, sabit bağlantı; olmazsa kopya):
  YOLOv11-RGBT (README "Method 1"):  <gorunum>/rgbt/<bolme>/visible/<bolum>/<id>.png+.txt
                                     <gorunum>/rgbt/<bolme>/infrared/<bolum>/<id>.png+.txt
      → veri yaml'ları: dual.yaml (visible; IR yol değiştirmeyle), rgb.yaml (visible), ir.yaml (infrared)
      Not: çatal IR yolunu `yol.replace('visible','infrared')` ile türetir → kök yolda 'visible' geçmemeli (denetlenir).
  CFT (YOLOv5 img2label: /images/→/labels/): <gorunum>/cft/<bolme>/<bolum>/{rgb,ir}/{images,labels}/<id>.*
      → cft.yaml: train_rgb/val_rgb/train_ir/val_ir liste dosyaları, nc, names

bolme: sahne (ANA; val = train'den blok), lit8020 (kaynak şema 'lituyum8020'; val = literatür geleneği 'test' yarısı),
       duman (m3fd_duman). TEST (sahne/test) yalnız --test ile bağlanır (K5 kilidi).
Kullanım:
  python m3fd_gorunum.py --veri <data> --gorunum <cache/gorunum> --bolme sahne [--test]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

SINIFLAR = ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"]  # K2 (DAMSDet label_list) sırası

# bolme → (kaynak kök göreli yolu, {hedef bölüm adı: kaynak bölüm adı})
BOLMELER = {
    "sahne": ("m3fd/sahne", {"train": "train", "val": "val"}),
    "lit8020": ("m3fd/lituyum8020", {"train": "train", "val": "test"}),
    "duman": ("m3fd_duman", {"train": "train", "val": "val"}),
}
TEST_BOLUMU = {"sahne": ("test", "test")}


def _bagla(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _imza(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def kaynak_bolum(veri: Path, bolme: str, bolum: str, test=False):
    kok_rel, harita = BOLMELER[bolme]
    if bolum == "test":
        if not test:
            raise SystemExit("TEST KİLİTLİ: test bölümü yalnız --test ile (K5) bağlanır")
        if bolme not in TEST_BOLUMU:
            raise SystemExit(f"{bolme} için kilitli test bölümü tanımlı değil")
        return veri / kok_rel / TEST_BOLUMU[bolme][1]
    return veri / kok_rel / harita[bolum]


def bolum_kur(src: Path, hedef_rgbt: Path, hedef_cft: Path, bolum: str):
    rgb_dir, ir_dir, lbl_dir = src / "images_rgb", src / "images_ir", src / "labels"
    for d in (rgb_dir, ir_dir, lbl_dir):
        if not d.is_dir():
            raise SystemExit(f"HATA: kaynak eksik: {d} (K2 veri_hazirla.py --adim donustur/duman koşuldu mu?)")
    ids = sorted(p.stem for p in rgb_dir.glob("*.png"))
    ir_ids = sorted(p.stem for p in ir_dir.glob("*.png"))
    if ids != ir_ids or not ids:
        raise SystemExit(f"HATA: RGB/IR dosya kümeleri eşleşmiyor veya boş: {src} ({len(ids)} vs {len(ir_ids)})")
    imza = _imza(ids)
    isaret = hedef_rgbt.parent.parent / f".{hedef_rgbt.name}_{bolum}.imza"
    if isaret.exists() and isaret.read_text().strip() == imza:
        return ids, False
    for d in (hedef_rgbt / "visible" / bolum, hedef_rgbt / "infrared" / bolum,
              hedef_cft / bolum / "rgb", hedef_cft / bolum / "ir"):
        if d.exists():
            shutil.rmtree(d)
    vis, inf = hedef_rgbt / "visible" / bolum, hedef_rgbt / "infrared" / bolum
    for d in (vis, inf, hedef_cft / bolum / "rgb" / "images", hedef_cft / bolum / "rgb" / "labels",
              hedef_cft / bolum / "ir" / "images", hedef_cft / bolum / "ir" / "labels"):
        d.mkdir(parents=True, exist_ok=True)
    for i in ids:
        r, ir, lb = rgb_dir / f"{i}.png", ir_dir / f"{i}.png", lbl_dir / f"{i}.txt"
        etiket = lb.read_bytes() if lb.exists() else b""
        _bagla(r, vis / f"{i}.png")
        _bagla(ir, inf / f"{i}.png")
        (vis / f"{i}.txt").write_bytes(etiket)
        (inf / f"{i}.txt").write_bytes(etiket)
        _bagla(r, hedef_cft / bolum / "rgb" / "images" / f"{i}.png")
        _bagla(ir, hedef_cft / bolum / "ir" / "images" / f"{i}.png")
        (hedef_cft / bolum / "rgb" / "labels" / f"{i}.txt").write_bytes(etiket)
        (hedef_cft / bolum / "ir" / "labels" / f"{i}.txt").write_bytes(etiket)
    for mod in ("rgb", "ir"):
        liste = hedef_cft / f"{mod}_{bolum}.txt"
        liste.write_text("".join(f"{(hedef_cft / bolum / mod / 'images' / (i + '.png')).as_posix()}\n" for i in ids),
                         encoding="utf-8")
    isaret.parent.mkdir(parents=True, exist_ok=True)
    isaret.write_text(imza)
    return ids, True


def kur(veri: Path, gorunum: Path, bolme: str, test=False):
    veri, gorunum = Path(veri).resolve(), Path(gorunum).resolve()
    if "visible" in str(gorunum).lower() or "infrared" in str(gorunum).lower():
        raise SystemExit(f"HATA: görünüm kök yolu 'visible'/'infrared' içeremez (çatal yol değiştirmesi bozulur): {gorunum}")
    hedef_rgbt = gorunum / "rgbt" / bolme
    hedef_cft = gorunum / "cft" / bolme
    bolumler = list(BOLMELER[bolme][1].keys()) + (["test"] if test else [])
    ozet = {"bolme": bolme, "veri": str(veri), "gorunum": str(gorunum), "bolumler": {}}
    for b in bolumler:
        src = kaynak_bolum(veri, bolme, b, test)
        ids, yeni = bolum_kur(src, hedef_rgbt, hedef_cft, b)
        ozet["bolumler"][b] = {"kaynak": str(src), "n": len(ids), "imza": _imza(ids)[:12], "yeni_kuruldu": yeni,
                               "coco": str(src / "coco.json")}
    names = "[" + ", ".join(f"'{c}'" for c in SINIFLAR) + "]"
    for ad, mod in (("dual", "visible"), ("rgb", "visible"), ("ir", "infrared")):
        satir = [f"# {bolme} — {ad} (m3fd_gorunum.py üretti; K2 data/ kaynağından sabit bağlantı)",
                 f"path: {hedef_rgbt.as_posix()}", f"train: {mod}/train", f"val: {mod}/val"]
        if test:
            satir.append(f"test: {mod}/test")
        satir += [f"nc: {len(SINIFLAR)}", f"names: {names}"]
        (hedef_rgbt / f"{ad}.yaml").write_text("\n".join(satir) + "\n", encoding="utf-8")
    satir = [f"# {bolme} — CFT (m3fd_gorunum.py üretti)",
             f"train_rgb: {(hedef_cft / 'rgb_train.txt').as_posix()}",
             f"val_rgb: {(hedef_cft / 'rgb_val.txt').as_posix()}",
             f"train_ir: {(hedef_cft / 'ir_train.txt').as_posix()}",
             f"val_ir: {(hedef_cft / 'ir_val.txt').as_posix()}"]
    if test:
        satir += [f"test_rgb: {(hedef_cft / 'rgb_test.txt').as_posix()}", f"test_ir: {(hedef_cft / 'ir_test.txt').as_posix()}"]
    satir += [f"nc: {len(SINIFLAR)}", f"names: {names}"]
    (hedef_cft / "cft.yaml").write_text("\n".join(satir) + "\n", encoding="utf-8")
    ozet["yaml"] = {"dual": str(hedef_rgbt / "dual.yaml"), "rgb": str(hedef_rgbt / "rgb.yaml"),
                    "ir": str(hedef_rgbt / "ir.yaml"), "cft": str(hedef_cft / "cft.yaml")}
    return ozet


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", required=True)
    ap.add_argument("--gorunum", required=True)
    ap.add_argument("--bolme", choices=list(BOLMELER), required=True)
    ap.add_argument("--test", action="store_true", help="K5: kilitli test bölümünü de bağla")
    a = ap.parse_args()
    print(json.dumps(kur(Path(a.veri), Path(a.gorunum), a.bolme, a.test), ensure_ascii=False, indent=1))
