# -*- coding: utf-8 -*-
"""H04 — CFT'ye modalite-dropout İNCE AYARI, eğitim sarmalayıcısı (kart: hipotezler/H04.md). rakip/ altında hiçbir dosya değişmez.

Kol A (`cft_ft20_md`, --p-d 0.30) ve Kol B (`cft_ft20`, --p-d 0) AYNI betikten geçer; tek fark p_d.
`scripts/_egit_cft.py` DEĞİŞTİRİLMEDEN içe aktarılır (Y1–Y5 bellek yamaları aynen, kopya yok) ve onun `main()`'i resmî
`train.py`'yi `runpy` ile koşturur. Bu betik ondan ÖNCE yalnız bellekte şu ek yamaları yapar:

  E1 (kart "Değişen tek şey") `utils.datasets.create_dataloader_rgb_ir` sarılır (train.py bu adı runpy sırasında
     `from utils.datasets import ...` ile aldığı için ezme etkili). Yalnız `augment=True` çağrısı (eğitim yükleyicisi)
     `MDYukleyici` ile sarılır; doğrulama yükleyicisi (augment yok, rect=True) dokunulmadan döner.
     `MDYukleyici.__iter__` her batch'te imgs (uint8, B×6×H×W; 0:3 RGB, 3:6 IR — CFT LoadMultiModalImagesAndLabels
     `np.concatenate((img_rgb, img_ir))`) için örnek başına u ~ U(0,1): u < p_d/2 → imgs[i,0:3]=0; p_d/2 ≤ u < p_d →
     imgs[i,3:6]=0; ikisi birden asla. RNG: H01'in AYNI `maskeler` fonksiyonu (varyantlar/h01_modalite_dropout/egit.py;
     batch başına ayrı torch.Generator, tohum = f(seed, epoch sayacı, batch indeksi)) → küresel RNG'ye dokunulmaz,
     aynı seed'de Kol A ve Kol B birebir aynı batch'leri görür (fark yalnız sıfırlanan kanallar). uint8 0 → /255 sonrası 0.
     Sayımlar `<save_dir>/md_sayim.json` (Kol B'de 0/0/0).
  E2 (Tuzak 2) `utils.torch_utils.intersect_dicts` exclude'u YOK SAYAR → anchor/anchor_grid best.pt'den gelir (train.py
     `--cfg` verilince exclude=['anchor']). Ek denetim: bütün anahtarlar aktarılmalı (aktarılan = model = checkpoint),
     değilse DUR. `--noautoanchor` çağıran (varyant_kos.py) tarafından verilir.
  E3 (yükleme denetimi, her koşum) `utils.loss.ComputeLoss.__init__` kancası: eğitimin başladığı andaki (model.half().float()
     sonrası) anchor'lar best.pt ile bit-bit aynı mı → `<save_dir>/yukleme_denetim.json`; değilse DUR.
  Ön denetimler (eğitim başlamadan, Tuzak 1 + mimari): `--weights` checkpoint'i SOYULMUŞ olmalı (optimizer None, epoch −1;
     değilse train.py "additional epochs" yoluna girer → DUR) ve `--cfg` yaml'ı checkpoint modelinin yaml'ıyla aynı olmalı
     ('ch' hariç). Hyp, LR çizelgesi, augment, batch, epoch: train.py'nin kendisi (hyp.scratch.yaml, değişmez).

Duman enstrümantasyonu (yalnız H04_DUMAN_DIR ortam değişkeni varsa; eğitim tensörlerini DEĞİŞTİRMEZ, yalnız okur):
  <dir>/kol_<A|B>/birim_batch.json      her eğitim batch'i: yollar, örnek başına ön/son SHA1, maskeler, değişmez ihlalleri
  <dir>/kol_<A|B>/birim_validator.json  doğrulama yükleyicisi: sarılmadı mı, bir modalitesi tamamen 0 görüntü sayısı (beklenen 0)
  <dir>/kol_<A|B>/yukleme_ozdeslik.json eğitim başındaki model state_dict'i = best.pt (BÜTÜN anahtarlar, bit-bit)
  <dir>/kol_<A|B>/ilk_batch.png         ilk batch: önce/sonra RGB (0:3) ve IR (3:6), etiketli
  <dir>/kol_A/yuklenmis_ep0.pt          (yalnız Kol A) eğitim başındaki model → birim test (f) değerlendirme eşitliği (sonra silinir)

Kullanım (varyant_kos.py çağırır):
  python varyantlar/h04_cft_ince_ayar/egit.py --p-d 0.30 --repo rakip/cft --seed 0 --amp acik -- <train.py argümanları>
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SCRIPTS = WS / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(WS) not in sys.path:
    sys.path.append(str(WS))   # varyantlar.h01_modalite_dropout (sona: repo'nun utils/models/test'ini gölgelemesin)
import _egit_cft  # noqa: E402,F401  — Y1/Y6 numpy takma adları modül düzeyinde (Windows spawn işçileri de alır)
from varyantlar.h01_modalite_dropout.egit import maskeler, tohum  # noqa: E402  — H01 ile AYNI RNG şeması

KANAL_RGB = slice(0, 3)
KANAL_IR = slice(3, 6)


def _atomik_json(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def modalite_dropout_uygula6(imgs, m_rgb, m_ir):
    """imgs: B×6×H×W (yerinde; uint8 ya da float). RGB maskeli → kanal 0:3 = 0; IR maskeli → kanal 3:6 = 0."""
    if bool(m_rgb.any()):
        imgs[m_rgb.to(imgs.device), KANAL_RGB] = 0
    if bool(m_ir.any()):
        imgs[m_ir.to(imgs.device), KANAL_IR] = 0
    return imgs


def soyulmus_mu(ckpt):
    """Tuzak 1: strip_optimizer çıktısı mı? (optimizer None ve epoch −1). Dönüş (bool, ayrıntı)."""
    opt_yok = ckpt.get("optimizer") is None
    ep = ckpt.get("epoch")
    return (opt_yok and ep == -1), {"optimizer_none": opt_yok, "epoch": ep, "ema_none": ckpt.get("ema") is None}


def yaml_esit(ckpt_yaml, cfg_yaml):
    a = {k: v for k, v in dict(ckpt_yaml).items() if k != "ch"}
    b = {k: v for k, v in dict(cfg_yaml).items() if k != "ch"}
    return a == b


def _sha1(t):
    return hashlib.sha1(t.contiguous().numpy().tobytes()).hexdigest()[:16]


def _kanal_gorseli(once, sonra, m_rgb, m_ir, yol, en_cok=6):
    """once/sonra: B×6×H×W uint8 (CPU). Satır = görüntü; sütunlar: önce RGB 0:3 | önce IR 3:6 | sonra RGB | sonra IR."""
    import cv2
    import numpy as np
    satirlar = []
    for i in range(min(en_cok, once.shape[0])):
        def rgb(t):
            return cv2.cvtColor(t[KANAL_RGB].permute(1, 2, 0).numpy().astype(np.uint8), cv2.COLOR_RGB2BGR)

        def ir(t):
            return cv2.cvtColor(t[KANAL_IR].permute(1, 2, 0).numpy().astype(np.uint8), cv2.COLOR_RGB2BGR)
        parca = [rgb(once[i]).copy(), ir(once[i]).copy(), rgb(sonra[i]).copy(), ir(sonra[i]).copy()]
        etiket = "RGB SIFIR" if bool(m_rgb[i]) else ("IR SIFIR" if bool(m_ir[i]) else "dokunulmadi")
        renk = (0, 0, 255) if etiket != "dokunulmadi" else (0, 200, 0)
        for j, p in enumerate(parca):
            cv2.putText(p, ["once RGB 0:3", "once IR 3:6", "sonra RGB", "sonra IR"][j], (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(parca[2], etiket, (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2, cv2.LINE_AA)
        satirlar.append(np.concatenate(parca, axis=1))
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", np.concatenate(satirlar, axis=0))
    if ok:
        Path(yol).write_bytes(buf.tobytes())


class MDYukleyici:
    """Eğitim yükleyicisi sarmalayıcısı (E1). __len__/__getattr__ iç yükleyiciye devredilir (train.py: nb = len(dataloader),
    dataloader.num_workers). Her __iter__ çağrısı = bir epoch (train.py epoch başına bir kez `enumerate(dataloader)`)."""

    def __init__(self, ic, p_d, seed, save_dir, duman_dir=None):
        self.__dict__.update(_ic=ic, p_d=float(p_d), seed=int(seed), save_dir=Path(save_dir), duman_dir=duman_dir,
                             epoch=-1)

    def __len__(self):
        return len(self.__dict__["_ic"])

    def __getattr__(self, ad):
        return getattr(self.__dict__["_ic"], ad)

    def __iter__(self):
        import torch
        self.epoch += 1
        ep = self.epoch
        say = {"goruntu": 0, "rgb_sifir": 0, "ir_sifir": 0, "ikisi": 0, "batch": 0}
        kayit = [] if self.duman_dir else None
        for bi, (imgs, targets, paths, shapes) in enumerate(self._ic):
            assert imgs.ndim == 4 and imgs.shape[1] == 6, f"H04: 6 kanallı RGB-IR tensör bekleniyordu, gelen {tuple(imgs.shape)}"
            assert imgs.dtype == torch.uint8, f"H04: uint8 bekleniyordu, gelen {imgs.dtype}"
            B = int(imgs.shape[0])
            m_rgb, m_ir, u = maskeler(B, self.seed, ep, bi, self.p_d)
            once = imgs.clone() if self.duman_dir else None
            if self.p_d > 0:
                modalite_dropout_uygula6(imgs, m_rgb, m_ir)
            say["goruntu"] += B; say["rgb_sifir"] += int(m_rgb.sum()); say["ir_sifir"] += int(m_ir.sum())
            say["ikisi"] += int((m_rgb & m_ir).sum()); say["batch"] += 1
            if kayit is not None:
                kayit.append(self._duman_batch(once, imgs, m_rgb, m_ir, paths, ep, bi))
            yield imgs, targets, paths, shapes
        yol = self.save_dir / "md_sayim.json"
        K = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {
            "p_d": self.p_d, "seed": self.seed, "kanal_rgb": "0:3", "kanal_ir": "3:6", "epochlar": {}}
        K["epochlar"][str(ep)] = dict(say)
        top = {k: sum(e[k] for e in K["epochlar"].values()) for k in say}
        K["toplam"] = top
        K["oran"] = {"rgb": top["rgb_sifir"] / max(1, top["goruntu"]), "ir": top["ir_sifir"] / max(1, top["goruntu"]),
                     "ikisi": top["ikisi"] / max(1, top["goruntu"])}
        _atomik_json(yol, K)
        print(f"[H04] epoch {ep}: {say['goruntu']} görüntü · RGB sıfır {say['rgb_sifir']} "
              f"({say['rgb_sifir'] / max(1, say['goruntu']):.3f}) · IR sıfır {say['ir_sifir']} "
              f"({say['ir_sifir'] / max(1, say['goruntu']):.3f}) · ikisi {say['ikisi']} · p_d={self.p_d}", flush=True)
        if kayit is not None:
            d = Path(self.duman_dir)
            yb = d / "birim_batch.json"
            T = json.loads(yb.read_text(encoding="utf-8")) if yb.exists() else {"p_d": self.p_d, "seed": self.seed, "epochlar": {}}
            T["epochlar"][str(ep)] = kayit
            _atomik_json(yb, T)

    def _duman_batch(self, once, sonra, m_rgb, m_ir, paths, ep, bi):
        import torch
        ihlal = []
        for i in range(once.shape[0]):
            r, t = bool(m_rgb[i]), bool(m_ir[i])
            if r and t:
                ihlal.append(f"i{i}: iki modalite birden")
            if r and not (int(sonra[i, KANAL_RGB].max()) == 0 and torch.equal(once[i, KANAL_IR], sonra[i, KANAL_IR])):
                ihlal.append(f"i{i}: RGB maskesi yanlış uygulandı")
            if t and not (int(sonra[i, KANAL_IR].max()) == 0 and torch.equal(once[i, KANAL_RGB], sonra[i, KANAL_RGB])):
                ihlal.append(f"i{i}: IR maskesi yanlış uygulandı")
            if not r and not t and not torch.equal(once[i], sonra[i]):
                ihlal.append(f"i{i}: maskesiz görüntü değişti")
        ir_kanallari_esit = all(torch.equal(once[i, 3], once[i, 4]) and torch.equal(once[i, 3], once[i, 5])
                                for i in range(once.shape[0]))
        rgb_renkli = any(not (torch.equal(once[i, 0], once[i, 1]) and torch.equal(once[i, 0], once[i, 2]))
                         for i in range(once.shape[0]))
        d = Path(self.duman_dir)
        if ep == 0 and bi == 0:
            _kanal_gorseli(once, sonra, m_rgb, m_ir, d / "ilk_batch.png")
        if bool((m_rgb | m_ir).any()) and not (d / "maskeli_batch.png").exists():
            _kanal_gorseli(once, sonra, m_rgb, m_ir, d / "maskeli_batch.png")
            _atomik_json(d / "maskeli_batch.json", {"epoch": ep, "batch": bi, "rgb": m_rgb.int().tolist(),
                                                    "ir": m_ir.int().tolist()})
        return {"b": bi, "tohum": tohum(self.seed, ep, bi), "yollar": [Path(p).name for p in paths],
                "on": [_sha1(once[i]) for i in range(once.shape[0])],
                "son": [_sha1(sonra[i]) for i in range(sonra.shape[0])],
                "rgb": m_rgb.int().tolist(), "ir": m_ir.int().tolist(), "ihlal": ihlal,
                "ir_3kanal_esit": ir_kanallari_esit, "rgb_renkli": rgb_renkli, "dtype": str(once.dtype),
                "sekil": list(once.shape)}


class DogrulamaSayaci:
    """YALNIZ duman: doğrulama yükleyicisini PASİF sarar (aynı batch'i değiştirmeden verir) ve bir modalitesi tamamen 0
    olan görüntüleri sayar. Beklenen 0 (dropout eğitime özgü)."""

    def __init__(self, ic, yol):
        self.__dict__.update(_ic=ic, _yol=Path(yol))

    def __len__(self):
        return len(self.__dict__["_ic"])

    def __getattr__(self, ad):
        return getattr(self.__dict__["_ic"], ad)

    def __iter__(self):
        for batch in self._ic:
            imgs = batch[0]
            K = json.loads(self._yol.read_text(encoding="utf-8")) if self._yol.exists() else {
                "sarildi_md": False, "cagri": 0, "goruntu": 0, "rgb_tamamen_0": 0, "ir_tamamen_0": 0, "kanal_sayisi": None}
            K["cagri"] += 1; K["goruntu"] += int(imgs.shape[0]); K["kanal_sayisi"] = int(imgs.shape[1])
            K["rgb_tamamen_0"] += int((imgs[:, KANAL_RGB].flatten(1).amax(1) == 0).sum())
            K["ir_tamamen_0"] += int((imgs[:, KANAL_IR].flatten(1).amax(1) == 0).sum())
            _atomik_json(self._yol, K)
            yield batch


def intersect_tam_yap(orij_id, aktarim):
    """E2 (Tuzak 2): repo intersect_dicts'i exclude'u YOK SAYARAK çağıran sarmalayıcı; bütün anahtarlar aktarılmazsa DUR.
    aktarim (dict) yerinde doldurulur."""
    def intersect_dicts(da, db, exclude=()):
        sonuc = orij_id(da, db, exclude=())
        aktarim.update({"istenen_exclude": list(exclude), "aktarilan": len(sonuc), "model": len(db), "checkpoint": len(da)})
        if not (len(sonuc) == len(db) == len(da)):
            raise SystemExit(f"DUR (H04 Tuzak 2): eksik aktarım {aktarim} — ince ayar başlangıcı best.pt ile aynı olmalı")
        print(f"[H04] intersect_dicts: exclude {list(exclude)} YOK SAYILDI → {len(sonuc)}/{len(db)} tensör aktarıldı "
              f"(anchor/anchor_grid dahil)", flush=True)
        return sonuc
    return intersect_dicts


def _arg(train_argv, ad, vars_=None):
    return train_argv[train_argv.index(ad) + 1] if ad in train_argv else vars_


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("kullanım: egit.py --p-d P --repo R --seed S [--amp acik|kapali] -- <train.py argümanları>")
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-d", type=float, required=True, help="Kol A 0.30 (RGB %%15 + IR %%15), Kol B 0")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--amp", choices=["acik", "kapali"], default="acik")
    a = ap.parse_args(argv[:i])
    train_argv = argv[i + 1:]
    if not (0.0 <= a.p_d <= 1.0):
        raise SystemExit(f"HATA: --p-d [0, 1] aralığında olmalı: {a.p_d}")
    for zorunlu in ("--weights", "--cfg", "--noautoanchor", "--project", "--name"):
        if zorunlu not in train_argv:
            raise SystemExit(f"HATA (H04 Tuzak 2): train.py argümanlarında {zorunlu} zorunlu")
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    kol = "A" if a.p_d > 0 else "B"
    save_dir = Path(_arg(train_argv, "--project")) / _arg(train_argv, "--name")   # --exist-ok ile (varyant_kos verir)
    duman_kok = os.environ.get("H04_DUMAN_DIR") or None
    duman_dir = str(Path(duman_kok) / f"kol_{kol}") if duman_kok else None

    repo = os.path.abspath(a.repo)
    sys.path.insert(0, repo)
    import torch
    import yaml
    import utils.datasets as ud
    import utils.loss as ul
    import utils.torch_utils as ut

    # ---- ön denetimler: Tuzak 1 (soyulmuş) + mimari (cfg yaml = checkpoint yaml)
    agirlik = _arg(train_argv, "--weights")
    ckpt = torch.load(agirlik, map_location="cpu")
    ok, ayr = soyulmus_mu(ckpt)
    if not ok:
        raise SystemExit(f"DUR (H04 Tuzak 1): başlangıç checkpoint'i SOYULMAMIŞ {ayr} → train.py 'additional epochs' yoluna "
                         f"girer (ısınma atlanır, kosinüs yanlış). Beklenen: strip_optimizer çıktısı (optimizer None, epoch −1). {agirlik}")
    cfg_yaml = yaml.safe_load(Path(_arg(train_argv, "--cfg")).read_text(encoding="utf-8"))
    if not yaml_esit(ckpt["model"].yaml, cfg_yaml):
        raise SystemExit("DUR (H04 Tuzak 2): --cfg yaml'ı checkpoint modelinin yaml'ından farklı (mimari uyuşmazlığı)")
    taban_sd_tam = None
    taban_anchor = {k: v.detach().clone().float() for k, v in ckpt["model"].state_dict().items() if "anchor" in k}
    if duman_dir:
        taban_sd_tam = {k: v.detach().clone() for k, v in ckpt["model"].state_dict().items()}
    n_ckpt = len(ckpt["model"].state_dict())
    del ckpt
    print(f"[H04] kol {kol} p_d={a.p_d} · başlangıç soyulmuş {ayr} · cfg yaml = checkpoint yaml · anchor anahtarları "
          f"{sorted(taban_anchor)}", flush=True)

    # ---- E1: eğitim yükleyicisi sarmalayıcısı
    orij_dl = ud.create_dataloader_rgb_ir
    cagrilar = []

    def create_dataloader_rgb_ir(*args, **kw):
        dl, ds = orij_dl(*args, **kw)
        egitim = bool(kw.get("augment", args[7] if len(args) > 7 else False))
        cagrilar.append({"augment": egitim, "rect": bool(kw.get("rect", False)), "sarildi_md": egitim})
        if egitim:
            if sum(1 for c in cagrilar if c["augment"]) > 1:
                raise SystemExit("DUR (H04): ikinci bir augment=True yükleyicisi — beklenmeyen train.py akışı")
            dl = MDYukleyici(dl, a.p_d, a.seed, save_dir, duman_dir)
        elif duman_dir:
            dl = DogrulamaSayaci(dl, Path(duman_dir) / "birim_validator.json")
        if duman_dir:
            _atomik_json(Path(duman_dir) / "yukleyici_cagrilari.json", cagrilar)
        return dl, ds
    ud.create_dataloader_rgb_ir = create_dataloader_rgb_ir

    # ---- E2: intersect_dicts exclude'u yok say + tam aktarım denetimi
    aktarim = {}
    ut.intersect_dicts = intersect_tam_yap(ut.intersect_dicts, aktarim)

    # ---- E3: eğitimin başladığı andaki model (ComputeLoss(model), train.py: autoanchor + half().float() sonrası)
    orij_cl = ul.ComputeLoss.__init__

    def computeloss_init(self, model, *x, **k):
        sd = model.state_dict()
        anchor_esit = {kk: bool(torch.equal(sd[kk].detach().float().cpu(), v)) for kk, v in taban_anchor.items()}
        D = {"kol": kol, "p_d": a.p_d, "aktarim": aktarim, "anchor_esit": anchor_esit, "durum_sozlugu_anahtar": len(sd),
             "checkpoint_anahtar": n_ckpt, "noautoanchor": "--noautoanchor" in train_argv, "baslangic": str(agirlik)}
        _atomik_json(save_dir / "yukleme_denetim.json", D)
        if not all(anchor_esit.values()) or len(sd) != n_ckpt:
            raise SystemExit(f"DUR (H04 Tuzak 2): eğitim başındaki anchor'lar best.pt'den farklı {anchor_esit}")
        if duman_dir:
            fark, esit_degil = 0.0, []
            for kk, v in taban_sd_tam.items():
                m = sd[kk].detach().cpu()
                if v.is_floating_point():
                    e = torch.equal(m.float(), v.float())
                    if not e:
                        fark = max(fark, float((m.float() - v.float()).abs().max()))
                else:
                    e = torch.equal(m.to(v.dtype), v)
                if not e:
                    esit_degil.append(kk)
            _atomik_json(Path(duman_dir) / "yukleme_ozdeslik.json", {
                "anahtar": len(taban_sd_tam), "esit_olmayan": esit_degil[:20], "esit_olmayan_sayi": len(esit_degil),
                "maks_mutlak_fark": fark, "anchor_esit": anchor_esit, "aktarim": aktarim,
                "model_dtype": str(next(model.parameters()).dtype)})
            if kol == "A":   # birim test (f): eğitim başındaki modelin kendisi (değerlendirici attempt_load biçimi)
                torch.save({"epoch": -1, "best_fitness": None, "training_results": None, "model": model, "ema": None,
                            "updates": None, "optimizer": None, "wandb_id": None},
                           Path(duman_dir) / "yuklenmis_ep0.pt")
        return orij_cl(self, model, *x, **k)
    ul.ComputeLoss.__init__ = computeloss_init

    if duman_dir:
        Path(duman_dir).mkdir(parents=True, exist_ok=True)
        print(f"[H04] DUMAN enstrümantasyonu açık → {duman_dir}", flush=True)
    print(f"[H04] yamalar: E1 (yükleyici dropout, p_d={a.p_d}: RGB {a.p_d / 2:.3f} · IR {a.p_d / 2:.3f}) · E2 (intersect_dicts "
          f"anchor koruma) · E3 (yükleme denetimi) → _egit_cft.main() (Y1–Y5)", flush=True)
    sys.argv = [str(SCRIPTS / "_egit_cft.py"), "--repo", repo, "--seed", str(a.seed), "--amp", a.amp, "--"] + train_argv
    _egit_cft.main()


if __name__ == "__main__":
    main()
