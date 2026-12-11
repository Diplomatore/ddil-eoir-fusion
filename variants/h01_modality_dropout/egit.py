# -*- coding: utf-8 -*-
"""H01 — modalite-dropout eğitim sarmalayıcısı (kart: hypotheses/H01.md). baselines/ altında hiçbir dosya değişmez.

Ebeveyn `yolov8_dual` ile TEK fark: eğitimde, ön-işlenmiş (mozaik sonrası, /255) her görüntü için bağımsız u ~ U(0,1):
  u < p_d/2            → img[i, 0:3] = 0   (RGB / görünür kanallar sıfırlanır)
  p_d/2 ≤ u < p_d      → img[i, 3]   = 0   (IR kanalı sıfırlanır)
  aksi                 → dokunulmaz        (iki modalite aynı görüntüde ASLA birlikte sıfırlanmaz)
Kart: p_d = 0.30 (RGB %15, IR %15).

Nasıl: `scripts/_egit_rgbt.py` DEĞİŞTİRİLMEDEN, aynı süreçte çağrılır (aynı çatal yüklemesi, aynı `model.train(...)`
argümanları). Tek ek: çatalın `Model.train`'i sarılarak `trainer=MDTrainer` verilir. MDTrainer çatalın
`ultralytics.models.yolo.detect.DetectionTrainer`'ından türer ve YALNIZ `preprocess_batch`'i ezer. Doğrulayıcının
(DetectionValidator) kendi `preprocess`'i vardır → dropout yalnız eğitim döngüsüne (trainer.py `_do_train`) girer.

RNG: her batch için ayrı `torch.Generator` (CPU), tohum = f(eğitim seed'i, epoch, epoch içi batch indeksi) → koşumdan
bağımsız tekrar üretilebilir; global torch/numpy/random RNG akışına DOKUNMAZ (ebeveynle aynı veri artırma akışı).

Kanal sırası (birim testle doğrulanır, birim_test.py): çatal `_merge_channels` → (B, G, R, IR); `Format._format_img`
4 kanalda ilk 3'ü ters çevirir → tensör (R, G, B, IR). Yani 0:3 görünür, 3 IR (yaml `SilenceChannel [0,3]`/`[3,4]`).
Bilinen küçük fark (kartta beyanlı): sıfırlama letterbox dolgusunu (114) da sıfırlar; değerlendirmede karartma
letterbox'tan önce uygulandığı için dolgu 114 kalır.

Çıktılar (eğitim klasörüne, `--project/--name`): md_sayim.json (epoch başına sıfırlama sayıları).
Duman enstrümantasyonu (yalnız H01_DUMAN_DIR ortam değişkeni varsa; eğitim davranışını değiştirmez):
  birim_sayim.json   her batch'te değişmezler (maskeli RGB tamamen 0 ve IR aynen; maskeli IR 0 ve RGB aynen; diğerleri
                     bayt aynı), toplam sayılar, preprocess_batch çağrı sayısı
  birim_validator.json  doğrulayıcı preprocess çağrıları: kaç görüntüde bir modalite tamamen 0 (beklenen 0)
  ilk_batch.png      ilk eğitim batch'i: önce/sonra RGB ve IR, sıfırlanan modalite etiketli
  ir_ornek_batch.png IR sıfırlaması içeren ilk batch (aynı düzen)

Kullanım (rakip_kos.py --rakip yolov8_dual_md bunu çağırır; argümanlar _egit_rgbt.py ile aynı + --modalite-dropout):
  python variants/h01_modality_dropout/egit.py --modalite-dropout 0.30 --repo baselines/yolov11rgbt --kol dual ...
"""
import argparse
import json
import os
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SCRIPTS = WS / "scripts"


def tohum(seed, epoch, bi):
    """Batch başına RNG tohumu: (seed, epoch, batch indeksi) → 63-bit tamsayı (Python hash'i KULLANILMAZ)."""
    return ((int(seed) * 1_000_003 + int(epoch)) * 1_000_003 + int(bi)) % (2 ** 63 - 1)


def maskeler(B, seed, epoch, bi, p_d):
    """B görüntü için (rgb_maskesi, ir_maskesi) — CPU bool tensörleri; kesişim boş."""
    import torch
    g = torch.Generator()
    g.manual_seed(tohum(seed, epoch, bi))
    u = torch.rand(B, generator=g)
    p_rgb = p_d / 2.0
    m_rgb = u < p_rgb
    m_ir = (u >= p_rgb) & (u < p_d)
    return m_rgb, m_ir, u


def modalite_dropout_uygula(img, m_rgb, m_ir):
    """img: B×4×H×W (yerinde). RGB maskeli → kanal 0:3 = 0; IR maskeli → kanal 3 = 0."""
    if bool(m_rgb.any()):
        img[m_rgb.to(img.device), 0:3] = 0
    if bool(m_ir.any()):
        img[m_ir.to(img.device), 3] = 0
    return img


def _atomik_json(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def _ilk_batch_gorseli(once, sonra, m_rgb, m_ir, yol, en_cok=8):
    """once/sonra: B×4×H×W float [0,1] (CPU). Satır = görüntü; sütunlar: önce RGB | önce IR | sonra RGB | sonra IR."""
    import cv2
    import numpy as np
    satirlar = []
    for i in range(min(en_cok, once.shape[0])):
        def rgb(t):
            return cv2.cvtColor((t[0:3].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

        def ir(t):
            return cv2.cvtColor((t[3].numpy() * 255).round().astype(np.uint8), cv2.COLOR_GRAY2BGR)
        parca = [rgb(once[i]), ir(once[i]), rgb(sonra[i]), ir(sonra[i])]
        etiket = "RGB SIFIR" if bool(m_rgb[i]) else ("IR SIFIR" if bool(m_ir[i]) else "dokunulmadi")
        renk = (0, 0, 255) if etiket != "dokunulmadi" else (0, 200, 0)
        for j, p in enumerate(parca):
            cv2.putText(p, ["once RGB 0:3", "once IR 3", "sonra RGB", "sonra IR"][j], (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(parca[2], etiket, (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2, cv2.LINE_AA)
        satirlar.append(np.concatenate(parca, axis=1))
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", np.concatenate(satirlar, axis=0))   # ASCII-dışı yol güvenli
    if ok:
        Path(yol).write_bytes(buf.tobytes())


def mdtrainer_sinifi(DetectionTrainer, p_d, duman_dir=None):
    """Çatalın DetectionTrainer'ından türeyen MDTrainer (yalnız preprocess_batch ezilir)."""
    import torch

    class MDTrainer(DetectionTrainer):
        H01_P_D = p_d

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            img = batch["img"]                      # float, /255, B×4×H×W, cihazda
            assert img.ndim == 4 and img.shape[1] == 4, f"H01: 4 kanallı RGBT tensör bekleniyordu, gelen {tuple(img.shape)}"
            ep = int(self.epoch)
            if getattr(self, "_h01_ep", None) != ep:
                self._h01_ep, self._h01_bi = ep, 0
                self._h01_say = {"goruntu": 0, "rgb_sifir": 0, "ir_sifir": 0, "ikisi": 0, "batch": 0}
            bi = self._h01_bi
            m_rgb, m_ir, u = maskeler(img.shape[0], self.args.seed, ep, bi, self.H01_P_D)
            once = img.detach().clone() if duman_dir else None
            modalite_dropout_uygula(img, m_rgb, m_ir)
            s = self._h01_say
            s["goruntu"] += int(img.shape[0]); s["rgb_sifir"] += int(m_rgb.sum()); s["ir_sifir"] += int(m_ir.sum())
            s["ikisi"] += int((m_rgb & m_ir).sum()); s["batch"] += 1
            if duman_dir:
                self._h01_duman(batch, once, img, m_rgb, m_ir, u, ep, bi)
            self._h01_bi = bi + 1
            try:
                nb = len(self.train_loader)
            except Exception:
                nb = None
            if nb is not None and self._h01_bi == nb:      # epoch'un son batch'i → sayımları yaz
                yol = Path(self.save_dir) / "md_sayim.json"
                kayit = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {"p_d": self.H01_P_D, "epochlar": {}}
                kayit["epochlar"][str(ep)] = dict(s)
                _atomik_json(yol, kayit)
                print(f"[H01] epoch {ep}: {s['goruntu']} görüntü · RGB sıfır {s['rgb_sifir']} "
                      f"({s['rgb_sifir'] / max(1, s['goruntu']):.3f}) · IR sıfır {s['ir_sifir']} "
                      f"({s['ir_sifir'] / max(1, s['goruntu']):.3f}) · ikisi {s['ikisi']}", flush=True)
            return batch

        # ---- duman enstrümantasyonu (eğitim tensörünü değiştirmez; yalnız okur)
        def _h01_duman(self, batch, once, sonra, m_rgb, m_ir, u, ep, bi):
            d = Path(duman_dir)
            yol = d / "birim_sayim.json"
            k = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {
                "p_d": self.H01_P_D, "seed": int(self.args.seed), "preprocess_batch_cagri": 0, "goruntu": 0,
                "rgb_sifir": 0, "ir_sifir": 0, "ikisi": 0, "ihlal": [], "kanal_sayisi": int(sonra.shape[1]),
                "ornek_maske": []}
            a, b = once.float(), sonra.float()
            for i in range(a.shape[0]):
                r, t = bool(m_rgb[i]), bool(m_ir[i])
                if r and t:
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: iki modalite birden")
                if r and not (b[i, 0:3].abs().max().item() == 0 and torch.equal(a[i, 3], b[i, 3])):
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: RGB maskesi yanlış uygulandı")
                if t and not (b[i, 3].abs().max().item() == 0 and torch.equal(a[i, 0:3], b[i, 0:3])):
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: IR maskesi yanlış uygulandı")
                if not r and not t and not torch.equal(a[i], b[i]):
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: maskesiz görüntü değişti")
            k["preprocess_batch_cagri"] += 1
            k["goruntu"] += int(a.shape[0]); k["rgb_sifir"] += int(m_rgb.sum()); k["ir_sifir"] += int(m_ir.sum())
            k["ikisi"] += int((m_rgb & m_ir).sum())
            if len(k["ornek_maske"]) < 4:
                k["ornek_maske"].append({"epoch": ep, "batch": bi, "tohum": tohum(self.args.seed, ep, bi),
                                         "u": [round(float(x), 4) for x in u], "rgb": m_rgb.int().tolist(),
                                         "ir": m_ir.int().tolist()})
            try:
                k["batch_epoch_basina"] = len(self.train_loader)
            except Exception:
                pass
            k["epochs"] = int(self.epochs)
            _atomik_json(yol, k)
            if bool(m_ir.any()) and not (d / "ir_ornek_batch.png").exists():   # ilk IR-sıfır içeren batch
                _ilk_batch_gorseli(a.cpu(), b.cpu(), m_rgb, m_ir, d / "ir_ornek_batch.png")
                _atomik_json(d / "ir_ornek_batch.json", {"epoch": ep, "batch": bi, "rgb": m_rgb.int().tolist(),
                                                         "ir": m_ir.int().tolist()})
            if ep == 0 and bi == 0:
                _ilk_batch_gorseli(a.cpu(), b.cpu(), m_rgb, m_ir, d / "ilk_batch.png")
                _atomik_json(d / "ilk_batch.json", {
                    "im_file": [Path(f).name for f in batch.get("im_file", [])], "rgb": m_rgb.int().tolist(),
                    "ir": m_ir.int().tolist(),
                    "kanal_toplam_once": [[round(float(a[i, c].sum()), 3) for c in range(4)] for i in range(a.shape[0])],
                    "kanal_toplam_sonra": [[round(float(b[i, c].sum()), 3) for c in range(4)] for i in range(b.shape[0])]})

    return MDTrainer


def dogrulayici_enstrumani(duman_dir):
    """YALNIZ duman: çatal DetectionValidator.preprocess'i SARAR (davranışı değiştirmez) → doğrulamada bir modalitesi
    tamamen 0 olan görüntü sayısını yazar. Beklenen: 0 (dropout eğitime özgü)."""
    from ultralytics.models.yolo.detect.val import DetectionValidator
    orij = DetectionValidator.preprocess

    def preprocess(self, batch):
        batch = orij(self, batch)
        img = batch["img"].float()
        yol = Path(duman_dir) / "birim_validator.json"
        k = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {"cagri": 0, "goruntu": 0, "rgb_tamamen_0": 0,
                                                                              "ir_tamamen_0": 0, "kanal_sayisi": None}
        k["cagri"] += 1; k["goruntu"] += int(img.shape[0]); k["kanal_sayisi"] = int(img.shape[1])
        if img.shape[1] == 4:
            k["rgb_tamamen_0"] += int((img[:, 0:3].flatten(1).abs().amax(1) == 0).sum())
            k["ir_tamamen_0"] += int((img[:, 3].flatten(1).abs().amax(1) == 0).sum())
        _atomik_json(yol, k)
        return batch
    DetectionValidator.preprocess = preprocess


def main():
    # 1) --modalite-dropout bizim; geri kalan argümanlar _egit_rgbt.py'ye AYNEN gider
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--modalite-dropout", type=float, default=0.30)
    a, kalan = ap.parse_known_args()
    ap2 = argparse.ArgumentParser(add_help=False)
    ap2.add_argument("--repo", required=True)
    ap2.add_argument("--kol", required=True)
    b, _ = ap2.parse_known_args(kalan)
    if b.kol != "dual":
        raise SystemExit(f"HATA: modalite-dropout yalnız dual (RGBT, 4 kanal) kolunda anlamlı; gelen --kol {b.kol}")
    if not (0.0 < a.modalite_dropout <= 1.0):
        raise SystemExit(f"HATA: --modalite-dropout (0, 1] aralığında olmalı: {a.modalite_dropout}")
    duman_dir = os.environ.get("H01_DUMAN_DIR") or None

    # 2) _egit_rgbt içe aktarılır (np.trapz takma adı, Y6) → çatal sys.path[0]'a, aynı yol doğrulaması
    sys.path.insert(0, str(SCRIPTS))
    import _egit_rgbt
    repo = os.path.abspath(b.repo)
    sys.path.insert(0, repo)
    import ultralytics
    if not os.path.abspath(ultralytics.__file__).startswith(repo):
        raise SystemExit(f"HATA: ultralytics çataldan değil: {ultralytics.__file__} (beklenen {repo})")
    from ultralytics.engine.model import Model
    from ultralytics.models.yolo.detect import DetectionTrainer

    MDTrainer = mdtrainer_sinifi(DetectionTrainer, a.modalite_dropout, duman_dir)
    if duman_dir:
        dogrulayici_enstrumani(duman_dir)
        print(f"[H01] DUMAN enstrümantasyonu açık → {duman_dir}", flush=True)

    orij_train = Model.train

    def train(self, trainer=None, **kw):
        assert trainer is None, "H01: beklenmeyen trainer argümanı"
        return orij_train(self, trainer=MDTrainer, **kw)
    Model.train = train
    print(f"[H01] modalite-dropout p_d={a.modalite_dropout} (RGB {a.modalite_dropout / 2:.3f} · IR "
          f"{a.modalite_dropout / 2:.3f}) · trainer=MDTrainer({DetectionTrainer.__module__}.DetectionTrainer)", flush=True)

    # 3) ebeveynle birebir aynı eğitim çağrısı
    sys.argv = [sys.argv[0]] + kalan
    _egit_rgbt.main()


if __name__ == "__main__":
    main()
