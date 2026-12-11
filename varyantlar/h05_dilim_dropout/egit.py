# -*- coding: utf-8 -*-
"""H05 — dilim (blok) modlu modalite-dropout eğitim sarmalayıcısı (kart: hipotezler/H05.md). rakip/ altında hiçbir dosya değişmez.

Ebeveyn H01 (`yolov8_dual_md`) ile TEK fark (eşit bütçe): H01'in AYNI u çekilişi (h01.maskeler(B, seed, epoch, bi, 0.30))
dört banda bölünür (p_d = 0.30, pay = 0.5):
  u < 0.075            → RGB TAM     img[i, 0:3] = 0
  0.075 ≤ u < 0.15     → RGB BLOK    img[i, 0:3] blok maskesinde 0
  0.15  ≤ u < 0.225    → IR  TAM     img[i, 3]   = 0
  0.225 ≤ u < 0.30     → IR  BLOK    img[i, 3]   blok maskesinde 0
  aksi                 → dokunulmaz (temiz görüntüler H01 ile bayt-aynı; iki modalite asla birlikte bozulmaz)
RGB'nin bozulduğu görüntü kümesi (u < 0.15) ve IR'ninki (0.15 ≤ u < 0.30) H01 ile BİREBİR aynı (eşli tasarım);
yalnız her modalitenin yarısında bozmanın biçimi tam → kısmi (blok) olur. pay = 0 iken davranış H01 ile bit-eşit.

Blok maskesi (yalnız blok modundaki görüntüler, artan indeks sırasıyla): ikinci `torch.Generator` (CPU),
tohum = (h01.tohum(seed, epoch, bi) + 104729) mod (2^63 − 1). Görüntü başına çekiliş sırası: c ∈ {32, 48, 64}
(eşit olasılık) → faz oy ∈ [0, c) → faz ox ∈ [0, c) → q ~ U(0.2, 0.6) → hücre ızgarası Bernoulli(q)
(ceil((H+oy)/c) × ceil((W+ox)/c)). Izgara cihazda `repeat_interleave` ile piksel maskesine büyütülür, (oy, ox)
kadar kaydırılıp H×W'ye kırpılır; ilgili modalitenin kanallarında maskeli pikseller 0 olur.
Uygulama noktası: mozaik sonrası, /255 ön-işlenmiş eğitim tensörü (H01 ile aynı yer). Küresel torch/numpy/random RNG
akışına DOKUNULMAZ (mozaik ve augment akışı H01 ile aynı).

Kod bağımsızlığı (kart): bu modül `scripts/bozulma.py`'yi İÇE AKTARMAZ (değerlendirme üreticisi). Duman enstrümanı
eğitim sürecinde `sys.modules`'ta bozulma olmadığını kaydeder.

Nasıl: H01 modülü `varyantlar.h01_modalite_dropout.egit` İÇE AKTARILIR (kopyalanmaz): `tohum`, `maskeler`,
`_atomik_json`, `dogrulayici_enstrumani` ve `main` akışı (aynı `_egit_rgbt.main()` çağrısı) aynı. `DilimTrainer`
çatalın `DetectionTrainer`'ından türer (H01 `mdtrainer_sinifi` deseni) ve YALNIZ `preprocess_batch`'i ezer:
`super().preprocess_batch(batch)` (= çatalın DetectionTrainer.preprocess_batch'i; ONCELIK tur 3 uygulama notu) → maske.

Çıktılar (eğitim klasörüne): md_sayim.json (epoch başına: goruntu, rgb_tam, rgb_blok, ir_tam, ir_blok, ikisi,
rgb_sifir = rgb_tam + rgb_blok, ir_sifir = ir_tam + ir_blok [H01 md_sayim ile eşli karşılaştırma], blok_piksel_toplam,
bant [≥16 ardışık tamamen maskeli satır içeren blok görüntü sayısı]). rakip_kos.py bunları metrics.json'a md_* olarak taşır.
Duman enstrümanı (yalnız H05_DUMAN_DIR varsa; eğitim davranışını değiştirmez): birim_sayim.json, birim_validator.json
(H01 enstrümanı), ilk_batch.png, blok_ornek_batch.png (+ gerekirse blok_ornek_batch_2.png).

Kullanım (rakip_kos.py --rakip yolov8_dual_md_dilim bunu çağırır; argümanlar _egit_rgbt.py ile aynı + aşağıdakiler):
  python varyantlar/h05_dilim_dropout/egit.py --modalite-dropout 0.30 --dilim-modu blok --dilim-pay 0.5 --repo rakip/yolov11rgbt --kol dual ...
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SCRIPTS = WS / "scripts"
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))       # varyantlar.* paket yolları

from varyantlar.h01_modalite_dropout import egit as h01                     # noqa: E402  (tek-değişken: aynı modül)

P_D = 0.30            # kart: toplam bozma olasılığı (H01 ile aynı)
PAY = 0.5             # kart: her modalitenin bozma bütçesinin blok moduna ayrılan payı
HUCRE = (32, 48, 64)  # kart: hücre kenarı (px), eşit olasılık
Q_ARALIK = (0.2, 0.6)  # kart: hücre başına Bernoulli olasılığı q ~ U(0.2, 0.6)
BLOK_TOHUM_EK = 104729  # kart: ikinci üretecin tohumu = (tohum(seed, epoch, bi) + 104729) mod (2^63 − 1)
BANT_SATIR = 16       # kart birim test (4): tam genişlikte maskeli satır bandı = ≥ 16 ardışık tamamen maskeli satır


def sinirlar(p_d, pay):
    """u bant sınırları (s1, s2, s3, s4): RGB tam [0,s1) · RGB blok [s1,s2) · IR tam [s2,s3) · IR blok [s3,s4).
    s2 = p_d/2 ve s4 = p_d H01'in sınırlarıyla aynı ifade → RGB/IR kümeleri H01 ile birebir. pay = 0 → blok bantları boş."""
    p_rgb = p_d / 2.0
    if pay == 0:
        return p_rgb, p_rgb, p_d, p_d
    return p_rgb * (1.0 - pay), p_rgb, p_rgb + p_rgb * (1.0 - pay), p_d


def mod_maskeleri(u, p_d, pay):
    """u (CPU float tensörü) → (rgb_tam, rgb_blok, ir_tam, ir_blok) bool tensörleri (ayrık)."""
    s1, s2, s3, s4 = sinirlar(p_d, pay)
    m_rgb = u < s2                       # = H01 m_rgb (aynı ifade: u < p_d/2)
    m_ir = (u >= s2) & (u < s4)          # = H01 m_ir  (aynı ifade: p_d/2 ≤ u < p_d)
    rgb_tam = m_rgb & (u < s1)
    rgb_blok = m_rgb & ~rgb_tam
    ir_tam = m_ir & (u < s3)
    ir_blok = m_ir & ~ir_tam
    return rgb_tam, rgb_blok, ir_tam, ir_blok


def blok_tohum(seed, epoch, bi):
    return (h01.tohum(seed, epoch, bi) + BLOK_TOHUM_EK) % (2 ** 63 - 1)


def blok_maskeleri(indeksler, H, W, seed, epoch, bi, device="cpu"):
    """Blok modundaki görüntü indeksleri (artan sıra) → {i: (H×W bool maske [device], meta)}. Deterministik:
    yalnız (seed, epoch, bi, indeks sırası, H, W)'ye bağlı; cihazdan bağımsız (çekilişler CPU üretecinde)."""
    import torch
    g = torch.Generator()
    g.manual_seed(blok_tohum(seed, epoch, bi))
    out = {}
    for i in indeksler:
        c = HUCRE[int(torch.randint(0, len(HUCRE), (1,), generator=g))]
        oy = int(torch.randint(0, c, (1,), generator=g))
        ox = int(torch.randint(0, c, (1,), generator=g))
        q = Q_ARALIK[0] + (Q_ARALIK[1] - Q_ARALIK[0]) * float(torch.rand(1, generator=g))
        gh, gw = math.ceil((H + oy) / c), math.ceil((W + ox) / c)
        izgara = torch.rand(gh, gw, generator=g) < q
        m = izgara.to(device).repeat_interleave(c, dim=0).repeat_interleave(c, dim=1)[oy:oy + H, ox:ox + W]
        out[int(i)] = (m, {"c": c, "oy": oy, "ox": ox, "q": q, "izgara": [gh, gw]})
    return out


def bant_var(m, n=BANT_SATIR):
    """m: H×W bool → en az n ardışık TAMAMEN maskeli satır var mı (tam genişlikte yatay bant)."""
    satir = m.all(dim=1).to(m.device).int()
    if satir.numel() < n:
        return False
    return bool((satir.unfold(0, n, 1).sum(dim=1) == n).any())


def dilim_uygula(img, rgb_tam, rgb_blok, ir_tam, ir_blok, bloklar):
    """img: B×4×H×W (yerinde). bloklar: blok_maskeleri çıktısı."""
    if bool(rgb_tam.any()):
        img[rgb_tam.to(img.device), 0:3] = 0
    if bool(ir_tam.any()):
        img[ir_tam.to(img.device), 3] = 0
    for i, (m, _) in bloklar.items():
        if bool(rgb_blok[i]):
            img[i, 0:3].masked_fill_(m, 0)
        elif bool(ir_blok[i]):
            img[i, 3].masked_fill_(m, 0)
        else:
            raise AssertionError(f"H05: blok maskesi blok modunda olmayan görüntüye ({i})")
    return img


def adim(img, seed, epoch, bi, p_d, pay):
    """Tek batch'in tamamı (eğitimde preprocess_batch'in yaptığı): maskeler + uygulama. Dönüş: (modlar, bloklar, u)."""
    _, _, u = h01.maskeler(img.shape[0], seed, epoch, bi, p_d)       # H01 ile AYNI çekiliş
    rgb_tam, rgb_blok, ir_tam, ir_blok = mod_maskeleri(u, p_d, pay)
    idx = [int(i) for i in (rgb_blok | ir_blok).nonzero().flatten()]
    bloklar = blok_maskeleri(idx, img.shape[2], img.shape[3], seed, epoch, bi, img.device) if idx else {}
    dilim_uygula(img, rgb_tam, rgb_blok, ir_tam, ir_blok, bloklar)
    return (rgb_tam, rgb_blok, ir_tam, ir_blok), bloklar, u


def _gorsel(once, sonra, modlar, bloklar, yol, en_cok=8):
    """Satır = görüntü; sütunlar: önce RGB | önce IR | sonra RGB | sonra IR; mod etiketi (+ blok c/q)."""
    import cv2
    import numpy as np
    rgb_tam, rgb_blok, ir_tam, ir_blok = modlar
    satirlar = []
    for i in range(min(en_cok, once.shape[0])):
        def rgb(t):
            return cv2.cvtColor((t[0:3].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

        def ir(t):
            return cv2.cvtColor((t[3].numpy() * 255).round().astype(np.uint8), cv2.COLOR_GRAY2BGR)
        parca = [rgb(once[i]), ir(once[i]), rgb(sonra[i]), ir(sonra[i])]
        etiket = ("RGB TAM" if bool(rgb_tam[i]) else "RGB BLOK" if bool(rgb_blok[i]) else
                  "IR TAM" if bool(ir_tam[i]) else "IR BLOK" if bool(ir_blok[i]) else "dokunulmadi")
        if i in bloklar:
            meta = bloklar[i][1]
            etiket += f" c{meta['c']} q{meta['q']:.2f} %{100 * float(bloklar[i][0].float().mean()):.0f}"
        renk = (0, 200, 0) if etiket == "dokunulmadi" else (0, 0, 255)
        for j, p in enumerate(parca):
            cv2.putText(p, ["once RGB 0:3", "once IR 3", "sonra RGB", "sonra IR"][j], (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(parca[2], etiket, (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2, cv2.LINE_AA)
        satirlar.append(np.concatenate(parca, axis=1))
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", np.concatenate(satirlar, axis=0))   # ASCII-dışı yol güvenli
    if ok:
        Path(yol).write_bytes(buf.tobytes())


def dilimtrainer_sinifi(DetectionTrainer, p_d=P_D, pay=PAY, duman_dir=None):
    """Çatalın DetectionTrainer'ından türeyen DilimTrainer (yalnız preprocess_batch ezilir; H01 mdtrainer_sinifi deseni)."""
    import torch

    class DilimTrainer(DetectionTrainer):
        H05_P_D = p_d
        H05_PAY = pay

        def preprocess_batch(self, batch):
            batch = super().preprocess_batch(batch)
            img = batch["img"]                      # float, /255, B×4×H×W, cihazda
            assert img.ndim == 4 and img.shape[1] == 4, f"H05: 4 kanallı RGBT tensör bekleniyordu, gelen {tuple(img.shape)}"
            ep = int(self.epoch)
            if getattr(self, "_h05_ep", None) != ep:          # batch indeksi H01 ile aynı kuralla (epoch başında 0)
                self._h05_ep, self._h05_bi = ep, 0
                self._h05_say = {"goruntu": 0, "rgb_tam": 0, "rgb_blok": 0, "ir_tam": 0, "ir_blok": 0, "ikisi": 0,
                                 "rgb_sifir": 0, "ir_sifir": 0, "blok_piksel_toplam": 0.0, "bant": 0, "batch": 0}
            bi = self._h05_bi
            once = img.detach().clone() if duman_dir else None
            modlar, bloklar, u = adim(img, self.args.seed, ep, bi, self.H05_P_D, self.H05_PAY)
            rgb_tam, rgb_blok, ir_tam, ir_blok = modlar
            s = self._h05_say
            s["goruntu"] += int(img.shape[0])
            for k, m in zip(("rgb_tam", "rgb_blok", "ir_tam", "ir_blok"), modlar):
                s[k] += int(m.sum())
            s["rgb_sifir"] += int((rgb_tam | rgb_blok).sum()); s["ir_sifir"] += int((ir_tam | ir_blok).sum())
            s["ikisi"] += int(((rgb_tam | rgb_blok) & (ir_tam | ir_blok)).sum())
            for m, _ in bloklar.values():
                s["blok_piksel_toplam"] += float(m.float().mean())
                s["bant"] += int(bant_var(m))
            s["batch"] += 1
            if duman_dir:
                self._h05_duman(batch, once, img, modlar, bloklar, u, ep, bi)
            self._h05_bi = bi + 1
            try:
                nb = len(self.train_loader)
            except Exception:
                nb = None
            if nb is not None and self._h05_bi == nb:      # epoch'un son batch'i → sayımları yaz
                yol = Path(self.save_dir) / "md_sayim.json"
                kayit = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {
                    "p_d": self.H05_P_D, "dilim_modu": "blok", "dilim_pay": self.H05_PAY, "hucre": list(HUCRE),
                    "q_aralik": list(Q_ARALIK), "epochlar": {}}
                kayit["epochlar"][str(ep)] = dict(s)
                h01._atomik_json(yol, kayit)
                g = max(1, s["goruntu"]); nbk = max(1, s["rgb_blok"] + s["ir_blok"])
                print(f"[H05] epoch {ep}: {s['goruntu']} görüntü · RGB tam {s['rgb_tam'] / g:.3f} blok {s['rgb_blok'] / g:.3f}"
                      f" · IR tam {s['ir_tam'] / g:.3f} blok {s['ir_blok'] / g:.3f} · ikisi {s['ikisi']} · blok piksel ort "
                      f"{s['blok_piksel_toplam'] / nbk:.3f} · bant {s['bant']}", flush=True)
            return batch

        # ---- duman enstrümantasyonu (eğitim tensörünü değiştirmez; yalnız okur)
        def _h05_duman(self, batch, once, sonra, modlar, bloklar, u, ep, bi):
            d = Path(duman_dir)
            yol = d / "birim_sayim.json"
            k = json.loads(yol.read_text(encoding="utf-8")) if yol.exists() else {
                "p_d": self.H05_P_D, "dilim_pay": self.H05_PAY, "seed": int(self.args.seed), "preprocess_batch_cagri": 0,
                "goruntu": 0, "rgb_tam": 0, "rgb_blok": 0, "ir_tam": 0, "ir_blok": 0, "ikisi": 0, "ihlal": [],
                "blok_oran_disi": [], "blok_ornek": [], "bant": 0, "kanal_sayisi": int(sonra.shape[1]),
                "bozulma_sys_modules": sorted(m for m in sys.modules if "bozulma" in m.lower()),
                "trainer_mro": [f"{c.__module__}.{c.__name__}" for c in type(self).__mro__[:3]], "ornek_maske": []}
            rgb_tam, rgb_blok, ir_tam, ir_blok = modlar
            a, b = once.float(), sonra.float()
            for i in range(a.shape[0]):
                rt, rb, it, ib = bool(rgb_tam[i]), bool(rgb_blok[i]), bool(ir_tam[i]), bool(ir_blok[i])
                if (rt or rb) and (it or ib):
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: iki modalite birden")
                if rt and not (b[i, 0:3].abs().max().item() == 0 and torch.equal(a[i, 3], b[i, 3])):
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: RGB tam yanlış")
                if it and not (b[i, 3].abs().max().item() == 0 and torch.equal(a[i, 0:3], b[i, 0:3])):
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: IR tam yanlış")
                if rb or ib:
                    if i not in bloklar:
                        k["ihlal"].append(f"e{ep} b{bi} i{i}: blok modunda maske yok"); continue
                    m, meta = bloklar[i]
                    m = m.to(b.device)
                    kan, diger = (slice(0, 3), slice(3, 4)) if rb else (slice(3, 4), slice(0, 3))
                    dogru = (bool((b[i, kan][:, m] == 0).all()) and torch.equal(b[i, kan][:, ~m], a[i, kan][:, ~m])
                             and torch.equal(b[i, diger], a[i, diger]))
                    if not dogru:
                        k["ihlal"].append(f"e{ep} b{bi} i{i}: {'RGB' if rb else 'IR'} blok yanlış uygulandı")
                    oran = float(m.float().mean())
                    if not (0.05 <= oran <= 0.75):
                        k["blok_oran_disi"].append(f"e{ep} b{bi} i{i}: oran {oran:.3f}")
                    bnt = bant_var(m)
                    k["bant"] += int(bnt)
                    if len(k["blok_ornek"]) < 40:
                        k["blok_ornek"].append({"epoch": ep, "batch": bi, "i": i, "mod": "rgb_blok" if rb else "ir_blok",
                                                "oran": round(oran, 4), "bant": bnt, **{x: (round(y, 4) if isinstance(y, float) else y)
                                                                                         for x, y in meta.items()}})
                if not (rt or rb or it or ib) and not torch.equal(a[i], b[i]):
                    k["ihlal"].append(f"e{ep} b{bi} i{i}: maskesiz görüntü değişti")
            k["preprocess_batch_cagri"] += 1
            k["goruntu"] += int(a.shape[0])
            for ad, m in zip(("rgb_tam", "rgb_blok", "ir_tam", "ir_blok"), modlar):
                k[ad] += int(m.sum())
            k["ikisi"] += int(((rgb_tam | rgb_blok) & (ir_tam | ir_blok)).sum())
            if len(k["ornek_maske"]) < 4:
                k["ornek_maske"].append({"epoch": ep, "batch": bi, "tohum": h01.tohum(self.args.seed, ep, bi),
                                         "blok_tohum": blok_tohum(self.args.seed, ep, bi),
                                         "u": [round(float(x), 4) for x in u],
                                         **{ad: m.int().tolist() for ad, m in zip(("rgb_tam", "rgb_blok", "ir_tam", "ir_blok"), modlar)}})
            try:
                k["batch_epoch_basina"] = len(self.train_loader)
            except Exception:
                pass
            k["epochs"] = int(self.epochs)
            h01._atomik_json(yol, k)
            if ep == 0 and bi == 0:
                _gorsel(a.cpu(), b.cpu(), [x.cpu() for x in modlar], {i: (m.cpu(), mt) for i, (m, mt) in bloklar.items()},
                        d / "ilk_batch.png")
            if bloklar:
                gorulen = json.loads((d / "blok_ornek_batch.json").read_text(encoding="utf-8")) if (d / "blok_ornek_batch.json").exists() else None
                modlar_burada = {"rgb_blok" if bool(rgb_blok[i]) else "ir_blok" for i in bloklar}
                hedef = None
                if gorulen is None:
                    hedef = "blok_ornek_batch"
                elif len(gorulen.get("goruntu_modlari", [])) < 2 and not (d / "blok_ornek_batch_2.png").exists() \
                        and modlar_burada - set(gorulen["goruntu_modlari"]):
                    hedef = "blok_ornek_batch_2"          # ilk örnekte görülmeyen blok modu (RGB/IR) da görsellensin
                if hedef:
                    _gorsel(a.cpu(), b.cpu(), [x.cpu() for x in modlar], {i: (m.cpu(), mt) for i, (m, mt) in bloklar.items()},
                            d / f"{hedef}.png")
                    kayit = {"epoch": ep, "batch": bi, "goruntu_modlari": sorted(modlar_burada),
                             "bloklar": {str(i): mt for i, (_, mt) in bloklar.items()}}
                    if hedef == "blok_ornek_batch":
                        h01._atomik_json(d / "blok_ornek_batch.json", kayit)
                    else:
                        gorulen["goruntu_modlari"] = sorted(set(gorulen["goruntu_modlari"]) | modlar_burada)
                        gorulen["ikinci"] = kayit
                        h01._atomik_json(d / "blok_ornek_batch.json", gorulen)

    return DilimTrainer


def main():
    # 1) bizim bayraklarımız; geri kalan argümanlar _egit_rgbt.py'ye AYNEN gider (H01 ile aynı akış)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--modalite-dropout", type=float, default=P_D)
    ap.add_argument("--dilim-modu", choices=["blok"], default="blok")
    ap.add_argument("--dilim-pay", type=float, default=PAY)
    a, kalan = ap.parse_known_args()
    ap2 = argparse.ArgumentParser(add_help=False)
    ap2.add_argument("--repo", required=True)
    ap2.add_argument("--kol", required=True)
    b, _ = ap2.parse_known_args(kalan)
    if b.kol != "dual":
        raise SystemExit(f"HATA: dilim-modu dropout yalnız dual (RGBT, 4 kanal) kolunda anlamlı; gelen --kol {b.kol}")
    if not (0.0 < a.modalite_dropout <= 1.0):
        raise SystemExit(f"HATA: --modalite-dropout (0, 1] aralığında olmalı: {a.modalite_dropout}")
    if not (0.0 <= a.dilim_pay <= 1.0):
        raise SystemExit(f"HATA: --dilim-pay [0, 1] aralığında olmalı: {a.dilim_pay}")
    duman_dir = os.environ.get("H05_DUMAN_DIR") or None

    # 2) _egit_rgbt içe aktarılır → çatal sys.path[0]'a, aynı yol doğrulaması (H01 ile aynı)
    sys.path.insert(0, str(SCRIPTS))
    import _egit_rgbt
    repo = os.path.abspath(b.repo)
    sys.path.insert(0, repo)
    import ultralytics
    if not os.path.abspath(ultralytics.__file__).startswith(repo):
        raise SystemExit(f"HATA: ultralytics çataldan değil: {ultralytics.__file__} (beklenen {repo})")
    from ultralytics.engine.model import Model
    from ultralytics.models.yolo.detect import DetectionTrainer

    DilimTrainer = dilimtrainer_sinifi(DetectionTrainer, a.modalite_dropout, a.dilim_pay, duman_dir)
    if duman_dir:
        h01.dogrulayici_enstrumani(duman_dir)
        print(f"[H05] DUMAN enstrümantasyonu açık → {duman_dir}", flush=True)
    assert "bozulma" not in sys.modules, "H05: eğitim süreci scripts/bozulma.py'yi içe aktarmamalı (kart: kod bağımsızlığı)"

    orij_train = Model.train

    def train(self, trainer=None, **kw):
        assert trainer is None, "H05: beklenmeyen trainer argümanı"
        return orij_train(self, trainer=DilimTrainer, **kw)
    Model.train = train
    s1, s2, s3, s4 = sinirlar(a.modalite_dropout, a.dilim_pay)
    print(f"[H05] dilim-modu {a.dilim_modu} · p_d={a.modalite_dropout} pay={a.dilim_pay} · u bantları RGB tam [0,{s1:.4g}) "
          f"blok [{s1:.4g},{s2:.4g}) · IR tam [{s2:.4g},{s3:.4g}) blok [{s3:.4g},{s4:.4g}) · c {HUCRE} q~U{Q_ARALIK} · "
          f"u çekilişi {h01.__name__}.maskeler · trainer=DilimTrainer({DetectionTrainer.__module__}.DetectionTrainer)", flush=True)

    # 3) ebeveynle birebir aynı eğitim çağrısı
    sys.argv = [sys.argv[0]] + kalan
    _egit_rgbt.main()


if __name__ == "__main__":
    main()
