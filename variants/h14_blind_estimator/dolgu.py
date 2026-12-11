# -*- coding: utf-8 -*-
"""H14 — paket kaybı dolguları (sıfır / gri / önceki satır / zaman), YALNIZ ANA senaryonun bozulma.py RNG'si üzerinden.

Neden ayrı modül: Colab paketinde `scripts/bozulma.py` k4b sürümüne PİNLİ (H01/H05 ile aynı değerlendirme kodu) ve H11/H14 ek
senaryolarını içermez. Colab'daki s0 kapısı maske kalitesini (AUROC_G, kart 's0 kapısı') ölçmek için gri/satır/zaman dolgularına
ihtiyaç duyar. Bu modül ANA senaryonun (paket_kaybi_p30/p50) çekilişini `bozulma.boz` ile AYNEN yapar (düşen modalite, kayıp
şerit kümesi, şerit dışı pikseller ana senaryoyla bayt-aynı) ve yalnız kayıp şeridi doldurur. Yerel `scripts/bozulma.py`
(EK_SENARYOLAR, v2) ile 420 val karesinde bayt-aynılığı `scripts/analysis/h14_asama0.py bayt` sınar.
Kayıp şerit kümesi ana senaryonun RNG dizisinin bağımsız yeniden üretimidir (modalite → şerit seçimi) ve sıfır-dolgulu ana
çıktıyla tutarlılığı her çağrıda doğrulanır (şerit dışı bayt-aynı; öteki modalite aynı).
"""
import numpy as np

GRI = 128
DOLGULAR = ("sifir", "gri", "satir", "zaman")


def kayip_seritler(BZ, h, ana, goruntu_id, bozulma_seed=0):
    """(düşen modalite, kayıp şerit indeksleri (artan), şerit yüksekliği) — bozulma.py'nin KENDİ RNG dizisi."""
    rng = BZ._rng(bozulma_seed, ana, goruntu_id)
    d = "rgb" if rng.integers(0, 2) == 0 else "ir"
    pr = BZ.PARAM[ana]
    Y = int(pr["serit_yukseklik"])
    n = int(np.ceil(h / Y)); k = int(round(pr["p"] * n))
    kayip = sorted(int(s) for s in rng.choice(n, size=k, replace=False)) if k > 0 else []
    return d, kayip, Y


def _gri(x):
    return x[..., 0] if x.ndim == 3 else x


def doldur(x, kayip, Y, dolgu, komsu=None):
    """x: düşen modalitenin ORİJİNAL (bozulmamış) model-ölçeği dizisi. Dönüş: yeni dizi (kayıp şeritler doldurulmuş)."""
    h = x.shape[0]
    y = x.copy()
    satirlar = [(int(s) * Y, min(h, (int(s) + 1) * Y)) for s in kayip]
    if dolgu == "sifir":
        for r0, r1 in satirlar:
            y[r0:r1] = 0
    elif dolgu == "gri":
        for r0, r1 in satirlar:
            y[r0:r1] = GRI
    elif dolgu == "zaman":
        assert komsu is not None and komsu.shape == x.shape and komsu.dtype == x.dtype, "zaman: komşu uyumsuz"
        for r0, r1 in satirlar:
            y[r0:r1] = komsu[r0:r1]
    elif dolgu == "satir":
        kume = set(int(s) for s in kayip)
        for s in kayip:                     # artan sırada: art arda kayıp şeritlerde aynı satır yayılır (H11 tanımı)
            r0, r1 = int(s) * Y, min(h, (int(s) + 1) * Y)
            if r0 > 0:
                y[r0:r1] = y[r0 - 1]
            else:
                j = 0
                while j in kume:
                    j += 1
                assert j * Y < h, "bütün şeritler kayıp"
                y[r0:r1] = y[j * Y]
    else:
        raise ValueError(dolgu)
    return y


def dolgulu_boz(rgb, ir, ana, dolgu, goruntu_id, bozulma_seed=0, komsu_fn=None, BZ=None):
    """(rgb', ir', bilgi). ANA senaryo bozulma.boz ile koşulur (k4b/yerel fark etmez: ana senaryolar bayt-aynı) ve
    kayıp şerit kümesinin bağımsız yeniden üretimiyle tutarlılığı doğrulanır; sonra kayıp şerit `dolgu` ile doldurulur.
    komsu_fn(goruntu_id) → (komsu_id, rgb_k, ir_k) model ölçeğinde (yalnız dolgu='zaman')."""
    if BZ is None:
        import bozulma as BZ
    assert dolgu in DOLGULAR, dolgu
    ir = _gri(ir)
    ra, ia, ba = BZ.boz(rgb, ir, ana, goruntu_id, bozulma_seed)
    d, kayip, Y = kayip_seritler(BZ, rgb.shape[0], ana, goruntu_id, bozulma_seed)
    assert ba.get("dusen_modalite") == d and ba.get("kayip_serit") == len(kayip), (ana, goruntu_id, ba, d, len(kayip))
    h = rgb.shape[0]
    maske = np.zeros(h, bool)
    for s in kayip:
        maske[s * Y:min(h, (s + 1) * Y)] = True
    x0, xa = (rgb, ra) if d == "rgb" else (ir, ia)
    o0, oa = (ir, ia) if d == "rgb" else (rgb, ra)
    assert np.array_equal(oa, o0) and np.array_equal(xa[~maske], x0[~maske]) and not xa[maske].any(), \
        f"ana senaryo ↔ yeniden üretilen şerit kümesi tutarsız ({ana}/{goruntu_id})"
    bilgi = {"senaryo": f"{ana}_{dolgu}" if dolgu != "sifir" else ana, "dusen_modalite": d, "kayip_serit": len(kayip),
             "dolgu": dolgu, "ana_senaryo": ana, "kayip": kayip, "serit": Y}
    if dolgu == "sifir":
        return ra, ia, bilgi
    komsu = None
    if dolgu == "zaman":
        assert komsu_fn is not None, "zaman dolgusu için komşu kaynağı gerekli"
        kid, rk, ik = komsu_fn(goruntu_id)
        assert int(kid) != int(goruntu_id)
        komsu = rk if d == "rgb" else _gri(ik)
        bilgi["komsu_id"] = int(kid)
    x2 = doldur(x0, kayip, Y, dolgu, komsu)
    return (x2, ir.copy(), bilgi) if d == "rgb" else (rgb.copy(), x2, bilgi)
