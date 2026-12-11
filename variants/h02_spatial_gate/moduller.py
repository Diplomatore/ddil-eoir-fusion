# -*- coding: utf-8 -*-
"""H02 — uzamsal (konum başına) güvenilirlik kapılı concat (kart: hypotheses/H02.md "Değişen tek şey").

  Concat(w_rgb ⊙ F_rgb, w_ir ⊙ F_ir),   [w_rgb, w_ir] = 2·σ(Conv1×1_{16→2}(SiLU(Conv3×3_{2C→16}(Concat(F_rgb, F_ir)))))

w konum başına bir haritadır (B×2×H×W). Son 1×1 katman (ağırlık ve sapma) SIFIRLA başlatılır → başlangıçta w ≡ 1
(2·σ(0) = 1, float'ta tam) ve modül çatalın `Concat([F_rgb, F_ir], 1)`'iyle bit düzeyinde aynı çıktıyı verir.

Bu dosya ultralytics İÇE AKTARMAZ (yalnız torch): best.pt'yi yükleyecek her süreç önce bu modülü
`variants.h02_spatial_gate.moduller` adıyla içe aktarmalı (pickle sınıf yolu; kart "Yükleme tuzağı").
Rakip koduna (baselines/) dokunulmaz; değişim çalışma zamanında, kurulmuş `DetectionModel.model[21..23]` üzerinde yapılır
(`kapi_tak`). `parse_model` yamalanmaz.
"""
import copy

import torch
import torch.nn as nn

KAPI_KATMANLARI = (21, 22, 23)   # yolov8-RGBT-midfusion.yaml: Concat backbone P3 / P4 / P5 (from [6,16] [8,18] [10,20])
GIZLI = 16                       # kart: Conv3×3_{2C→16}
SINIF_YOLU = "variants.h02_spatial_gate.moduller"


class UzamsalKapiConcat(nn.Module):
    """forward(x: [F_rgb, F_ir]) → B×2C×H×W. `kapi` alt modülünün çıktısı ham logit (B×2×H×W); w = 2·σ(logit)."""

    def __init__(self, c_mod, gizli=GIZLI):
        super().__init__()
        self.c_mod, self.gizli, self.d = int(c_mod), int(gizli), 1
        self.kapi = nn.Sequential(nn.Conv2d(2 * self.c_mod, self.gizli, 3, 1, 1), nn.SiLU(),
                                  nn.Conv2d(self.gizli, 2, 1, 1, 0))
        nn.init.zeros_(self.kapi[2].weight)   # özdeşlik başlangıcı (kart): w ≡ 1
        nn.init.zeros_(self.kapi[2].bias)

    @staticmethod
    def agirlik(logit):
        return 2.0 * torch.sigmoid(logit)

    def forward(self, x):
        f_rgb, f_ir = x
        w = self.agirlik(self.kapi(torch.cat((f_rgb, f_ir), 1)))
        return torch.cat((w[:, 0:1] * f_rgb, w[:, 1:2] * f_ir), 1)


def param_sayisi(m):
    return int(sum(p.numel() for p in m.parameters()))


def beklenen_ek_param(c_mod, gizli=GIZLI):
    """Conv3×3 (2C·g·9 + g) + Conv1×1 (g·2 + 2)."""
    return 2 * c_mod * gizli * 9 + gizli + gizli * 2 + 2


def _cikti_listesi(y):
    if isinstance(y, torch.Tensor):
        return [y]
    out = []
    for v in y:
        out += _cikti_listesi(v)
    return out


def _esit(ya, yb):
    a, b = _cikti_listesi(ya), _cikti_listesi(yb)
    if len(a) != len(b) or any(x.shape != z.shape for x, z in zip(a, b)):
        return False, float("inf")
    fark = max(float((x - z).abs().max()) for x, z in zip(a, b))
    return all(torch.equal(x, z) for x, z in zip(a, b)), fark


def giris_kanallari(model, katmanlar=KAPI_KATMANLARI, ch=4, boy=64):
    """Kurulmuş modelin KOPYASINDA eval ileri geçişiyle (BN istatistiği değişmez) katmanların giriş kanallarını okur."""
    kopya = copy.deepcopy(model).eval()
    goruldu = {}
    kancalar = [kopya.model[i].register_forward_pre_hook(
        lambda mod, inp, i=i: goruldu.__setitem__(i, [tuple(t.shape) for t in inp[0]])) for i in katmanlar]
    with torch.no_grad():
        kopya(torch.zeros(1, ch, boy, boy))
    for k in kancalar:
        k.remove()
    return goruldu


def kapi_tak(model, katmanlar=KAPI_KATMANLARI, gizli=GIZLI, tohum=0, ch=4, ozdeslik_dene=True):
    """`model.model[i]` (çatalın Concat'i) yerine UzamsalKapiConcat koyar (yerinde). Dönüş: rapor sözlüğü.

    - Kanal sayıları kurulmuş modelden okunur (n ölçeği: P3 64, P4 128, P5 256 / modalite); iki modalite eşit olmalı.
    - Yeni katmanların ilk değeri `torch.random.fork_rng` içinde sabit tohumla üretilir → global torch RNG akışı
      ebeveyndekiyle (H01) aynı kalır (veri artırma / dropout maskeleri birebir eşli).
    - `.f`, `.i`, `.type` eski katmandan kopyalanır (`_predict_once` döngüsü); `.np` yeni parametre sayısıdır.
    - Özdeşlik denemesi: değişimden ÖNCEKİ ve SONRAKİ modelin KOPYALARI aynı rastgele girdide (eval ve train kipinde)
      bit düzeyinde aynı çıktıyı vermeli (kart: duman "w ≡ 1 başlangıç özdeşliği"). Gerçek model ileri geçiş görmez.
    """
    once = copy.deepcopy(model) if ozdeslik_dene else None
    p_once = param_sayisi(model)
    sekiller = giris_kanallari(model, katmanlar, ch)
    rapor = {"katmanlar": [], "param_once": p_once, "gizli": gizli, "sinif": f"{SINIF_YOLU}.UzamsalKapiConcat"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1_000_003 * (int(tohum) + 1) + 21)
        for i in katmanlar:
            eski = model.model[i]
            assert type(eski).__name__ == "Concat" and isinstance(eski.f, (list, tuple)) and len(eski.f) == 2 \
                and getattr(eski, "d", 1) == 1, f"katman {i} beklenen 2 girişli Concat(1) değil: {type(eski).__name__} f={eski.f}"
            (b0, c_rgb, h0, w0), (b1, c_ir, h1, w1) = sekiller[i]
            assert c_rgb == c_ir and (h0, w0) == (h1, w1), f"katman {i}: modalite şekilleri farklı {sekiller[i]}"
            yeni = UzamsalKapiConcat(c_rgb, gizli)
            yeni.f, yeni.i, yeni.type = eski.f, eski.i, eski.type
            yeni.np = param_sayisi(yeni)
            assert yeni.np == beklenen_ek_param(c_rgb, gizli)
            model.model[i] = yeni
            rapor["katmanlar"].append({"i": i, "f": list(eski.f), "c_mod": c_rgb, "ek_param": yeni.np})
    rapor["param_sonra"] = param_sayisi(model)
    rapor["ek_param"] = rapor["param_sonra"] - p_once
    if ozdeslik_dene:
        rapor["ozdeslik"] = ozdeslik_sina(once, model, ch)
    return rapor


def ozdeslik_sina(once, sonra, ch=4, tohum=12345):
    """İki modelin KOPYALARINI aynı girdide karşılaştırır (eval: tam çıktı; train: Detect ham çıktıları)."""
    g = torch.Generator().manual_seed(tohum)
    x = torch.rand(2, ch, 96, 128, generator=g)
    sonuc = {}
    for kip in ("eval", "train"):
        a, b = copy.deepcopy(once), copy.deepcopy(sonra)
        a.train(kip == "train"); b.train(kip == "train")
        with torch.no_grad():
            esit, fark = _esit(a(x), b(x))
        sonuc[kip] = {"bit_esit": bool(esit), "maks_mutlak_fark": fark}
    sonuc["gecti"] = all(v["bit_esit"] for v in sonuc.values() if isinstance(v, dict))
    return sonuc


def kapi_modulleri(model):
    return [m for m in model.modules() if isinstance(m, UzamsalKapiConcat)]
