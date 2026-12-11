# -*- coding: utf-8 -*-
"""H02 — uzamsal güvenilirlik kapısı eğitim sarmalayıcısı (kart: hipotezler/H02.md). rakip/ altında hiçbir dosya değişmez.

Ebeveyn H01 (`yolov8_dual_md`) ile TEK fark: orta-füzyon modelinin katman 21/22/23'teki `Concat`'leri
`UzamsalKapiConcat` ile değiştirilir (varyantlar/h02_uzamsal_kapi/moduller.py; son 1×1 sıfır başlangıç → w ≡ 1).

Nasıl:
  - `KapiTrainer`, H01'in `MDTrainer`'ından türer. MDTrainer H01 modülü `varyantlar.h01_modalite_dropout.egit`
    İÇE AKTARILARAK kurulur (kopya değil) → `preprocess_batch` (modalite-dropout, p_d, batch başına RNG) birebir H01.
  - YALNIZ `get_model` ezilir: çatalın `DetectionTrainer.get_model`'i (yolov8n-RGBT-midfusion.yaml) modeli kurar,
    ardından `kapi_tak` katman 21–23'ü değiştirir. EMA ve optimizer `get_model`'den SONRA kurulduğu için kapı
    parametreleri onlara dahildir. Yeni katmanların ilk değeri fork_rng içinde üretilir → global RNG akışı H01 ile aynı.
  - Özdeşlik (kart duman maddesi): değişimden önceki/sonraki modelin kopyaları aynı girdide bit-eşit çıktı vermeli;
    vermezse eğitim BAŞLAMAZ. Sonuç eğitim klasörüne `kapi_ozdeslik.json` (rakip_kos.py bunu metrics.json'a
    `kapi_ozdeslik_maks_fark` olarak taşır).
  - Eğitim çağrısı `scripts/_egit_rgbt.py` DEĞİŞTİRİLMEDEN aynı süreçte (H01 ile aynı yol): çatalın `Model.train`'i
    sarılıp `trainer=KapiTrainer` verilir.
  - best.pt modeli `varyantlar.h02_uzamsal_kapi.moduller.UzamsalKapiConcat` sınıf yoluyla pickle'lar → yükleyen süreç
    önce o modülü içe aktarmalı (degerlendir.py bunu yapar; kart "Yükleme tuzağı").

Duman enstrümantasyonu (yalnız H02_DUMAN_DIR ortam değişkeni varsa; eğitim davranışını değiştirmez): H01'in
birim_sayim.json / birim_validator.json / ilk_batch.png enstrümanları AYNI kodla bu klasöre yazılır (dropout aynı mı,
doğrulayıcıda dropout yok mu) + kapi_ozdeslik.json kopyası.

Kullanım (rakip_kos.py --rakip yolov8_dual_kapi bunu çağırır; argümanlar _egit_rgbt.py ile aynı + --modalite-dropout):
  python varyantlar/h02_uzamsal_kapi/egit.py --modalite-dropout 0.30 --repo rakip/yolov11rgbt --kol dual ...
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SCRIPTS = WS / "scripts"
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))       # varyantlar.* paket yolları (pickle sınıf yolu bunlara bağlı)

from varyantlar.h01_modalite_dropout import egit as h01                     # noqa: E402  (tek-değişken: aynı modül)
from varyantlar.h02_uzamsal_kapi import moduller as M                      # noqa: E402

assert M.UzamsalKapiConcat.__module__ == M.SINIF_YOLU, M.UzamsalKapiConcat.__module__


def kapitrainer_sinifi(MDTrainer, duman_dir=None):
    """H01 MDTrainer'ından türeyen KapiTrainer (yalnız get_model ezilir)."""

    class KapiTrainer(MDTrainer):
        H02_KATMANLAR = M.KAPI_KATMANLARI
        H02_GIZLI = M.GIZLI

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            rapor = M.kapi_tak(model, self.H02_KATMANLAR, self.H02_GIZLI, tohum=int(self.args.seed),
                               ch=int(getattr(model, "yaml", {}).get("ch", 4)))
            oz = rapor["ozdeslik"]
            print(f"[H02] uzamsal kapı takıldı: katman {list(self.H02_KATMANLAR)} · c_mod "
                  f"{[k['c_mod'] for k in rapor['katmanlar']]} · ek param {rapor['ek_param']} "
                  f"({rapor['param_once']} → {rapor['param_sonra']}) · özdeşlik eval={oz['eval']['bit_esit']} "
                  f"train={oz['train']['bit_esit']} (maks fark {max(oz['eval']['maks_mutlak_fark'], oz['train']['maks_mutlak_fark'])})",
                  flush=True)
            yol = Path(self.save_dir) / "kapi_ozdeslik.json"
            h01._atomik_json(yol, rapor)
            if duman_dir:
                Path(duman_dir).mkdir(parents=True, exist_ok=True)
                shutil.copy2(yol, Path(duman_dir) / "kapi_ozdeslik.json")
            if not oz["gecti"]:
                raise SystemExit(f"H02 DUR: özdeşlik başlangıcı tutmadı (w ≡ 1 iken çıktı ebeveynden farklı): {oz}")
            return model

    return KapiTrainer


def main():
    # 1) --modalite-dropout H01 ile aynı bayrak; geri kalan argümanlar _egit_rgbt.py'ye AYNEN gider
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--modalite-dropout", type=float, default=0.30)
    a, kalan = ap.parse_known_args()
    ap2 = argparse.ArgumentParser(add_help=False)
    ap2.add_argument("--repo", required=True)
    ap2.add_argument("--kol", required=True)
    b, _ = ap2.parse_known_args(kalan)
    if b.kol != "dual":
        raise SystemExit(f"HATA: uzamsal kapı yalnız dual (RGBT, 4 kanal) kolunda anlamlı; gelen --kol {b.kol}")
    if not (0.0 < a.modalite_dropout <= 1.0):
        raise SystemExit(f"HATA: --modalite-dropout (0, 1] aralığında olmalı: {a.modalite_dropout}")
    duman_dir = os.environ.get("H02_DUMAN_DIR") or None

    # 2) _egit_rgbt içe aktarılır (np.trapz takma adı, Y6) → çatal sys.path[0]'a, aynı yol doğrulaması (H01 ile aynı)
    sys.path.insert(0, str(SCRIPTS))
    import _egit_rgbt  # noqa: F401
    repo = os.path.abspath(b.repo)
    sys.path.insert(0, repo)
    import ultralytics
    if not os.path.abspath(ultralytics.__file__).startswith(repo):
        raise SystemExit(f"HATA: ultralytics çataldan değil: {ultralytics.__file__} (beklenen {repo})")
    from ultralytics.engine.model import Model
    from ultralytics.models.yolo.detect import DetectionTrainer

    MDTrainer = h01.mdtrainer_sinifi(DetectionTrainer, a.modalite_dropout, duman_dir)
    KapiTrainer = kapitrainer_sinifi(MDTrainer, duman_dir)
    if duman_dir:
        h01.dogrulayici_enstrumani(duman_dir)
        print(f"[H02] DUMAN enstrümantasyonu açık → {duman_dir}", flush=True)

    orij_train = Model.train

    def train(self, trainer=None, **kw):
        assert trainer is None, "H02: beklenmeyen trainer argümanı"
        return orij_train(self, trainer=KapiTrainer, **kw)
    Model.train = train
    print(f"[H02] modalite-dropout p_d={a.modalite_dropout} (H01 MDTrainer.preprocess_batch, modül "
          f"{h01.__name__}) · trainer=KapiTrainer(get_model → UzamsalKapiConcat × {len(M.KAPI_KATMANLARI)}, gizli {M.GIZLI})",
          flush=True)

    # 3) ebeveynle birebir aynı eğitim çağrısı
    sys.argv = [sys.argv[0]] + kalan
    _egit_rgbt.main()


if __name__ == "__main__":
    main()
