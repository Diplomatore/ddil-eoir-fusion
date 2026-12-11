#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""defter_uret_k5.py — YALNIZ colab/k5_l4.ipynb üretir (v2 2026-12-09 ~14:30: k5_ood.ipynb İPTAL; kuyruk k5-l4 = M3FD test model +
kâhin + OOD katman A, --paralel N; hücre 4 = M3FD verisi (ORTAK_4 + sahne/test imzası) + OOD verisi) (diğer defterlere ve defter_uret.py çıktısına dokunmaz).
Ortak hücreler defter_uret.py'den İÇE AKTARILIR (ORTAK_1/2/3/5/5B/6 aynen; paket bölümü korumalı sürümle değişir).
Ekler: (i) koşan kuyruk koruması — Drive'da başlamış ama damgasız bir kuyruk ve son 30 dk'da güncellenmiş progress.json varsa paket
AÇILMAZ (k4_h05b ve benzeri koşarken dosyalar değişmesin); (ii) test kilidi — DDIL_TEST_KILIDI yalnız Drive'da
kuyruk/K5_TEST_KILIDI.json (şefin k5_kilit.py ac çıktısı) varsa ortama verilir; yoksa hücre 5 kuyruğu BAŞLATMAZ;
(iii) hücre 4 = OOD verisi (Drive data/ood/ood_<veri>_test.zip → sha256 → /content/data), M3FD zip'i GEREKMEZ.
Kullanım: env/.venv/Scripts/python.exe colab/defter_uret_k5.py   (sürüm paket_hazirla_k5.py --surum-yaz'dan)
"""
import json
import subprocess
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
import defter_uret as DU  # noqa: E402

AD = "k5-l4"
PAKET = "k5-paket.zip"

KORUMA = r'''# --- K5 koşan-kuyruk koruması: Drive'da başlamış ama damgasız kuyruk + taze progress.json → paket AÇILMAZ
_KL = KOK / 'runs' / 'kuyruklar'
_kosan = [p.name[:-len('.baslat.json')] for p in _KL.glob('*.baslat.json')
          if not (_KL / (p.name[:-len('.baslat.json')] + '.KUYRUK.done')).exists()]
_taze = [p.parent.name for p in (KOK / 'runs').glob('*/progress.json') if time.time() - p.stat().st_mtime < 1800]
if _kosan and _taze:
    raise SystemExit(f'DUR: Drive\'da koşan kuyruk var ({_kosan}; son 30 dk progress: {_taze[:3]}) — bitince defteri baştan çalıştır '
                     '(paket açılırsa koşan kuyruğun betikleri değişir)')
if _kosan:
    print('UYARI: damgasız kuyruk(lar) var ama 30 dk\'dır ilerleme yok (yetim olabilir):', _kosan)
'''

KILIT = r'''
# --- K5 test kilidi: yalnız şefin Drive'a koyduğu belirteç varsa (finalist sha256'sı köprüde yeniden denetlenir)
BELIRTEC = KOK / 'kuyruk' / 'K5_TEST_KILIDI.json'
if BELIRTEC.exists():
    os.environ['DDIL_TEST_KILIDI'] = 'ACIK'
    print('K5 test kilidi: AÇIK (belirteç:', json.loads(BELIRTEC.read_text(encoding='utf-8')).get('zaman'), ')')
else:
    os.environ.pop('DDIL_TEST_KILIDI', None)
    print('K5 test kilidi: KAPALI — kuyruk/K5_TEST_KILIDI.json yok. Hücre 5 kuyruğu BAŞLATMAZ (şef kilidi açınca baştan çalıştır).')
'''

VERI = r'''# 4b) OOD verisi: Drive data/ood/ood_<veri>_test.zip → /content (sha256) → /content/data/ood/<veri>/test. Görüntülere bakılmaz.
import zipfile
for v, n in (('flir', 1013), ('llvip', 3463)):
    hedef = pathlib.Path('/content/data/ood') / v / 'test'
    if (hedef / '.tamam').exists() and len(list((hedef / 'images_ir').glob('*'))) == n:
        print(v, 'zaten açık'); continue
    dz = KOK / 'data' / 'ood' / f'ood_{v}_test.zip'
    bek = (KOK / 'data' / 'ood' / f'ood_{v}_test.sha256').read_text().split()[0]
    yz = pathlib.Path('/content') / dz.name
    t0 = time.time()
    shutil.copyfile(dz, yz)
    h = hashlib.sha256()
    with open(yz, 'rb') as f:
        for parca in iter(lambda: f.read(1 << 24), b''):
            h.update(parca)
    assert h.hexdigest() == bek, f'{v}: SHA256 UYUŞMUYOR {h.hexdigest()} ≠ {bek} — DUR, şefe bildir'
    with zipfile.ZipFile(yz) as z:
        z.extractall('/content/data')
    s = {m: len(list((hedef / f'images_{m}').glob('*'))) for m in ('rgb', 'ir')}
    assert s['rgb'] == s['ir'] == n, f'{v}: görüntü sayısı {s} ≠ {n}'
    print(f'{v}: sha256 OK, {n} kare açıldı ({time.time() - t0:.0f} s)')
'''

BASLIK = """# K5 — Kilitli test (M3FD model + kâhin) ve OOD sıfır-atış (LLVIP + FLIR, katman A) · kuyruk `k5-l4` · NVIDIA L4

DDIL EO/IR · finalist listesi `sonuclar/k5-finalistler.md` · eğitim YOK, yalnız değerlendirme · `--paralel N` (CPU çekirdeğine göre 2–4).

**Tek adım:** Çalışma zamanı = L4 → **Tümünü çalıştır**. (≈ 11–13 sa; oturum koparsa yeniden Tümünü çalıştır → 5b DEVAM kaldığı yerden sürer.)

* Paket `k5-paket.zip` (AYRI ad). Drive'da koşan bir kuyruk varsa hücre 1 paketi AÇMAZ ve durur.
* **Test kilidi:** kuyruk yalnız Drive'da `kuyruk/K5_TEST_KILIDI.json` (şefin belirteci) varsa başlar. Yoksa hücre 5 hiçbir şey koşmaz.
* Aşama 1 = 4 satırlık köprü dumanı (val 32 kare, kilit gerekmez); kapı geçerse aşama 3 = 90 satır (M3FD 48 → FLIR 21 → LLVIP 21).
* Bitince hücre 6 → `k5-l4_sonuc.zip` (Drive kökü) → bilgisayarda `WS/colab/gelen/` altına (açma, şef açar).
"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    surum = subprocess.run([sys.executable, str(BURADA / "paket_hazirla_k5.py"), "--surum-yaz"], capture_output=True, text=True,
                           encoding="utf-8", check=True).stdout.strip().splitlines()[-1]
    assert len(surum) == 12, surum
    bas = f"AD = '{AD}'   # bu defterin kuyruğu\nYOLO_AD = '{DU.TABAN_AD}'   # (hücre 6 özel kapı betiği için; K5'te etkisiz)\n"
    assert DU.ORTAK_1.count(DU.ORTAK_1_PAKET_ESKI) == 1
    paket_bolumu = KORUMA + DU.ORTAK_1_PAKET_KORUMALI.replace("__PAKET_ADI__", PAKET).replace("__BEKLENEN_PAKET__", surum)
    h1 = DU.ORTAK_1.replace(DU.ORTAK_1_PAKET_ESKI, paket_bolumu) + KILIT
    on5 = ("if os.environ.get('DDIL_TEST_KILIDI') != 'ACIK' or not (KOK / 'kuyruk' / 'K5_TEST_KILIDI.json').exists():\n"
           "    raise SystemExit('K5 test kilidi KAPALI: kuyruk başlatılmadı (şef belirteci Drive kuyruk/ altına koyunca hücre 1\\'den başla)')\n")
    paralel = ("# K5: değerlendirme yalnız çıkarım → aynı L4'te eşzamanlı satırlar sonucu değiştirmez (yerel ölçüm 8 çekirdek: N=3 → 2.5×, N=4 → 2.7× (+ ön-yükleme),\n"
               "# mAP aynı). Darboğaz CPU (PNG/JPEG çözme, bozulma) → N çekirdek sayısından. GPU-meşgul denetimi yalnız hücre 2'de.\n"
               "PARALEL = int(os.environ.get('K5_PARALEL', 0)) or (4 if (os.cpu_count() or 8) >= 8 else 3 if (os.cpu_count() or 8) >= 6 else 2)\n"
               "print('K5 paralel satır:', PARALEL, '· CPU', os.cpu_count())\n")
    assert DU.ORTAK_5.count("'--paralel', '1'") == 1 and DU.ORTAK_5B.count("'--paralel', '1'") == 2
    h5 = on5 + paralel + DU.ORTAK_5.replace("'--paralel', '1'", "'--paralel', str(PARALEL)")
    h5b = on5 + paralel + DU.ORTAK_5B.replace("'--paralel', '1'", "'--paralel', str(PARALEL)")
    test_imza = ("\n# K5: sahne/test (831) — liste imzası yerel K2 çıktısıyla aynı olmalı (görüntüye bakılmaz)\n"
                 "_t = pathlib.Path('/content/data/m3fd/sahne/test')\n"
                 "assert len(list((_t / 'images_rgb').glob('*.png'))) == 831, 'sahne/test 831 değil'\n"
                 "assert (_t / '.tamam').read_text().strip() == 'd77357a955ba2ac9e0997b152226ab7e601a17b9a90148711d103029d9b2e87f', "
                 "'sahne/test liste imzası yerelden farklı — DUR'\n"
                 "print('sahne/test: 831 kare, imza yerelle aynı')\n")
    hucreler = [("markdown", BASLIK), ("code", bas + h1), ("code", DU.ORTAK_2), ("code", DU.ORTAK_3),
                ("code", DU.ORTAK_4 + test_imza), ("code", VERI),
                ("code", h5), ("markdown", DU.ORTAK_5B_MD), ("code", h5b), ("code", DU.ORTAK_6)]
    cells = []
    for tur, kaynak in hucreler:
        c = {"cell_type": tur, "metadata": {}, "source": kaynak.strip("\n").splitlines(keepends=True)}
        if tur == "code":
            c.update({"execution_count": None, "outputs": []})
        cells.append(c)
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    yol = BURADA / "k5_l4.ipynb"
    yol.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    for tur, kaynak in hucreler:   # sözdizimi denetimi
        if tur == "code":
            compile(kaynak, "hucre", "exec")
    print(f"yazıldı: {yol} · BEKLENEN_PAKET {surum}")


if __name__ == "__main__":
    main()
