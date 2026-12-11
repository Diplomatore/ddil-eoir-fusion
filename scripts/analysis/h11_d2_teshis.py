# -*- coding: utf-8 -*-
"""H11 d2 tavan (f) teşhisi — CPU, karar dışı (deney-tahlilci 2026-12-09; tahlil-H11-d2 §3).
Kullanım: env/.venv/Scripts/python.exe scripts/analysis/h11_d2_teshis.py <WS> results/analysis/h11_d2_teshis.json 60 (1) bağımsız bayt/sızıntı denetimi (YOLO ölçeği, 420 val, 4 ek senaryo),
(2) girdi düzeyi şerit sınırı basamağı, (3) aktivasyon: ilk konv. çıktısında kayıp şeritte dağılım-dışılık (temiz kanal
istatistiğine göre |z|), P3/füzyon katmanlarında SAĞLAM satırlardaki göreli öznitelik sapması (‖F_f − F_temiz‖ / ‖F_temiz‖)."""
import sys, json, gzip
from pathlib import Path
import numpy as np
import cv2

WS = Path(sys.argv[1])
CIKTI = Path(sys.argv[2])
N_AKT = int(sys.argv[3]) if len(sys.argv) > 3 else 60
sys.path.insert(0, str(WS / 'scripts'))
import bozulma as BZ
import rakip_degerlendir as RD
import torch
torch.set_num_threads(4)

VAL = WS / 'data/m3fd/sahne/val'
coco = json.loads((VAL / 'coco.json').read_text(encoding='utf-8'))
G = sorted(coco['images'], key=lambda g: g['id'])
Y = 16


def boyutla(rgb, ir, imgsz=640):
    h0, w0 = rgb.shape[:2]
    r = imgsz / max(h0, w0)
    if r != 1:
        boy = (min(int(np.ceil(w0 * r)), imgsz), min(int(np.ceil(h0 * r)), imgsz))
        rgb = cv2.resize(rgb, boy, interpolation=cv2.INTER_LINEAR)
        ir = cv2.resize(ir, boy, interpolation=cv2.INTER_LINEAR)
    return rgb, ir


def oku(g):
    rgb0 = cv2.imread(str(VAL / 'images_rgb' / g['file_name']), cv2.IMREAD_COLOR)
    ir0 = cv2.imread(str(VAL / 'images_ir' / g['file_name']), cv2.IMREAD_GRAYSCALE)
    return rgb0, ir0


def kayip_bagimsiz(h, ana, gid):
    rng = BZ._rng(0, ana, gid)
    d = 'rgb' if rng.integers(0, 2) == 0 else 'ir'
    n = int(np.ceil(h / Y)); k = int(round(BZ.PARAM[ana]['p'] * n))
    return d, sorted(int(s) for s in rng.choice(n, size=k, replace=False))


# ---------------- (1) bağımsız bayt + sızıntı denetimi, (2) sınır basamağı
sonuc = {'bayt': {}, 'basamak': {}}
for ana in ('paket_kaybi_p30', 'paket_kaybi_p50'):
    ihlal = {'disari_dokunma': 0, 'diger_modalite': 0, 'gri_deger': 0, 'satir_kaynak': 0, 'satir_ayni_konum_esit_oran': [],
             'kare': 0}
    bas = {f: [] for f in ('sifir', 'gri', 'satir')}
    dogal = []
    for g in G:
        rgb0, ir0 = oku(g)
        rgb, ir = boyutla(rgb0, ir0)
        h = rgb.shape[0]
        d, kayip = kayip_bagimsiz(h, ana, g['id'])
        maske = np.zeros(h, bool)
        for s in kayip:
            maske[s * Y:min(h, (s + 1) * Y)] = True
        x0 = (rgb if d == 'rgb' else ir).astype(np.int16)
        o0 = ir if d == 'rgb' else rgb
        sag = np.where(~maske)[0]
        cikti = {}
        for f, s in (('sifir', ana), ('gri', ana + '_gri'), ('satir', ana + '_satir')):
            r2, i2, b = BZ.boz(rgb, ir, s, g['id'], 0)
            x = (r2 if d == 'rgb' else i2).astype(np.int16)
            o = i2 if d == 'rgb' else r2
            cikti[f] = x
            if f != 'sifir':
                ihlal['disari_dokunma'] += int(not np.array_equal(x[~maske], x0[~maske]))
                ihlal['diger_modalite'] += int(not np.array_equal(o, o0))
                if f == 'gri':
                    ihlal['gri_deger'] += int(not (x[maske] == 128).all())
                else:
                    bad = 0
                    for r in np.where(maske)[0]:
                        ust = sag[sag < r]
                        k = int(ust[-1]) if len(ust) else int(sag[sag > r][0])
                        bad += int(not np.array_equal(x[r], x0[k]))
                    ihlal['satir_kaynak'] += int(bad > 0)
                    # sızıntı göstergesi: kayıp satırın ÖZGÜN içeriğine birebir eşit olan satır oranı
                    eq = [np.array_equal(x[r], x0[r]) for r in np.where(maske)[0]]
                    ihlal['satir_ayni_konum_esit_oran'].append(float(np.mean(eq)) if eq else 0.0)
            # sınır basamağı: kayıp bloğun üst ve alt sınırında |satır farkı| (ortalama, piksel)
            for s_ in kayip:
                r0, r1 = s_ * Y, min(h, (s_ + 1) * Y)
                if r0 > 0 and not maske[r0 - 1]:
                    bas[f].append(float(np.abs(x[r0] - x[r0 - 1]).mean()))
                if r1 < h and not maske[r1]:
                    bas[f].append(float(np.abs(x[r1] - x[r1 - 1]).mean()))
        # doğal: temiz görüntüde ardışık satır farkı
        dd = np.abs(np.diff(x0, axis=0)).mean(axis=tuple(range(1, x0.ndim)))
        dogal.append(float(dd.mean()))
        ihlal['kare'] += 1
    ihlal['satir_ayni_konum_esit_oran'] = float(np.mean(ihlal['satir_ayni_konum_esit_oran']))
    sonuc['bayt'][ana] = ihlal
    sonuc['basamak'][ana] = {f: float(np.mean(v)) for f, v in bas.items()}
    sonuc['basamak'][ana]['dogal_ardisik_satir'] = float(np.mean(dogal))
    print(ana, ihlal, sonuc['basamak'][ana], flush=True)

# ---------------- (3) aktivasyon
MOD = {'dual_s0': ('20261206-145017_yolov8_dual_s0', 'dual'), 'h01_s0': ('20261207-044840_yolov8_dual_md_s0', 'dual'),
       'h05_s0': ('20261208-100019_yolov8_dual_md_dilim_s0', 'dual'), 'rgb_s0': ('20261206-133058_yolov8_rgb_s0', 'rgb'),
       'ir_s0': ('20261206-141059_yolov8_ir_s0', 'ir')}
ana = 'paket_kaybi_p50'
idx = np.linspace(0, len(G) - 1, N_AKT).astype(int)
sonuc['aktivasyon'] = {}
for ad, (run, kol) in MOD.items():
    E = json.loads((WS / 'runs' / run / 'degerlendirme' / 'eval_ozet.json').read_text(encoding='utf-8'))
    w = WS / 'runs' / run / 'egitim' / 'weights' / Path(E['agirlik'].replace(chr(92), '/')).name
    U = RD.RgbtUyarlayici(str(WS / 'baselines/yolov11rgbt'), w, 'cpu', kol)
    mm = U.model.model
    if kol == 'dual':
        katman = {'ilk_rgb': 2, 'ilk_ir': 12, 'P3_rgb': 6, 'P3_ir': 16, 'neck_P3': 30, 'neck_P5': 36}
    else:
        n = len(mm)
        katman = {'ilk': 0, 'P3': 4, 'neck_P3': 15, 'neck_P5': 21}
    yakala = {}
    for k, i in katman.items():
        mm[i].register_forward_hook(lambda m, inp, out, k=k: yakala.__setitem__(k, out.detach()[0].float().numpy()))

    # temiz kanal istatistiği (ilk katman) — ilk 20 örnekten
    T = {}
    kayit = {'ood_kayip': {f: [] for f in ('temiz', 'sifir', 'gri', 'satir')},
             'sapma_saglam': {f: {} for f in ('sifir', 'gri', 'satir')},
             'sapma_kayip': {f: {} for f in ('sifir', 'gri', 'satir')}}
    akum = {f: {k: [0.0, 0.0, 0.0, 0.0] for k in katman} for f in ('sifir', 'gri', 'satir')}  # saglam_num, saglam_den, kayip_num, kayip_den
    ilk_ist = {}
    orn = []
    for j in idx:
        g = G[j]
        rgb0, ir0 = oku(g)
        h0, w0 = rgb0.shape[:2]
        rgb, ir = boyutla(rgb0, ir0)
        h = rgb.shape[0]
        d, kayip = kayip_bagimsiz(h, ana, g['id'])
        if kol != 'dual' and d != kol:
            continue
        sekil = RD.val_sekli(h0, w0, 640, U.stride)
        dh = (sekil[0] - h) / 2
        maske = np.zeros(h, bool)
        for s in kayip:
            maske[s * Y:min(h, (s + 1) * Y)] = True
        F = {}
        for f, s in (('temiz', 'temiz'), ('sifir', ana), ('gri', ana + '_gri'), ('satir', ana + '_satir')):
            r2, i2, _ = BZ.boz(rgb, ir, s, g['id'], 0)
            x, _ = U.girdi(r2, i2, sekil)
            with torch.no_grad():
                U.model(x)
            F[f] = dict(yakala)
        orn.append((d, maske, dh, F, sekil[0]))
    # ilk katman temiz istatistiği (düşen modalitenin akışı)
    def ilk_ad(d):
        return 'ilk' if kol != 'dual' else ('ilk_rgb' if d == 'rgb' else 'ilk_ir')
    for nm in ([k for k in katman if k.startswith('ilk')]):
        A = np.concatenate([o[3]['temiz'][nm].reshape(o[3]['temiz'][nm].shape[0], -1) for o in orn], axis=1)
        ilk_ist[nm] = (A.mean(1, keepdims=True), A.std(1, keepdims=True) + 1e-6)

    def satir_sinif(maske, dh, Hf, Hin):
        st = Hin / Hf
        c = []
        for i in range(Hf):
            yy = int((i + 0.5) * st - dh)
            c.append(-1 if (yy < 0 or yy >= len(maske)) else int(maske[yy]))
        return np.array(c)

    for d, maske, dh, F, Hin in orn:
        for f in ('temiz', 'sifir', 'gri', 'satir'):
            nm = ilk_ad(d)
            a = F[f][nm]
            cl = satir_sinif(maske, dh, a.shape[1], Hin)
            mu, sd = ilk_ist[nm]
            z = np.abs((a.reshape(a.shape[0], -1) - mu) / sd).reshape(a.shape)
            if (cl == 1).any():
                kayit['ood_kayip'][f].append(float(z[:, cl == 1, :].mean()))
        for f in ('sifir', 'gri', 'satir'):
            for k in katman:
                if k.startswith('ilk'):
                    continue
                if kol == 'dual' and k in ('P3_rgb', 'P3_ir') and not k.endswith(d):
                    continue  # düşmeyen akış değişmez
                a0, af = F['temiz'][k], F[f][k]
                cl = satir_sinif(maske, dh, a0.shape[1], Hin)
                dif = ((af - a0) ** 2).sum(0)
                ref = (a0 ** 2).sum(0)
                for c_, j_ in ((0, 0), (1, 2)):
                    sel = cl == c_
                    akum[f][k][j_] += float(dif[sel, :].sum())
                    akum[f][k][j_ + 1] += float(ref[sel, :].sum())
    out = {'n_kare': len(orn), 'ood_kayip_ilk_katman_|z|': {f: float(np.mean(v)) for f, v in kayit['ood_kayip'].items()},
           'goreli_sapma_saglam': {f: {k: (np.sqrt(v[0] / v[1]) if v[1] else None) for k, v in akum[f].items() if not k.startswith('ilk')} for f in akum},
           'goreli_sapma_kayip': {f: {k: (np.sqrt(v[2] / v[3]) if v[3] else None) for k, v in akum[f].items() if not k.startswith('ilk')} for f in akum}}
    sonuc['aktivasyon'][ad] = out
    print(ad, json.dumps(out, ensure_ascii=False), flush=True)

CIKTI.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding='utf-8')
print('yazıldı', CIKTI)
