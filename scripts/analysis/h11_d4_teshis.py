# -*- coding: utf-8 -*-
"""H11 d4 (CFT) tavan (a) ve (f) teşhisi — CPU, karar dışı (deney-tahlilci 2026-12-09; tahlil-H11-d4 §2–3).
tahlil-H11-d2 yönteminin CFT uyarlaması (h11_d2_teshis.py ile aynı ölçütler, CFT girdi ölçeği ve katmanları).
Kullanım (baselines/cft içinden değil, WS kökünden):
  CUDA_VISIBLE_DEVICES="" env/.venv/Scripts/python.exe scripts/analysis/h11_d4_teshis.py <WS> results/analysis/h11_d4_teshis.json 60 20
Bölümler:
 (A) tavan (a) preds testi: Colab metrics koşumu ↔ yerel h11_*_ref, 18 hücre (CFT taban, Kol A, Kol B × s0–s2 × p30/p50).
 (A2) cihaz testi: aynı ağırlık + aynı senaryo, ilk N_CIHAZ val karesi CPU-FP32'de yeniden; skor farkı CPU↔GTX1650 ve CPU↔Colab(L4).
 (T1/T2/T5) bağımsız bayt / sızıntı / sınır basamağı denetimi, CFT girdi ölçeği (INTER_AREA, int()).
 (T6/T7/T3') aktivasyon: ilk katman (Focus) kayıp şerit |z|, sağlam satırlarda göreli öznitelik sapması (akış P3, füzyon P3/P5,
     neck çıkışları), yerleşik plasebo: düşMEYEN akışın füzyon-öncesi P3'ü üç dolguda bit-eşit mi.
"""
import sys, json, gzip
from pathlib import Path
import numpy as np
import cv2

WS = Path(sys.argv[1]).resolve()
CIKTI = WS / sys.argv[2] if not Path(sys.argv[2]).is_absolute() else Path(sys.argv[2])
N_AKT = int(sys.argv[3]) if len(sys.argv) > 3 else 60
N_CIHAZ = int(sys.argv[4]) if len(sys.argv) > 4 else 20
for _a, _t in (("int", int), ("float", float), ("bool", bool)):
    if not hasattr(np, _a):
        setattr(np, _a, _t)
sys.path.insert(0, str(WS / 'scripts'))
import bozulma as BZ
import rakip_degerlendir as RD
import torch
torch.set_num_threads(8)

VAL = WS / 'data/m3fd/sahne/val'
coco = json.loads((VAL / 'coco.json').read_text(encoding='utf-8'))
G = sorted(coco['images'], key=lambda g: g['id'])
Y = 16
J = json.loads((WS / 'results/analysis/h11_padding.json').read_text(encoding='utf-8'))
COLAB = {'cft': ['20261207-081613_cft_s0', '20261207-124014_cft_s1', '20261207-170535_cft_s2'],
         'kolA': ['20261207-220321_cft_ft20_md_s0', '20261208-000219_cft_ft20_md_s1', '20261208-020110_cft_ft20_md_s2'],
         'kolB': ['20261207-230312_cft_ft20_s0', '20261208-010208_cft_ft20_s1', '20261208-030047_cft_ft20_s2']}
sonuc = {}


def preds(run, s):
    with gzip.open(WS / 'runs' / run / 'degerlendirme' / f'preds_{s}.json.gz', 'rt', encoding='utf-8') as f:
        return json.load(f)['tespitler']


def anahtar(t):  # [img, cat, score, x, y, w, h] → yuvarlanmış konum anahtarı
    return (t[0], t[1], round(t[3]), round(t[4]), round(t[5]), round(t[6]))


def karsilastir(a, b):
    A = {anahtar(t): t[2] for t in a}
    B = {anahtar(t): t[2] for t in b}
    A25 = {k for k, v in A.items() if v > 0.25}
    B25 = {k for k, v in B.items() if v > 0.25}
    ort = set(A) & set(B)
    fark = np.array([abs(A[k] - B[k]) for k in ort]) if ort else np.zeros(1)
    return {'n_gt01': [sum(v > 0.1 for v in A.values()), sum(v > 0.1 for v in B.values())],
            'n_gt025': [len(A25), len(B25)],
            'ortak_gt025_oran': len(A25 & B25) / max(1, len(A25 | B25)),
            'ortak_maks_skor_farki': float(fark.max()), 'ortak_ort_skor_farki': float(fark.mean()), 'n_ortak': len(ort)}


# ---------------- (A) tavan (a) preds testi
sonuc['tavan_a'] = {}
for mod, runs in COLAB.items():
    for sd, cr in enumerate(runs):
        lr = J['modeller'][f'{mod}_s{sd}']['run_sifir']
        for q in ('p30', 'p50'):
            s = f'paket_kaybi_{q}'
            r = karsilastir(preds(cr, s), preds(lr, s))
            r['ref_fark'] = J['modeller'][f'{mod}_s{sd}']['ref_fark'][s]
            sonuc['tavan_a'][f'{mod}_s{sd}_{q}'] = r
            print('A', mod, sd, q, json.dumps(r), flush=True)


# ---------------- CFT uyarlayıcı (CPU)
def cft_yukle(run):
    import os
    eski = os.getcwd(); os.chdir(WS / 'baselines/cft')
    E = json.loads((WS / 'runs' / run / 'degerlendirme' / 'eval_ozet.json').read_text(encoding='utf-8'))
    w = WS / 'runs' / Path(E['agirlik'].replace(chr(92), '/')).parts[-4] / 'egitim' / 'weights' / Path(E['agirlik'].replace(chr(92), '/')).name
    U = RD.CftUyarlayici(str(WS / 'baselines/cft'), w, 'cpu')
    os.chdir(eski)
    return U, str(w)


# ---------------- (A2) cihaz testi: CPU-FP32 ↔ GTX1650 ↔ L4
sonuc['cihaz'] = {}
for mod, sd, q in (('cft', 2, 'p50'), ('kolA', 1, 'p50'), ('kolB', 2, 'p50')):
    s = f'paket_kaybi_{q}'
    lr = J['modeller'][f'{mod}_s{sd}']['run_sifir']
    U, w = cft_yukle(lr)
    alt = G[:N_CIHAZ]; ids = {g['id'] for g in alt}
    kayit = []
    for g in alt:
        rgb0 = cv2.imread(str(VAL / 'images_rgb' / g['file_name']), cv2.IMREAD_COLOR)
        ir0 = cv2.imread(str(VAL / 'images_ir' / g['file_name']), cv2.IMREAD_GRAYSCALE)
        h0, w0 = rgb0.shape[:2]
        rgb1, ir1 = U.boyutla(rgb0, ir0, 640)
        rgb2, ir2, _ = BZ.boz(rgb1, ir1, s, g['id'], 0)
        h1, w1 = rgb2.shape[:2]
        sekil = RD.val_sekli(h0, w0, 640, U.stride)
        x, _ = U.girdi(rgb2, ir2, sekil)
        det = U.ileri(x)
        det = det.detach().cpu().numpy().astype(np.float64) if len(det) else np.zeros((0, 6))
        dw, dh = (sekil[1] - w1) / 2, (sekil[0] - h1) / 2
        if len(det):
            det[:, [0, 2]] = ((det[:, [0, 2]] - dw) * (w0 / w1)).clip(0, w0)
            det[:, [1, 3]] = ((det[:, [1, 3]] - dh) * (h0 / h1)).clip(0, h0)
        for d in det:
            if d[4] >= RD.KAYIT_GUVEN:
                kutu = [float(d[0]), float(d[1]), float(d[2] - d[0]), float(d[3] - d[1])]
                kayit.append([int(g['id']), int(d[5]), round(float(d[4]), 4)] + [round(v, 1) for v in kutu])
    gtx = [t for t in preds(lr, s) if t[0] in ids]
    l4 = [t for t in preds(COLAB[mod][sd], s) if t[0] in ids]
    r = {'cpu_gtx': karsilastir(kayit, gtx), 'cpu_l4': karsilastir(kayit, l4), 'gtx_l4': karsilastir(gtx, l4), 'n_kare': len(alt)}
    sonuc['cihaz'][f'{mod}_s{sd}_{q}'] = r
    print('A2', mod, sd, q, json.dumps(r), flush=True)
    del U


# ---------------- (T1/T2/T5) CFT ölçeğinde bayt / sızıntı / basamak
def cft_boyutla(rgb, ir, imgsz=640):
    h0, w0 = rgb.shape[:2]
    r = imgsz / max(h0, w0)
    if r != 1:
        interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
        boy = (int(w0 * r), int(h0 * r))
        rgb, ir = cv2.resize(rgb, boy, interpolation=interp), cv2.resize(ir, boy, interpolation=interp)
    return rgb, ir


def kayip_bagimsiz(h, ana, gid):
    rng = BZ._rng(0, ana, gid)
    d = 'rgb' if rng.integers(0, 2) == 0 else 'ir'
    n = int(np.ceil(h / Y)); k = int(round(BZ.PARAM[ana]['p'] * n))
    return d, sorted(int(s) for s in rng.choice(n, size=k, replace=False))


def oku(g):
    return (cv2.imread(str(VAL / 'images_rgb' / g['file_name']), cv2.IMREAD_COLOR),
            cv2.imread(str(VAL / 'images_ir' / g['file_name']), cv2.IMREAD_GRAYSCALE))


sonuc['bayt'] = {}; sonuc['basamak'] = {}
for ana in ('paket_kaybi_p30', 'paket_kaybi_p50'):
    ih = {'disari_dokunma': 0, 'diger_modalite': 0, 'gri_deger': 0, 'satir_kaynak': 0, 'satir_ayni_konum_esit_oran': [], 'kare': 0,
          'sifir_deger': 0, 'h_dagilim': {}}
    bas = {f: [] for f in ('sifir', 'gri', 'satir')}; dogal = []
    for g in G:
        rgb0, ir0 = oku(g)
        rgb, ir = cft_boyutla(rgb0, ir0)
        h = rgb.shape[0]
        ih['h_dagilim'][h] = ih['h_dagilim'].get(h, 0) + 1
        d, kayip = kayip_bagimsiz(h, ana, g['id'])
        maske = np.zeros(h, bool)
        for s in kayip:
            maske[s * Y:min(h, (s + 1) * Y)] = True
        x0 = (rgb if d == 'rgb' else ir).astype(np.int16)
        o0 = ir if d == 'rgb' else rgb
        sag = np.where(~maske)[0]
        for f, s in (('sifir', ana), ('gri', ana + '_gri'), ('satir', ana + '_satir')):
            r2, i2, b = BZ.boz(rgb, ir, s, g['id'], 0)
            x = (r2 if d == 'rgb' else i2).astype(np.int16)
            o = i2 if d == 'rgb' else r2
            ih['disari_dokunma'] += int(not np.array_equal(x[~maske], x0[~maske]))
            ih['diger_modalite'] += int(not np.array_equal(o, o0))
            if f == 'sifir':
                ih['sifir_deger'] += int(not (x[maske] == 0).all())
            elif f == 'gri':
                ih['gri_deger'] += int(not (x[maske] == 128).all())
            else:
                bad = 0
                for r in np.where(maske)[0]:
                    ust = sag[sag < r]
                    k = int(ust[-1]) if len(ust) else int(sag[sag > r][0])
                    bad += int(not np.array_equal(x[r], x0[k]))
                ih['satir_kaynak'] += int(bad > 0)
                eq = [np.array_equal(x[r], x0[r]) for r in np.where(maske)[0]]
                ih['satir_ayni_konum_esit_oran'].append(float(np.mean(eq)) if eq else 0.0)
            for s_ in kayip:
                r0, r1 = s_ * Y, min(h, (s_ + 1) * Y)
                if r0 > 0 and not maske[r0 - 1]:
                    bas[f].append(float(np.abs(x[r0] - x[r0 - 1]).mean()))
                if r1 < h and not maske[r1]:
                    bas[f].append(float(np.abs(x[r1] - x[r1 - 1]).mean()))
        dogal.append(float(np.abs(np.diff(x0, axis=0)).mean()))
        ih['kare'] += 1
    ih['satir_ayni_konum_esit_oran'] = float(np.mean(ih['satir_ayni_konum_esit_oran']))
    ih['h_dagilim'] = {str(k): v for k, v in ih['h_dagilim'].items()}
    sonuc['bayt'][ana] = ih
    sonuc['basamak'][ana] = {f: float(np.mean(v)) for f, v in bas.items()}
    sonuc['basamak'][ana]['dogal_ardisik_satir'] = float(np.mean(dogal))
    print('T1', ana, ih, sonuc['basamak'][ana], flush=True)

# ---------------- (T6/T7/T3') aktivasyon
KATMAN = {'ilk_rgb': 0, 'ilk_ir': 5, 'P3_rgb': 4, 'P3_ir': 9, 'fuz_P3': 29, 'fuz_P5': 31, 'neck_P3': 39, 'neck_P5': 45}
ana = 'paket_kaybi_p50'
idx = np.linspace(0, len(G) - 1, N_AKT).astype(int)
sonuc['aktivasyon'] = {}
for ad in ('cft_s0', 'kolA_s0', 'kolB_s0'):
    U, w = cft_yukle(J['modeller'][ad]['run_sifir'])
    mm = U.model.model
    yakala = {}
    for k, i in KATMAN.items():
        mm[i].register_forward_hook(lambda m, inp, out, k=k: yakala.__setitem__(k, out.detach()[0].float().numpy().copy()))
    orn = []
    plasebo_maks = 0.0
    for j in idx:
        g = G[j]
        rgb0, ir0 = oku(g)
        h0, w0 = rgb0.shape[:2]
        rgb, ir = U.boyutla(rgb0, ir0, 640)
        h = rgb.shape[0]
        d, kayip = kayip_bagimsiz(h, ana, g['id'])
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
                U.model(x[0], x[1])
            F[f] = dict(yakala)
        diger = 'P3_ir' if d == 'rgb' else 'P3_rgb'
        for f in ('gri', 'satir'):
            plasebo_maks = max(plasebo_maks, float(np.abs(F[f][diger] - F['sifir'][diger]).max()))
        orn.append((d, maske, dh, F, sekil[0]))
    ilk_ist = {}
    for nm in ('ilk_rgb', 'ilk_ir'):
        A = np.concatenate([o[3]['temiz'][nm].reshape(o[3]['temiz'][nm].shape[0], -1) for o in orn], axis=1)
        ilk_ist[nm] = (A.mean(1, keepdims=True), A.std(1, keepdims=True) + 1e-6)

    def satir_sinif(maske, dh, Hf, Hin):
        st = Hin / Hf
        c = []
        for i in range(Hf):
            yy = int((i + 0.5) * st - dh)
            c.append(-1 if (yy < 0 or yy >= len(maske)) else int(maske[yy]))
        return np.array(c)

    ood = {f: [] for f in ('temiz', 'sifir', 'gri', 'satir')}
    akum = {f: {k: [0.0, 0.0, 0.0, 0.0] for k in KATMAN if not k.startswith('ilk')} for f in ('sifir', 'gri', 'satir')}
    for d, maske, dh, F, Hin in orn:
        nm = 'ilk_rgb' if d == 'rgb' else 'ilk_ir'
        for f in ood:
            a = F[f][nm]
            cl = satir_sinif(maske, dh, a.shape[1], Hin)
            mu, sd = ilk_ist[nm]
            z = np.abs((a.reshape(a.shape[0], -1) - mu) / sd).reshape(a.shape)
            if (cl == 1).any():
                ood[f].append(float(z[:, cl == 1, :].mean()))
        for f in akum:
            for k in akum[f]:
                if k in ('P3_rgb', 'P3_ir') and not k.endswith(d):
                    continue
                a0, af = F['temiz'][k], F[f][k]
                cl = satir_sinif(maske, dh, a0.shape[1], Hin)
                dif = ((af - a0) ** 2).sum(0); ref = (a0 ** 2).sum(0)
                for c_, j_ in ((0, 0), (1, 2)):
                    sel = cl == c_
                    akum[f][k][j_] += float(dif[sel, :].sum()); akum[f][k][j_ + 1] += float(ref[sel, :].sum())
    out = {'agirlik': w, 'n_kare': len(orn), 'ood_kayip_ilk_katman_|z|': {f: float(np.mean(v)) for f, v in ood.items()},
           'goreli_sapma_saglam': {f: {k: (float(np.sqrt(v[0] / v[1])) if v[1] else None) for k, v in akum[f].items()} for f in akum},
           'goreli_sapma_kayip': {f: {k: (float(np.sqrt(v[2] / v[3])) if v[3] else None) for k, v in akum[f].items()} for f in akum},
           'plasebo_dusmeyen_akis_P3_maks_fark': plasebo_maks}
    sonuc['aktivasyon'][ad] = out
    print('T6', ad, json.dumps(out, ensure_ascii=False), flush=True)
    del U

CIKTI.write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding='utf-8')
print('yazıldı', CIKTI)
