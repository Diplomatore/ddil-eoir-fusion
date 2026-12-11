# -*- coding: utf-8 -*-
"""(deney-tahlilci 2026-12-09; tahlil-H11-d2 §4) Kullanım: h11_cift_bootstrap.py <WS> h01 dual 0,1,2 <çıktı.json>
Karar dışı: H01|dual blok-bootstrap (10 sahne bloğu, 2000, rng 0), seed-havuzlu (aynı blok örneği üç seed'e) R̄ ve Δ̄ GA95."""
import sys, json
from pathlib import Path
import numpy as np
WS = Path(sys.argv[1])
for p in (WS, WS / 'scripts', WS / 'scripts/analiz', WS / 'variants/h11_padding'):
    sys.path.insert(0, str(p))
import h11_padding as H
import hata_kirilim as hk
from tur_tahlil import BlokAP
J = json.loads((WS / 'results/analysis/h11_padding.json').read_text(encoding='utf-8'))
coco_gt = hk.coco_yukle(WS / 'data/m3fd/sahne/val/coco.json')
img_ids = sorted(coco_gt.getImgIds())
bm = json.loads((WS / 'data/splits/m3fd_bolme_meta.json').read_text(encoding='utf-8'))['sahne']['val_bloklari_ilk_son_n']
bloklar = [[i for i in img_ids if int(a) <= i <= int(b)] for (a, b, n) in bm]
A, B = sys.argv[2], sys.argv[3]
seeds = [int(s) for s in sys.argv[4].split(',')]
BA = {}
for sd in seeds:
    for mod in (A, B):
        r = J['modeller'][f'{mod}_s{sd}']
        for f, sp in H.DOLGU_SEN.items():
            run = r['run_sifir' if f == 'sifir' else 'run_ek']
            for q, s in sp.items():
                E = hk.Eslesme(coco_gt, hk.preds_oku(WS / 'runs' / run / 'degerlendirme' / f'preds_{s}.json.gz'))
                BA[(sd, mod, s)] = BlokAP(E, bloklar)


def olc(bl):
    d = {f: [] for f in H.DOLGU_SEN}
    for sd in seeds:
        for f, sp in H.DOLGU_SEN.items():
            pa = (BA[(sd, A, sp['p30'])].ap(bl) + BA[(sd, A, sp['p50'])].ap(bl)) / 2
            pb = (BA[(sd, B, sp['p30'])].ap(bl) + BA[(sd, B, sp['p50'])].ap(bl)) / 2
            d[f].append(pa - pb)
    m = {f: float(np.mean(v)) for f, v in d.items()}
    o = {f'delta_{f}': m[f] for f in m}
    for f in ('gri', 'satir'):
        o[f'R_{f}'] = m[f] / m['sifir'] if abs(m['sifir']) > 1e-9 else float('nan')
    o['min_seed_delta_GS'] = float(min(min(d['gri']), min(d['satir'])))
    return o


nokta = olc(list(range(10)))
rng = np.random.default_rng(0)
orn = [olc(list(rng.choice(10, size=10, replace=True))) for _ in range(2000)]
out = {'cift': f'{A}|{B}', 'seedler': seeds, 'nokta': nokta, 'GA95': {}}
for k in nokta:
    D = np.array([x[k] for x in orn], float); D = D[np.isfinite(D)]
    out['GA95'][k] = [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))]
for f in ('gri', 'satir'):
    D = np.array([x[f'R_{f}'] for x in orn], float)
    out[f'P(R_{f}>=0.6)'] = float(np.nanmean(D >= 0.6)); out[f'P(R_{f}<0.3)'] = float(np.nanmean(D < 0.3))
KG = np.array([(x['R_gri'] >= 0.6 and x['R_satir'] >= 0.6 and x['delta_gri'] >= 2.15 and x['delta_satir'] >= 2.15) for x in orn])
CK = np.array([(x['R_gri'] < 0.3 and x['R_satir'] < 0.3) for x in orn])
out['P(KORUNDU_kosulu_R_Δ)'] = float(KG.mean()); out['P(ÇÖKTÜ)'] = float(CK.mean()); out['P(ARA)'] = float(1 - KG.mean() - CK.mean())
print(json.dumps(out, ensure_ascii=False, indent=1))
Path(sys.argv[5]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
