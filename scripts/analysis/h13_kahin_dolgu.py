# -*- coding: utf-8 -*-
"""H13 — kâhin kayıp maskesi füzyonu dolgudan bağımsız mı? (kart: hypotheses/H13.md). Yeniden eğitim YOK; ağırlıklar sabit.

İçe aktarılan (DEĞİŞTİRİLMEZ): `h09_gate_intervention` (Mudahale.piksel_maske / hucre_maske = H09 C4 / H09b K0 maske üreticisi,
egitim_ornegi, goruntu_oku), `h09b_decomposition` (concat_kanca_tak / concat_kanca_sok: model.model[21|22|23] `Concat` örnek
sarmalayıcısı; MudahaleB = birim testinde K0 eşdeğerlik referansı), `h11_padding` (DOLGU_SEN, kayip_seritleri, eslesme_bayrak,
coco_alt, agirlik_bul, kosum_bul, sha256, atomik_json), `variants/h11_padding/modeller.py` (model kaydı),
`variants/h02_spatial_gate/degerlendir.kayip_seritler`, `scripts/bozulma.py`, `scripts/rakip_degerlendir.py`.

Kollar (kart 'Değişen tek şey'; kanca = H09b'nin Concat 21–23 kancası, maske M_m = düşen modalitenin kayıp-şerit oranı ≥ 0.5
hücreleri, BOZULMA KAYDINDAN — ana senaryo adının RNG'si; girdi piksellerinden türetilmez):
  noop   kanca takılı, maske boş (M_m yalnız (c) denetimi için hesaplanır, uygulanmaz)
  K0     düşen modalite özniteliği M_m hücrelerinde × 0 (H09b H01-K0 ile aynı)
  KR     K0 + ayakta kalan modalite özniteliği aynı hücrelerde × 2
  Kp     düşen modalite özniteliği BÜTÜN hücrelerde × (1 − p̂), p̂ = o karede gerçekleşen kayıp-satır oranı (bozulma kaydı)
  K0kay  K0, şerit maskesi dikeyde dairesel s kaydırılmış (s ∈ {1..n_şerit−1}, karede sabit; RNG tohumu aşağıda)
Dolgular: sıfır / gri / önceki satır = paket_kaybi_p{30,50}[_gri|_satir]. Dual (dropout'suz taban): yalnız noop, K0.

Alt komutlar:
  birim        kanca birim testi (kart geçerlilik kapısı 1; eğitim görüntüleri, val'e bakılmaz) → {RUN_DIR}/birim_test.json
  degerlendir  --model h01|dual --seed k --kol <kol> → {RUN_DIR}/degerlendirme/ + metrics.json + h13_ayar.json (val; test YOK)
  ozet         Δ, R_KM^G/S, E_f, L_f, KR−K0, I_do, etiketler, alt notlar, kanca seçimi, H14 bayrağı, tavan (a)–(g),
               karar dışı blok-bootstrap → results/analysis/h13_kahin_dolgu.json
Kullanım: variants/h13_oracle_mask/README.md
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import h09_gate_intervention as H9      # noqa: E402  (değiştirilmez)
import h09b_decomposition as H9B       # noqa: E402  (değiştirilmez)
import h11_padding as H11             # noqa: E402  (değiştirilmez)
from modeller import MODELLER       # noqa: E402  (H11 model kaydı)

KART = "hypotheses/H13.md"
KATMANLAR = H9.KATMANLAR                       # (21, 22, 23)
KANAL_BEKLENEN = {21: 64, 22: 128, 23: 256}    # kart: P3/P4/P5 kanal 64/128/256 (modalite başına)
KOLLAR = ("noop", "K0", "KR", "Kp", "K0kay")
KAHIN_KOLLAR = ("K0", "KR", "Kp", "K0kay")
MODEL_KOLLARI = {"h01": KOLLAR, "dual": ("noop", "K0")}
DOLGU_SEN = H11.DOLGU_SEN                      # sifir/gri/satir → {p30, p50}
DOLGULAR = tuple(DOLGU_SEN)
SENARYOLAR = tuple(DOLGU_SEN[f][q] for f in DOLGULAR for q in ("p30", "p50"))
ANA = ("paket_kaybi_p30", "paket_kaybi_p50")
VAL_DIR = H11.VAL_DIR
KAY_ETIKET = "h13kay"

# sabit referanslar (kart üst tablosu)
H01_S0_SHA_ON = "0da73c93"
H09B_K0_S0 = "20261208-140003_h09b_h01_K0_s0"
H09B_NOOP_S0 = "20261208-135648_h09b_h01_noop_s0"
H11_S0 = {"h01": ("20261208-145450_h11_h01_ref_s0", "20261208-145928_h11_h01_s0")}
C_ORAN_KART = {"paket_kaybi_p50": {21: 0.446326, 22: 0.446326, 23: 0.678911},
               "paket_kaybi_p30": {21: 0.267, 22: 0.267, 23: 0.450}}

# kart eşikleri (AYNEN)
TAVAN_A, TAVAN_B, TAVAN_C = 0.01, 0.01, 0.001
TAVAN_D_TEMIZ, TAVAN_D_TUTMA, TAVAN_D_MUTLAK = 1.0, 0.95, 31.0
TAVAN_E, TAVAN_F_KP, MDE_PAKET = 6.0, 1e-6, 2.15
R_BAGIMSIZ, R_BAGLI, PAYDA_MIN, YAKIN = 0.6, 0.3, 1.0, 0.05
TABAN_D_S, UC_NOKTA, KR_USTUN, KP_SIFIR = 2.0, 1.0, 1.0, 1.0

simdi, sha256, atomik_json, kosum_bul = H11.simdi, H11.sha256, H11.atomik_json, H11.kosum_bul


# ------------------------------------------------------------------ maske kaydı (bozulma.py RNG'si)
def kare_kaydi(h1, senaryo, goruntu_id, bozulma_seed=0):
    """(ana, düşen, kayıp şeritler, şerit yüksekliği) — iki bağımsız yeniden üretim (H02 `kayip_seritler`, H11
    `kayip_seritleri`) eşit olmalı. Ek senaryoda ANA senaryonun kaydı kullanılır (kart uygulama notu)."""
    import bozulma as BZ
    from variants.h02_spatial_gate.degerlendir import kayip_seritler
    ana = BZ.EK_SENARYOLAR[senaryo][0] if senaryo in BZ.EK_SENARYOLAR else senaryo
    assert ana in ANA, f"H13 yalnız paket kaybı senaryoları: {senaryo}"
    dusen, kayip, serit = kayip_seritler(h1, ana, goruntu_id, bozulma_seed)
    ana2, d2, k2 = H11.kayip_seritleri(h1, senaryo, goruntu_id, bozulma_seed)
    assert (ana2, d2, list(k2)) == (ana, dusen, list(kayip)), (senaryo, goruntu_id)
    return ana, dusen, [int(s) for s in kayip], int(serit)


def kay_kaydirma(goruntu_id, bozulma_seed, n_serit):
    """K0-kay kaydırması s ∈ {1, …, n_şerit − 1}. Kart `random.Random(hash(görüntü_id, bozulma_seed, "h13kay"))`; Python
    `hash()` str için süreç başına tuzlu (PYTHONHASHSEED) olduğundan tohum = sha256("<id>|<seed>|h13kay") ilk 8 bayt
    (süreçler arası deterministik; anlam aynı)."""
    h = hashlib.sha256(f"{int(goruntu_id)}|{int(bozulma_seed)}|{KAY_ETIKET}".encode("ascii")).digest()
    return random.Random(int.from_bytes(h[:8], "big")).randint(1, n_serit - 1)


def kayip_satir_orani(h1, kayip, serit):
    return sum(min(h1, (s + 1) * serit) - s * serit for s in kayip) / float(h1)


# ------------------------------------------------------------------ müdahale
class MudahaleH13(H9.Mudahale):
    """Kare durumu + kol dönüşümü + (c)/(f) denetimleri. Maske üreticisi H9.Mudahale.hucre_maske (H09b K0 ile aynı)."""

    def __init__(self, kol, denetim=True):
        assert kol in KOLLAR, kol
        super().__init__("C0")
        self.kol = kol
        self.denetim = denetim
        self.kanal = {}
        self.son_f = {}
        self.kay = H9.Mudahale("C0")         # kaydırılmış maske (yalnız K0kay uygular; her kolda hesaplanmaz)
        self.hash = {}                       # (ana, dolgu) → {id: sha256 hex}
        self._h = None                       # karenin hasher'ı
        self.f = {"denetlenen": 0, "ihlal": 0, "ornek": []}
        self.kp = {"sapma_maks": 0.0, "phat": {}}
        self.kayd = {"ortusme": {}, "serit_farkli": 0, "piksel_farkli": 0, "hucre_farkli": {i: 0 for i in KATMANLAR},
                     "kaydirma_aralik_disi": 0, "kismi_serit_kare": 0}
        self.zorla_bos = False               # birim testi: p = 0 maskesi

    def kare_h13(self, senaryo, goruntu_id, h1, w1, bozulma_seed=0, bilgi=None):
        import bozulma as BZ
        ana, dusen, kayip, serit = kare_kaydi(h1, senaryo, goruntu_id, bozulma_seed)
        if bilgi is not None:
            assert bilgi.get("dusen_modalite") == dusen and bilgi.get("kayip_serit") == len(kayip), (senaryo, goruntu_id, bilgi)
        if self.zorla_bos:
            kayip = []
        dolgu = BZ.EK_SENARYOLAR[senaryo][1] if senaryo in BZ.EK_SENARYOLAR else "sifir"
        self.kare_ayarla(senaryo, goruntu_id, h1, w1, dusen, kayip, serit)
        self.kare.update({"ana": ana, "dolgu": dolgu, "phat": kayip_satir_orani(h1, kayip, serit)})
        n = int(math.ceil(h1 / serit))
        s = kay_kaydirma(goruntu_id, bozulma_seed, n)
        if not 1 <= s <= n - 1:
            self.kayd["kaydirma_aralik_disi"] += 1
        kk = sorted((k + s) % n for k in kayip)
        self.kare.update({"kay_s": s, "kay_kayip": kk, "n_serit": n,
                          "kay_ortusme": (len(set(kk) & set(kayip)) / len(kayip)) if kayip else None})
        self.kay.kare_ayarla(senaryo, goruntu_id, h1, w1, dusen, kk, serit)
        self._h = None

    def sekil_ayarla(self, sekil):
        self.sekil = sekil
        self.kay.sekil = sekil

    def _hash_basla(self):
        import numpy as np
        M, _, _ = self.piksel_maske()
        k = self.kare
        h = hashlib.sha256()
        h.update(f"{k['ana']}|{k['id']}|{k['dusen']}|{tuple(self.sekil)}|{k['h1']}|{k['w1']}".encode())
        h.update(np.packbits(M > 0).tobytes())
        self._h = h
        if self.kol == "K0kay":   # kare başına kaydırma denetimi (kart (f): şerit sayısı ve hücre oranı korunur)
            Mk, _, _ = self.kay.piksel_maske()
            self.kayd["serit_farkli"] += int(len(k["kay_kayip"]) != len(k["kayip"]))
            self.kayd["kismi_serit_kare"] += int(k["h1"] % k["serit"] != 0)   # kısmi son şerit: dairesel kaydırma piksel/hücre sayısını koruyamaz
            self.kayd["piksel_farkli"] += int(float(Mk.sum()) != float(M.sum()))
            if k["kay_ortusme"] is not None:
                self.kayd["ortusme"].setdefault(k["senaryo"], []).append(k["kay_ortusme"])

    def oznitelik(self, katman, f_rgb, f_ir):
        import torch
        s, d, kol = self.kare["senaryo"], self.kare["dusen"], self.kol
        self.kanal[katman] = (int(f_rgb.shape[1]), int(f_ir.shape[1]))
        B, _, H, W = f_rgb.shape
        if katman == KATMANLAR[0] or self._h is None:
            self._hash_basla()
        m = self.hucre_maske(H, W, f_rgb.device)                     # gerçek M_m
        self._h.update(f"|k{katman}|".encode()); self._h.update(m.cpu().numpy().tobytes())
        if katman == KATMANLAR[-1]:
            self.hash.setdefault((self.kare["ana"], self.kare["dolgu"]), {})[int(self.kare["id"])] = self._h.hexdigest()
        T = self.ist.setdefault((s, katman), {})
        T["kare"] = T.get("kare", 0) + 1
        T["hucre"] = T.get("hucre", 0) + int(B * H * W)
        T["maske_hucre"] = T.get("maske_hucre", 0) + int(m.sum()) * int(B)
        dus, kal = (f_rgb, f_ir) if d == "rgb" else (f_ir, f_rgb)
        dus2, kal2 = dus, kal
        mm = None
        if kol in ("K0", "KR", "K0kay"):
            mm = m if kol != "K0kay" else self.kay.hucre_maske(H, W, f_rgb.device)
            dus2 = dus * (~mm).to(dus.dtype)[None, None]             # maskeli hücre 0, diğerleri × 1 (bit-aynı)
            if kol == "KR":
                kal2 = kal * (1 + mm.to(kal.dtype))[None, None]      # maskeli hücre × 2 (2'nin kuvveti: tam), diğerleri × 1
            n_mm = int(mm.sum())
            T["degisen_hucre"] = T.get("degisen_hucre", 0) + n_mm * int(B)
            if kol == "K0kay":
                T["kay_ortusme_hucre"] = T.get("kay_ortusme_hucre", 0) + int((mm & m).sum()) * int(B)
                if n_mm != int(m.sum()):
                    self.kayd["hucre_farkli"][katman] += 1
        elif kol == "Kp":
            p = float(self.kare["phat"])
            c = torch.tensor(1.0 - p, dtype=dus.dtype, device=dus.device)
            dus2 = dus * c
            self.kp["sapma_maks"] = max(self.kp["sapma_maks"], abs(float(c) - (1.0 - p)))
            if katman == KATMANLAR[0]:
                self.kp["phat"].setdefault(s, []).append(p)
            T["degisen_hucre"] = T.get("degisen_hucre", 0) + (int(B * H * W) if p > 0 else 0)
            T["kp_olcek_top"] = T.get("kp_olcek_top", 0.0) + float(c)
        if self.denetim:
            ok = True
            if mm is not None:
                ok = (bool((dus2[:, :, mm] == 0).all()) and torch.equal(dus2[:, :, ~mm], dus[:, :, ~mm])
                      and (torch.equal(kal2[:, :, mm], kal[:, :, mm] * 2) and torch.equal(kal2[:, :, ~mm], kal[:, :, ~mm])
                           if kol == "KR" else kal2 is kal))
            elif kol == "Kp":
                ok = kal2 is kal and abs(float(c) - (1.0 - p)) <= TAVAN_F_KP
            else:
                ok = dus2 is dus and kal2 is kal
            self.f["denetlenen"] += 1
            if not ok:
                self.f["ihlal"] += 1
                if len(self.f["ornek"]) < 10:
                    self.f["ornek"].append(f"{s}/{self.kare['id']}/k{katman}/{kol}")
        g_rgb, g_ir = (dus2, kal2) if d == "rgb" else (kal2, dus2)
        if self.kayit:
            self.son_f[katman] = (f_rgb.detach().clone(), f_ir.detach().clone(), g_rgb.detach().clone(), g_ir.detach().clone())
        return g_rgb, g_ir

    # -- özetler
    def ist_ozet(self):
        out = {}
        for (s, i), T in sorted(self.ist.items(), key=lambda x: (str(x[0][0]), x[0][1])):
            n = max(1, T.get("hucre", 0))
            e = {"kare": T.get("kare", 0), "hucre": T.get("hucre", 0), "maske_hucre": T.get("maske_hucre", 0),
                 "maske_orani": T.get("maske_hucre", 0) / n, "degisen_hucre": T.get("degisen_hucre", 0),
                 "degisen_hucre_orani": T.get("degisen_hucre", 0) / n}
            if "kay_ortusme_hucre" in T:
                e["kay_ortusme_hucre_orani"] = T["kay_ortusme_hucre"] / max(1, T.get("degisen_hucre", 0))
            if "kp_olcek_top" in T:
                e["kp_olcek_ort"] = T["kp_olcek_top"] / max(1, T.get("kare", 0))
            out.setdefault(str(s), {})[str(i)] = e
        return out

    def hash_ozet(self):
        """(c): her ana senaryoda M_m karesi-karesine üç dolguda bayt-aynı mı."""
        out, esit, karsilastirilan = {}, True, 0
        for ana in ANA:
            D = {f: self.hash.get((ana, f)) for f in DOLGULAR}
            mevcut = {f: v for f, v in D.items() if v}
            ozetler = {f: hashlib.sha256("".join(f"{i}:{h};" for i, h in sorted(v.items())).encode()).hexdigest()
                       for f, v in mevcut.items()}
            out[ana] = {"dolgu_ozet_sha256": ozetler, "n": {f: len(v) for f, v in mevcut.items()}}
            if len(mevcut) >= 2:
                ref = next(iter(mevcut.values()))
                for f, v in mevcut.items():
                    karsilastirilan += len(v)
                    if v != ref:
                        esit = False
        return out, esit, karsilastirilan


# ------------------------------------------------------------------ yardımcılar
def model_anahtar(model, seed):
    k = f"{model}_s{seed}"
    assert k in MODELLER and MODELLER[k]["model"] == model, k
    return k


def agirlik_dogrula(model, seed, agirlik=None):
    M = MODELLER[model_anahtar(model, seed)]
    yol = Path(agirlik).resolve() if agirlik else H11.agirlik_bul(M["run"])[0]
    assert yol.exists(), f"ağırlık yok: {yol}"
    sha = sha256(yol)
    kayit = json.loads(H11.AGIRLIK_KAYIT.read_text(encoding="utf-8")) if H11.AGIRLIK_KAYIT.exists() else {}
    if not agirlik and M["run"] in kayit:
        assert kayit[M["run"]]["sha256"] == sha, f"ağırlık sha256 kayıtla uyuşmuyor ({M['run']}) — DUR"
    if not agirlik and model == "h01" and int(seed) == 0:
        assert sha.startswith(H01_S0_SHA_ON), f"H01 s0 sha256 {sha[:12]} ≠ kart {H01_S0_SHA_ON}…"
    return yol, sha, M


def _m(kok, run):
    if not run:
        return None
    p = Path(kok) / "runs" / run / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def h11_ref_kosumlari(kok, model, seed):
    """Tavan (a) referansı: H11'in AYNI model / dolgu / YEREL cihaz koşumları (sıfır: h11_<m>_ref, gri/satır: h11_<m>)."""
    if int(seed) == 0 and model in H11_S0:
        return H11_S0[model]
    d0 = kosum_bul(Path(kok), f"h11_{model}_ref", seed)
    d1 = kosum_bul(Path(kok), f"h11_{model}", seed)
    return (d0.name if d0 else None, d1.name if d1 else None)


def h09b_k0_kosumu(kok, seed):
    if int(seed) == 0:
        return H09B_K0_S0
    d = kosum_bul(Path(kok), "h09b_h01_K0", seed)
    return d.name if d else None


# ------------------------------------------------------------------ birim testi (kart geçerlilik kapısı 1)
def cmd_birim(a):
    import numpy as np
    import torch
    from bozulma import boz
    t0 = time.time()
    sec, kes = H9.egitim_ornegi(a.n, 12345)          # eğitim görüntüleri (val/test kesişimi boş; H09/H09b birim örneği)
    cihazlar = [a.cihaz] + (["cpu"] if a.cihaz != "cpu" else [])
    sonuc = {"ornek_kimlik": [int(g["id"]) for g in sec], "val_test_kesisim": kes, "cihazlar": cihazlar}
    kontrol = {}

    def liste(y):
        if isinstance(y, torch.Tensor):
            return [y]
        return [t for v in y for t in liste(v)] if isinstance(y, (list, tuple)) else []

    def hazirla(U, RD, g, s, cihaz):
        rgb0, ir0 = H9.goruntu_oku(H9.TRAIN_DIR, g)
        h0, w0 = rgb0.shape[:2]
        rgb1, ir1 = U.boyutla(rgb0, ir0, a.imgsz)
        r2, i2, bilgi = boz(rgb1, ir1, s, g["id"], 0)
        sekil = RD.val_sekli(h0, w0, a.imgsz, U.stride)
        x, _ = U.girdi(r2, i2, sekil)
        return x.to(cihaz), rgb1.shape[:2], sekil, bilgi

    def ekle(ad, deger):
        kontrol.setdefault(ad, []).append(bool(deger))

    for model, agirlik in (("h01", a.agirlik_h01), ("dual", a.agirlik_dual)):
        yol = Path(agirlik) if agirlik else H11.agirlik_bul(MODELLER[f"{model}_s0"]["run"])[0]
        U, ek, RD = H9.model_kur(yol, H9.EK_MODUL, a.cihaz)
        net = U.model
        sonuc[f"{model}_agirlik_sha256"] = sha256(yol)
        sonuc[f"{model}_kapi_yok"] = not H9B.kapi_var_mi(net, ek.UzamsalKapiConcat)
        sonuc[f"{model}_katman_tipleri"] = {str(i): type(net.model[i]).__name__ for i in KATMANLAR}
        cikti = {}
        kancalar = [net.model[i].register_forward_hook(lambda mod, inp, out, i=i: cikti.__setitem__(i, out.detach().clone()))
                    for i in KATMANLAR]

        def kos(x, mud=None):
            if mud is not None:
                tak = H9B.concat_kanca_tak(net, mud)
                assert tak == list(KATMANLAR), tak
            cikti.clear()
            with torch.no_grad():
                y = liste(net(x))
            O = dict(cikti)
            if mud is not None:
                H9B.concat_kanca_sok(net)
            return y, O

        # (1) noop ve p = 0 maskesi: bütün kollarda kancasızla bit-eşit (GPU + CPU)
        for cihaz in cihazlar:
            net.to(cihaz)
            for g in sec:
                for s in SENARYOLAR:
                    x, (h1, w1), sekil, bilgi = hazirla(U, RD, g, s, cihaz)
                    y0, _ = kos(x)
                    for kol, bos in [("noop", False)] + [(k, True) for k in MODEL_KOLLARI[model] if k != "noop"]:
                        mud = MudahaleH13(kol); mud.zorla_bos = bos
                        mud.kare_h13(s, g["id"], h1, w1, 0, bilgi); mud.sekil_ayarla(sekil)
                        y1, _ = kos(x, mud)
                        esit = len(y0) == len(y1) and all(torch.equal(p_, q_) for p_, q_ in zip(y0, y1))
                        ekle(f"{model}_{'noop' if kol == 'noop' else 'p0_' + kol}_bit_esit_{cihaz.split(':')[0]}", esit)
                        ekle(f"{model}_f_denetim_temiz", mud.f["ihlal"] == 0)
        net.to(a.cihaz)
        # (2) kol dönüşümleri yalnız tanımlı dilim × hücrede; kanal; maske hizası; maske üç dolguda aynı
        hashler = {}
        for g in sec:
            for s in SENARYOLAR:
                x, (h1, w1), sekil, bilgi = hazirla(U, RD, g, s, a.cihaz)
                _, O0 = kos(x)
                for kol in MODEL_KOLLARI[model]:
                    mud = MudahaleH13(kol); mud.kayit = True
                    mud.kare_h13(s, g["id"], h1, w1, 0, bilgi); mud.sekil_ayarla(sekil)
                    y1, O1 = kos(x, mud)
                    ekle(f"{model}_f_denetim_temiz", mud.f["ihlal"] == 0 and mud.f["denetlenen"] == len(KATMANLAR))
                    k = mud.kare
                    dus = k["dusen"]
                    hashler.setdefault((g["id"], k["ana"]), {})[k["dolgu"]] = mud.hash[(k["ana"], k["dolgu"])][int(g["id"])]
                    if kol == "noop":
                        M, _, _ = mud.piksel_maske()
                        kan = slice(0, 3) if dus == "rgb" else slice(3, 4)
                        px = x[0, kan].cpu().numpy()[:, M > 0]
                        if k["dolgu"] == "sifir":
                            ekle(f"{model}_maske_hizali_sifir", px.size > 0 and (px == 0).all())
                        elif k["dolgu"] == "gri":
                            ekle(f"{model}_maske_hizali_gri", px.size > 0 and np.allclose(px, 128 / 255.0))
                    for i in KATMANLAR:
                        c_rgb, c_ir = mud.kanal[i]
                        ekle(f"{model}_kanal_64_128_256", c_rgb == c_ir == KANAL_BEKLENEN[i])
                        d0, d1 = (slice(0, c_rgb), slice(c_rgb, c_rgb + c_ir)) if dus == "rgb" else \
                            (slice(c_rgb, c_rgb + c_ir), slice(0, c_rgb))
                        Hm, Wm = O0[i].shape[2], O0[i].shape[3]
                        m = mud.hucre_maske(Hm, Wm, O0[i].device)
                        A0, A1, K0_, K1 = O0[i][:, d0], O1[i][:, d0], O0[i][:, d1], O1[i][:, d1]
                        if kol == "noop":
                            ok = torch.equal(O1[i], O0[i])
                        elif kol in ("K0", "KR", "K0kay"):
                            mm = m if kol != "K0kay" else mud.kay.hucre_maske(Hm, Wm, O0[i].device)
                            ok = (int(mm.sum()) > 0 and bool((A1[:, :, mm] == 0).all()) and torch.equal(A1[:, :, ~mm], A0[:, :, ~mm]))
                            if kol == "KR":
                                ok = ok and torch.equal(K1[:, :, mm], K0_[:, :, mm] * 2) and torch.equal(K1[:, :, ~mm], K0_[:, :, ~mm])
                            else:
                                ok = ok and torch.equal(K1, K0_)
                            if kol == "K0kay":
                                ekle(f"{model}_kay_kaydirma_1_n-1", 1 <= k["kay_s"] <= k["n_serit"] - 1)
                                ekle(f"{model}_kay_serit_sayisi_ayni", len(k["kay_kayip"]) == len(k["kayip"]))
                                ekle(f"{model}_kay_deterministik", kay_kaydirma(g["id"], 0, k["n_serit"]) == k["kay_s"])
                                if i in (21, 22):
                                    ekle(f"{model}_kay_hucre_sayisi_ayni_k21_k22", int(mm.sum()) == int(m.sum()))
                                else:
                                    sonuc.setdefault(f"{model}_kay_k23_hucre_fark", []).append(int(mm.sum()) - int(m.sum()))
                                sonuc.setdefault(f"{model}_kay_ortusme", []).append(k["kay_ortusme"])
                        else:   # Kp
                            c = torch.tensor(1.0 - k["phat"], dtype=A0.dtype, device=A0.device)
                            ok = torch.equal(A1, A0 * c) and torch.equal(K1, K0_)
                            ekle(f"{model}_kp_olcek_1e-6", abs(float(c) - (1.0 - k["phat"])) <= TAVAN_F_KP)
                            tam_serit = (h1 % k["serit"] == 0) or (k["n_serit"] - 1) not in k["kayip"]
                            ekle(f"{model}_kp_phat_kayit", (not tam_serit)
                                 or abs(k["phat"] - bilgi["kayip_serit"] * k["serit"] / h1) < 1e-12)
                            ekle(f"{model}_kp_phat_0_1", 0.0 < k["phat"] < 1.0)
                        ekle(f"{model}_{kol}_yalniz_tanimli_dilim_hucre", ok)
                    # K0 ≡ H09b MudahaleB("K0") (sıfır dolgu; bit-eşit Concat çıktıları ve model çıktısı)
                    if kol == "K0" and model == "h01" and k["dolgu"] == "sifir":
                        dus2, kayip2, serit2 = k["dusen"], k["kayip"], k["serit"]
                        mb = H9B.MudahaleB("K0"); mb.kare_ayarla(s, g["id"], h1, w1, dus2, kayip2, serit2); mb.sekil = sekil
                        y2, O2 = kos(x, mb)
                        ekle("h01_K0_h09b_K0_bit_esit", all(torch.equal(O1[i], O2[i]) for i in KATMANLAR)
                             and len(y1) == len(y2) and all(torch.equal(p_, q_) for p_, q_ in zip(y1, y2)))
        for (gid, ana), D in hashler.items():
            ekle(f"{model}_maske_hash_uc_dolguda_ayni", len(D) == 3 and len(set(D.values())) == 1)
        sonuc[f"{model}_takilan_katmanlar"] = list(KATMANLAR)
        for kk in kancalar:
            kk.remove()
        sonuc[f"{model}_param"] = U.param
        del net, U
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    sonuc["kontroller"] = {k: {"gecti": all(v), "n": len(v)} for k, v in kontrol.items()}
    gecti = (all(all(v) for v in kontrol.values()) and all(sonuc[f"{m}_kapi_yok"] for m in ("h01", "dual"))
             and all(t == "Concat" for m in ("h01", "dual") for t in sonuc[f"{m}_katman_tipleri"].values())
             and "h01_K0_h09b_K0_bit_esit" in kontrol and any(k.endswith("_cpu") for k in kontrol))
    sonuc["kay_k23_not"] = ("stride-32 hücresi iki 16-satır şeridini kapsar; tek sayılı dairesel kaydırma şerit eşleşmesini değiştirir → "
                            "k23 maskeli hücre sayısı kare başına değişebilir (betimleyici, (f) bayrağına girmez; şerit/piksel/k21/k22 tam)")
    sonuc["gecti"] = bool(gecti)
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in sonuc.items() if k != "kontroller"}, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(sonuc["kontroller"], ensure_ascii=False, indent=1))
    if a.run_dir:
        rd = Path(a.run_dir)
        atomik_json(rd / "birim_test.json", sonuc)
        m = {"h13_ana": int(gecti), "birim_gecti": int(gecti), "h13_birim_kontrol_sayisi": len(kontrol),
             "h13_birim_kontrol_gecen": sum(1 for v in kontrol.values() if all(v)),
             "egitim_sure_sn": 0.0, "param_sayisi": sonuc["h01_param"],
             "cihaz": torch.cuda.get_device_name(0) if a.cihaz.startswith("cuda") else "cpu", "alt_grup": {}}
        atomik_json(rd / "metrics.json", m)
    if not gecti:
        raise SystemExit("H13 BİRİM TESTİ GEÇMEDİ → DUR, İNCELE (kart geçerlilik kapısı 1)")


# ------------------------------------------------------------------ değerlendirme
def cmd_degerlendir(a):
    import numpy as np
    t0 = time.time()
    model, seed, kol = a.model, int(a.seed), a.kol
    assert kol in MODEL_KOLLARI[model], f"{model}: yalnız {MODEL_KOLLARI[model]} (kart: dual yalnız noop ve K0)"
    run_dir = Path(a.run_dir).resolve(); run_dir.mkdir(parents=True, exist_ok=True)
    agirlik, sha, M = agirlik_dogrula(model, seed, a.agirlik)
    R = json.loads((WS / "runs" / M["run"] / "metrics.json").read_text(encoding="utf-8"))
    temiz = R.get("val_map50")
    senaryolar = tuple(a.senaryolar.split(",")) if a.senaryolar else SENARYOLAR
    val = Path(a.bolum_dir).resolve() == Path(VAL_DIR).resolve()
    import bozulma as BZ
    import rakip_degerlendir as RD
    mud = MudahaleH13(kol)
    durum = {"s": None, "h0": None, "w0": None, "h1": None, "d": None, "kayip": set(), "takilan": None}
    dusen_kayit, alt_map, mek = {}, {}, {}
    esleme = {"ihlal": 0, "denetlenen": 0, "ornek": []}
    tutarsiz = {"tp": 0}
    orij_kur, orij_boz, orij_sekil, orij_fp, orij_coco = RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir

    def uyarlayici_kur(*x, **kw):
        U = orij_kur(*x, **kw)
        ek = __import__("importlib").import_module(H9.EK_MODUL)
        assert not H9B.kapi_var_mi(U.model, ek.UzamsalKapiConcat), "H13: kapısız (Concat) ağırlık bekleniyordu"
        durum["takilan"] = H9B.concat_kanca_tak(U.model, mud)
        assert durum["takilan"] == list(KATMANLAR), durum["takilan"]
        print(f"[h13] {model} s{seed} kol {kol} · kanca {durum['takilan']}", flush=True)
        return U

    def boz(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
        r2, i2, bilgi = orij_boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)
        try:
            mud.kare_h13(senaryo, goruntu_id, rgb.shape[0], rgb.shape[1], bozulma_seed, bilgi)
        except AssertionError as e:
            esleme["ihlal"] += 1
            if len(esleme["ornek"]) < 10:
                esleme["ornek"].append(str(e))
            raise
        if senaryo in BZ.EK_SENARYOLAR:
            Hh = BZ.ek_esleme_denetle(rgb, ir, senaryo, goruntu_id, bozulma_seed)
            esleme["denetlenen"] += 1
            if Hh:
                esleme["ihlal"] += 1
                if len(esleme["ornek"]) < 10:
                    esleme["ornek"].append(Hh[0])
        k = mud.kare
        dusen_kayit.setdefault(senaryo, {})[int(goruntu_id)] = k["dusen"]
        durum.update({"s": senaryo, "h1": rgb.shape[0], "d": k["dusen"], "kayip": set(k["kayip"])})
        return r2, i2, bilgi

    def val_sekli(h0, w0, *x, **kw):
        sek = orij_sekil(h0, w0, *x, **kw)
        durum["h0"], durum["w0"] = h0, w0
        mud.sekil_ayarla(sek)
        return sek

    def fp_say(det, gt, *x, **kw):     # H11 mekanizma sayacı (yalnız gözlem; eşleme H11.eslesme_bayrak = fp_say ile aynı)
        r = orij_fp(det, gt, *x, **kw)
        gt_ok, d_sec, d_tp = H11.eslesme_bayrak(det, gt)
        if int(d_tp.sum()) != r[0]:
            tutarsiz["tp"] += 1
        olcek = durum["h1"] / durum["h0"]
        T = mek.setdefault((durum["s"], durum["d"]), {"gt_kayip": 0, "tp_kayip": 0, "gt_saglam": 0, "tp_saglam": 0,
                                                       "fp_kayip": 0, "fp_saglam": 0, "kare": 0})
        T["kare"] += 1
        for j in range(len(gt)):
            ky = "kayip" if int((gt[j, 2] + gt[j, 4]) / 2 * olcek // H11.SERIT) in durum["kayip"] else "saglam"
            T[f"gt_{ky}"] += 1
            T[f"tp_{ky}"] += int(gt_ok[j])
        for i in range(len(d_sec)):
            if not d_tp[i]:
                T["fp_kayip" if int((d_sec[i, 1] + d_sec[i, 3]) / 2 * olcek // H11.SERIT) in durum["kayip"] else "fp_saglam"] += 1
        return r

    def coco_degerlendir(coco_gt, sonuclar):
        r = orij_coco(coco_gt, sonuclar)
        s = durum["s"]
        D = dusen_kayit.get(s, {})
        alt_map[s] = {f"{d}_dustu": H11.coco_alt(coco_gt, sonuclar, {i for i, v in D.items() if v == d}) for d in ("rgb", "ir")}
        alt_map[s].update({f"n_{d}_dustu": sum(1 for v in D.values() if v == d) for d in ("rgb", "ir")})
        return r

    RD.uyarlayici_kur, RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir = uyarlayici_kur, boz, val_sekli, fp_say, coco_degerlendir
    eval_dir = run_dir / "degerlendirme"
    sys.argv = ["rakip_degerlendir.py", "--rakip", "yolov8_dual", "--repo", str(H9.REPO), "--agirlik", str(agirlik),
                "--bolum-dir", str(a.bolum_dir), "--imgsz", str(a.imgsz), "--senaryolar", ",".join(senaryolar),
                "--bozulma-seed", "0", "--cihaz", a.cihaz, "--cikti", str(eval_dir), "--ilerleme", str(run_dir / "progress.json")]
    print(f"[h13] {model}_s{seed} ({M['run']}) · kol {kol} · {len(senaryolar)} senaryo · ağırlık sha256 {sha[:12]}…", flush=True)
    RD.main()
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))
    S = E["senaryo"]
    m = {}
    for s in senaryolar:
        e = S[s]
        m[f"val_map50__{s}"] = e["map50"]
        m[f"val_map5095__{s}"] = e["map5095"]
        m[f"val_fppi__{s}"] = e["fppi"]
        m[f"val_duyarlilik_c25__{s}"] = e["duyarlilik_c25"]
        m[f"h13_n_tespit__{s}"] = e["n_tespit"]
        for c in ("People", "Car"):
            v = e["ap50_sinif"].get(c)
            if v is not None and math.isfinite(v):
                m[f"val_ap50_{c.lower()}__{s}"] = v
        if s in alt_map:
            for d in ("rgb", "ir"):
                m[f"val_map50__{s}__{d}_dustu"] = alt_map[s][f"{d}_dustu"]
                m[f"n__{s}__{d}_dustu"] = alt_map[s][f"n_{d}_dustu"]
        if temiz:
            m[f"val_tutma__{s}"] = e["map50"] / temiz
            m[f"h13_temiz_fark__{s}"] = e["map50"] - temiz
        top = {"gt_kayip": 0, "tp_kayip": 0, "gt_saglam": 0, "tp_saglam": 0, "fp_kayip": 0, "fp_saglam": 0}
        for d in ("rgb", "ir"):
            T = mek.get((s, d))
            if not T:
                continue
            for kk in top:
                top[kk] += T[kk]
            if T["gt_kayip"]:
                m[f"h13_duy_kayip__{s}__{d}_dustu"] = T["tp_kayip"] / T["gt_kayip"]
            if T["gt_saglam"]:
                m[f"h13_duy_saglam__{s}__{d}_dustu"] = T["tp_saglam"] / T["gt_saglam"]
        if top["gt_kayip"]:
            m[f"h13_duy_kayip__{s}"] = top["tp_kayip"] / top["gt_kayip"]
        if top["gt_saglam"]:
            m[f"h13_duy_saglam__{s}"] = top["tp_saglam"] / top["gt_saglam"]
        m[f"h13_fp_kayip_serit__{s}"] = top["fp_kayip"]
        m[f"h13_fp_saglam_serit__{s}"] = top["fp_saglam"]
    for f, sp in DOLGU_SEN.items():
        if all(f"val_map50__{x}" in m for x in sp.values()):
            m[f"h13_paket__{f}"] = (m[f"val_map50__{sp['p30']}"] + m[f"val_map50__{sp['p50']}"]) / 2
            m[f"h13_p30_eksi_p50__{f}"] = m[f"val_map50__{sp['p30']}"] - m[f"val_map50__{sp['p50']}"]
    for f in ("gri", "satir"):     # uç nokta kayması (K0'da E_f; noop'ta D_f)
        if f"h13_paket__{f}" in m and "h13_paket__sifir" in m:
            m[f"h13_dolgu_fark__{f}"] = m[f"h13_paket__{f}"] - m["h13_paket__sifir"]
            for q in ("p30", "p50"):
                m[f"h13_dolgu_fark_{q}__{f}"] = m[f"val_map50__{DOLGU_SEN[f][q]}"] - m[f"val_map50__{DOLGU_SEN['sifir'][q]}"]
    if "h13_paket__gri" in m:
        m["h13_ana"] = m["h13_paket__gri"]
    elif "h13_paket__sifir" in m:
        m["h13_ana"] = m["h13_paket__sifir"]
    # müdahale özeti, (c) maske, (f) denetim
    MO = mud.ist_ozet()
    for s, d in MO.items():
        for i, e in d.items():
            m[f"h13_maske_orani__{s}__k{i}"] = e["maske_orani"]
            m[f"h13_degisen_hucre_orani__{s}__k{i}"] = e["degisen_hucre_orani"]
    HO, hesit, hkars = mud.hash_ozet()
    m["h13_maske_hash_esit"] = int(hesit)
    m["h13_maske_hash_karsilastirilan"] = hkars
    m["h13_f_ihlal"] = mud.f["ihlal"]
    m["h13_f_denetlenen"] = mud.f["denetlenen"]
    if kol == "Kp":
        m["h13_kp_olcek_sapma_maks"] = mud.kp["sapma_maks"]
        for s, v in mud.kp["phat"].items():
            m[f"h13_kp_phat_ort__{s}"] = float(np.mean(v))
    if kol == "K0kay":
        kd = mud.kayd
        m["h13_kay_f_ihlal"] = kd["serit_farkli"] + kd["piksel_farkli"] + kd["hucre_farkli"][21] + kd["hucre_farkli"][22] + kd["kaydirma_aralik_disi"]
        m["h13_kay_k23_hucre_farkli_kare"] = kd["hucre_farkli"][23]
        m.update({"h13_kay_serit_farkli": kd["serit_farkli"], "h13_kay_piksel_farkli": kd["piksel_farkli"],
                  "h13_kay_hucre_farkli_k21": kd["hucre_farkli"][21], "h13_kay_hucre_farkli_k22": kd["hucre_farkli"][22],
                  "h13_kay_kaydirma_aralik_disi": kd["kaydirma_aralik_disi"], "h13_kay_kismi_serit_kare": kd["kismi_serit_kare"]})
        for s, v in kd["ortusme"].items():
            m[f"h13_kay_ortusme_ort__{s}"] = float(np.mean(v))
        for s, d in MO.items():
            for i, e in d.items():
                m[f"h13_kay_hucre_orani_fark__{s}__k{i}"] = e["degisen_hucre_orani"] - e["maske_orani"]
    # referanslar (yalnız val)
    ref = {}
    if val:
        # (c) M_m hücre oranı ↔ H09b H01-K0 (s0; maske modelden bağımsız) ± 0.001
        r9 = _m(WS, H09B_K0_S0)
        if r9:
            fk = []
            for s, d in MO.items():
                ana = BZ.EK_SENARYOLAR[s][0] if s in BZ.EK_SENARYOLAR else s
                for i, e in d.items():
                    kk = f"h09b_degisen_hucre_orani__{ana}__k{i}"
                    if kk in r9:
                        fk.append(abs(e["maske_orani"] - r9[kk]))
            m["h13_c_oran_fark_maks"] = max(fk) if fk else float("nan")
            m["h13_c_karsilastirilan"] = len(fk)
            ref["c"] = H09B_K0_S0
        # (a) noop ↔ H11 aynı model / dolgu / yerel cihaz
        if kol == "noop":
            r0, r1 = h11_ref_kosumlari(WS, model, seed)
            ref["a"] = {"sifir": r0, "ek": r1}
            m0, m1 = _m(WS, r0), _m(WS, r1)
            eksik, farklar = 0, []
            for s in senaryolar:
                kaynak = m0 if s in ANA else m1
                kk = f"val_map50__{s}"
                if kaynak is None or kk not in kaynak:
                    eksik += 1; continue
                m[f"h13_a_fark__{s}"] = m[kk] - kaynak[kk]
                farklar.append(abs(m[f"h13_a_fark__{s}"]))
            m["h13_a_ref_eksik"] = eksik
            if farklar:
                m["h13_a_fark_maks"] = max(farklar)
        # (b) H01 K0 sıfır ↔ H09b H01-K0 (s0 zorunlu; s1/s2 k4-h09-n3 koşumu varsa)
        if kol == "K0" and model == "h01":
            rb = h09b_k0_kosumu(WS, seed)
            ref["b"] = rb
            mb = _m(WS, rb)
            fb = [m[f"val_map50__{s}"] - mb[f"val_map50__{s}"] for s in ANA if mb and f"val_map50__{s}" in mb and f"val_map50__{s}" in m]
            for s, v in zip(ANA, fb):
                m[f"h13_b_fark__{s}"] = v
            m["h13_b_ref_eksik"] = 0 if len(fb) == len(ANA) else 1
            if fb:
                m["h13_b_fark_maks"] = max(abs(v) for v in fb)
        # (d) kâhin kollarında p50_f ↔ temiz
        if kol in KAHIN_KOLLAR and temiz:
            p50 = [m[f"val_map50__{DOLGU_SEN[f]['p50']}"] for f in DOLGULAR if f"val_map50__{DOLGU_SEN[f]['p50']}" in m]
            if p50:
                m["h13_d_temiz_fark_maks"] = max(p50) - temiz
                m["h13_d_tutma_maks"] = max(p50) / temiz
                if model == "h01" and seed == 0:
                    m["h13_d_p50_maks"] = max(p50)
        # (e) E_f (H01 K0)
        if kol == "K0" and model == "h01" and all(f"h13_dolgu_fark__{f}" in m for f in ("gri", "satir")):
            m["h13_E_maks"] = max(m["h13_dolgu_fark__gri"], m["h13_dolgu_fark__satir"])
    m.update({"h13_esleme_ihlal": esleme["ihlal"], "h13_esleme_denetlenen": esleme["denetlenen"], "h13_tp_tutarsiz": tutarsiz["tp"],
              "h13_seed": seed, "h13_kol": kol, "h13_model": model,
              "egitim_sure_sn": 0.0, "param_sayisi": E["param_sayisi"], "degerlendirme_sure_sn": E["degerlendirme_sure_sn"],
              "cihaz": E["cihaz"]})
    if temiz:
        m["h13_ref_temiz"] = temiz
    ana_s = S[senaryolar[0]]
    m["alt_grup"] = {f"ap50_{c}": v for c, v in ana_s["ap50_sinif"].items() if v is not None and math.isfinite(v)}
    m = {k: v for k, v in m.items() if not (isinstance(v, float) and not math.isfinite(v))}
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    kd = mud.kayd
    atomik_json(run_dir / "h13_ayar.json", {
        "kart": KART, "model": model, "seed": seed, "kol": kol, "ebeveyn_run": M["run"],
        "agirlik": str(agirlik), "agirlik_sha256": sha, "senaryolar": list(senaryolar), "bolum_dir": str(a.bolum_dir),
        "bozulma_surum": E.get("bozulma_surum"), "bozulma_ek_surum": E.get("bozulma_ek_surum"),
        "bozulma_sha256": sha256(WS / "scripts" / "bozulma.py"),
        "maske_uretici": "h09_gate_intervention.Mudahale.hucre_maske (H09b K0 ile aynı); kayıt = ana senaryonun bozulma RNG'si",
        "maske_esik": H9.MASKE_ESIK, "kanca": "h09b_decomposition.concat_kanca_tak (model.model[21|22|23] Concat)",
        "h01_kanal": {str(i): list(v) for i, v in mud.kanal.items()},
        "kol_tanimi": {"noop": "maske boş", "K0": "düşen × (1 − M_m)", "KR": "düşen × (1 − M_m); ayakta kalan × (1 + M_m) (= × 2)",
                       "Kp": "düşen × (1 − p̂) bütün hücreler; p̂ = Σ kayıp satır / h1 (bozulma kaydı)",
                       "K0kay": "K0, şerit kümesi (k + s) mod n_şerit; s = random.Random(sha256('<id>|<bozulma_seed>|h13kay')[:8]).randint(1, n−1)"},
        "mudahale_ozet": MO, "maske_hash": HO, "maske_hash_esit": hesit,
        "f_denetim": mud.f, "kp": {"sapma_maks": mud.kp["sapma_maks"],
                                   "phat_ozet": {s: {"ort": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                                                 for s, v in mud.kp["phat"].items()}},
        "kay": {"serit_farkli": kd["serit_farkli"], "piksel_farkli": kd["piksel_farkli"], "hucre_farkli_kare": kd["hucre_farkli"],
                "kismi_serit_kare": kd["kismi_serit_kare"],
                "kaydirma_aralik_disi": kd["kaydirma_aralik_disi"],
                "ortusme_ozet": {s: {"ort": float(np.mean(v)), "q10": float(np.percentile(v, 10)), "q50": float(np.median(v)),
                                     "q90": float(np.percentile(v, 90)), "n": len(v)} for s, v in kd["ortusme"].items()},
                "k23_not": "stride-32 hücresi iki şeridi kapsar; tek sayılı kaydırma şerit eşleşmesini değiştirir (betimleyici)"},
        "referanslar": ref, "mekanizma_ham": {f"{s}|{d}": v for (s, d), v in mek.items()}, "dusen_alt": alt_map, "esleme": esleme,
        "zaman": simdi(), "sure_sn": round(time.time() - t0, 1)})
    atomik_json(run_dir / "metrics.json", m)
    print(f"[h13] {model}_s{seed} {kol} metrics.json · " + " ".join(f"{s}={S[s]['map50']:.2f}" for s in senaryolar)
          + f" · f ihlal {mud.f['ihlal']}" + (f" · kay f ihlal {m.get('h13_kay_f_ihlal')} (şerit {mud.kayd['serit_farkli']}, piksel "
          f"{mud.kayd['piksel_farkli']}, k21 {mud.kayd['hucre_farkli'][21]}, k22 {mud.kayd['hucre_farkli'][22]}, kaydırma "
          f"{mud.kayd['kaydirma_aralik_disi']}; kısmi-şeritli kare {mud.kayd['kismi_serit_kare']})" if kol == "K0kay" else "")
          + f" · maske hash eşit {hesit} · eşleme ihlali {esleme['ihlal']}", flush=True)
    if esleme["ihlal"] or tutarsiz["tp"] or mud.f["ihlal"]:
        raise SystemExit("KIRMIZI BAYRAK (H13 (c)/(f)): eşleme / uygulama denetimi ihlali → DUR, İNCELE (metrics.json yazıldı)")


# ------------------------------------------------------------------ özet
def _ort(x):
    x = [v for v in x if v is not None]
    return float(sum(x) / len(x)) if x else None


def _std(x):
    x = [v for v in x if v is not None]
    if len(x) < 2:
        return None
    mu = sum(x) / len(x)
    return float(math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1)))


def etiket_hesapla(d0, df, R, seed_df, n):
    """Kart 'Karar kuralı' (birincil / ikincil aynı kural). d0 = Δ̄_K0(0), df = Δ̄_K0(f), R = R_KM^f, seed_df = seed Δ_K0(f)."""
    if d0 is None or df is None:
        return "VERİ YOK"
    if d0 <= PAYDA_MIN:
        return f"İNCELE (payda koruması: Δ̄_K0(0) = {d0:.3f} ≤ {PAYDA_MIN}; R hesaplanmaz)"
    tum_poz = all(v > 0 for v in seed_df)
    if R >= R_BAGIMSIZ and df >= MDE_PAKET and (n < 3 or tum_poz):
        e = "DOLGUDAN BAĞIMSIZ"
    elif R < R_BAGLI:
        e = "DOLGUYA BAĞLI"
    else:
        e = "ARA"
    return e + (f" — n = {n}, tanısal" if n < 3 else "")


def cmd_ozet(a):
    kok = Path(a.kok).resolve()
    seedler = [int(s) for s in a.seedler.split(",")]
    V, run, ayar, eksik = {}, {}, {}, []
    for model, kollar in MODEL_KOLLARI.items():
        for kol in kollar:
            for s in seedler:
                d = kosum_bul(kok, f"h13_{model}_{kol}", s)
                if d is None:
                    eksik.append(f"h13_{model}_{kol}_s{s}"); continue
                V[(model, kol, s)] = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                run[(model, kol, s)] = d.name
                p = d / "h13_ayar.json"
                ayar[(model, kol, s)] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def pk(model, kol, s, f, q=None):
        m = V.get((model, kol, s))
        if m is None:
            return None
        return m.get(f"h13_paket__{f}") if q is None else m.get(f"val_map50__{DOLGU_SEN[f][q]}")

    def delta(model, kol, s, f, q=None):
        a_, b_ = pk(model, kol, s, f, q), pk(model, "noop", s, f, q)
        return None if a_ is None or b_ is None else a_ - b_

    seed_basi, tamam = {}, {}
    for model, kollar in MODEL_KOLLARI.items():
        tam = [s for s in seedler if all((model, k, s) in V for k in kollar)]
        tamam[model] = tam
        for s in seedler:
            e = {"kosumlar": {k: run.get((model, k, s)) for k in kollar}}
            for q in (None, "p30", "p50"):
                an = "paket" if q is None else q
                e[an] = {k: {f: pk(model, k, s, f, q) for f in DOLGULAR} for k in kollar}
                e[f"delta_{an}"] = {k: {f: delta(model, k, s, f, q) for f in DOLGULAR} for k in kollar if k != "noop"}
                k0 = e[an]["K0"]
                e[f"E_{an}"] = {f: (None if k0[f] is None or k0["sifir"] is None else k0[f] - k0["sifir"]) for f in ("gri", "satir")}
                nn = e[an]["noop"]
                e[f"D_{an}"] = {f: (None if nn[f] is None or nn["sifir"] is None else nn[f] - nn["sifir"]) for f in ("gri", "satir")}
                if model == "h01":
                    dk = e[f"delta_{an}"]
                    e[f"L_{an}"] = {f: (None if dk["K0"][f] is None or dk["K0kay"][f] is None else dk["K0"][f] - dk["K0kay"][f]) for f in DOLGULAR}
                    e[f"KR_eksi_K0_{an}"] = {f: (None if dk["KR"][f] is None or dk["K0"][f] is None else dk["KR"][f] - dk["K0"][f]) for f in DOLGULAR}
            m_ = {k: V.get((model, k, s)) or {} for k in kollar}
            e["betim"] = {k: {sc: {"fppi": m_[k].get(f"val_fppi__{sc}"), "n_tespit": m_[k].get(f"h13_n_tespit__{sc}"),
                                   "people": m_[k].get(f"val_ap50_people__{sc}"), "car": m_[k].get(f"val_ap50_car__{sc}"),
                                   "rgb_dustu": m_[k].get(f"val_map50__{sc}__rgb_dustu"), "ir_dustu": m_[k].get(f"val_map50__{sc}__ir_dustu"),
                                   "duy_kayip": m_[k].get(f"h13_duy_kayip__{sc}"), "duy_saglam": m_[k].get(f"h13_duy_saglam__{sc}"),
                                   "fp_kayip_serit": m_[k].get(f"h13_fp_kayip_serit__{sc}")} for sc in SENARYOLAR} for k in kollar}
            if model == "h01" and (model, "K0kay", s) in ayar:
                e["kay_ortusme"] = (ayar[(model, "K0kay", s)].get("kay") or {}).get("ortusme_ozet")
            seed_basi[f"{model}_s{s}"] = e

    def ortalama(model, yol, f):
        vals = []
        for s in tamam[model]:
            x = seed_basi[f"{model}_s{s}"]
            for p in yol:
                x = x[p]
            vals.append(x[f])
        return _ort(vals), vals

    ozet, notlar = {"n": {m: len(t) for m, t in tamam.items()}, "seedler_tamam": tamam}, []
    n = len(tamam["h01"])
    if n:
        for an in ("paket", "p30", "p50"):
            o = {}
            for k in ("K0", "KR", "Kp", "K0kay"):
                o[f"delta_{k}"] = {f: ortalama("h01", (f"delta_{an}", k), f)[0] for f in DOLGULAR}
            o["delta_K0_std"] = {f: _std(ortalama("h01", (f"delta_{an}", "K0"), f)[1]) for f in DOLGULAR}
            o["E"] = {f: ortalama("h01", (f"E_{an}",), f)[0] for f in ("gri", "satir")}
            o["D_H01"] = {f: ortalama("h01", (f"D_{an}",), f)[0] for f in ("gri", "satir")}
            o["L"] = {f: ortalama("h01", (f"L_{an}",), f)[0] for f in DOLGULAR}
            o["KR_eksi_K0"] = {f: ortalama("h01", (f"KR_eksi_K0_{an}",), f)[0] for f in DOLGULAR}
            d0 = o["delta_K0"]["sifir"]
            o["R_KM"] = {f: (o["delta_K0"][f] / d0 if d0 is not None and d0 > PAYDA_MIN and o["delta_K0"][f] is not None else None)
                         for f in ("gri", "satir")}
            if tamam["dual"]:
                o["dual_delta_K0"] = {f: ortalama("dual", (f"delta_{an}", "K0"), f)[0] for f in DOLGULAR}
                ortak = [s for s in tamam["h01"] if s in tamam["dual"]]
                o["I_do"] = {f: _ort([seed_basi[f"h01_s{s}"][f"delta_{an}"]["K0"][f] - seed_basi[f"dual_s{s}"][f"delta_{an}"]["K0"][f]
                                      for s in ortak]) for f in DOLGULAR}
                o["I_do_seedler"] = ortak
            ozet[an] = o
        P = ozet["paket"]
        d0, dG, dS = P["delta_K0"]["sifir"], P["delta_K0"]["gri"], P["delta_K0"]["satir"]
        RG, RS = P["R_KM"]["gri"], P["R_KM"]["satir"]
        sd = lambda f: [seed_basi[f"h01_s{s}"]["delta_paket"]["K0"][f] for s in tamam["h01"]]   # noqa: E731
        et1 = etiket_hesapla(d0, dG, RG, sd("gri"), n)
        et2 = etiket_hesapla(d0, dS, RS, sd("satir"), n)
        EG, ES, DS = P["E"]["gri"], P["E"]["satir"], P["D_H01"]["satir"]
        alt = []
        if RS is not None and RS < R_BAGIMSIZ and abs(ES) <= UC_NOKTA and DS >= TABAN_D_S:
            alt.append("TABAN KAYMASI")
        if abs(EG) <= UC_NOKTA and abs(ES) <= UC_NOKTA:
            alt.append("UÇ NOKTA DEĞİŞMEZ")
        krG = [seed_basi[f"h01_s{s}"]["KR_eksi_K0_paket"]["gri"] for s in tamam["h01"]]
        kr_ustun = P["KR_eksi_K0"]["gri"] >= KR_USTUN and (n < 3 or all(v > 0 for v in krG))
        if kr_ustun:
            alt.append("KR ÜSTÜN")
        if abs(P["delta_Kp"]["sifir"]) < KP_SIFIR and abs(P["delta_Kp"]["gri"]) < KP_SIFIR:
            alt.append("Kp ≈ 0")
        for ad, v, esikler in (("R_KM^G", RG, (R_BAGIMSIZ, R_BAGLI)), ("R_KM^S", RS, (R_BAGIMSIZ, R_BAGLI)),
                               ("Δ̄_K0(G)", dG, (MDE_PAKET,)), ("Δ̄_K0(S)", dS, (MDE_PAKET,)), ("L̄_0", P["L"]["sifir"], (MDE_PAKET,))):
            for es in esikler:
                if v is not None and abs(v - es) < YAKIN:
                    notlar.append(f"{ad} = {v:.4f} eşiğe ({es}) < {YAKIN} uzak (yalnız not; eşik gevşetilmez)")
        ozet["etiket_birincil_gri"] = et1
        ozet["etiket_ikincil_satir"] = et2 + " (ikincil)" if not et2.startswith(("VERİ", "İNCELE")) else et2
        ozet["alt_notlar"] = alt
        ozet["kanca_secimi_H14"] = "KR" if kr_ustun else "K0"
    # ---- tavanlar (a)–(g)
    bay = {x: {} for x in "abcdefg"}
    for (model, kol, s), m in V.items():
        key = f"{model}_{kol}_s{s}"
        if kol == "noop":
            if m.get("h13_a_ref_eksik", 1) or m.get("h13_a_fark_maks") is None or m["h13_a_fark_maks"] > TAVAN_A:
                bay["a"][key] = {"fark_maks": m.get("h13_a_fark_maks"), "ref_eksik": m.get("h13_a_ref_eksik")}
        if kol == "K0" and model == "h01":
            if s == 0 and (m.get("h13_b_ref_eksik", 1) or m.get("h13_b_fark_maks") is None):
                bay["b"][key] = "s0 H09b K0 referansı yok"
            elif m.get("h13_b_fark_maks") is not None and m["h13_b_fark_maks"] > TAVAN_B:
                bay["b"][key] = m["h13_b_fark_maks"]
        if not m.get("h13_maske_hash_esit") or m.get("h13_c_oran_fark_maks") is None or m["h13_c_oran_fark_maks"] > TAVAN_C:
            bay["c"][key] = {"hash_esit": m.get("h13_maske_hash_esit"), "oran_fark_maks": m.get("h13_c_oran_fark_maks")}
        if kol in KAHIN_KOLLAR:
            t = m.get("h13_ref_temiz")
            for f in DOLGULAR:
                p50 = m.get(f"val_map50__{DOLGU_SEN[f]['p50']}")
                if p50 is None or not t:
                    continue
                if p50 > t - TAVAN_D_TEMIZ or p50 / t > TAVAN_D_TUTMA or (model == "h01" and s == 0 and p50 > TAVAN_D_MUTLAK):
                    bay["d"][f"{key}/{f}"] = {"p50": p50, "temiz": t}
        fi = m.get("h13_f_ihlal", 1) + m.get("h13_kay_f_ihlal", 0) + m.get("h13_esleme_ihlal", 0)
        if fi or (kol == "Kp" and m.get("h13_kp_olcek_sapma_maks", 1.0) > TAVAN_F_KP):
            bay["f"][key] = {"f_ihlal": m.get("h13_f_ihlal"), "kay_f_ihlal": m.get("h13_kay_f_ihlal"),
                             "kp_sapma": m.get("h13_kp_olcek_sapma_maks"), "esleme_ihlal": m.get("h13_esleme_ihlal")}
    if n:
        for f in ("gri", "satir"):
            if ozet["paket"]["E"][f] is not None and ozet["paket"]["E"][f] > TAVAN_E:
                bay["e"][f] = ozet["paket"]["E"][f]
        L0 = ozet["paket"]["L"]["sifir"]
        if L0 is not None and L0 < MDE_PAKET:
            bay["g"]["L0"] = L0
    kirmizi = [x for x, v in bay.items() if v]
    # ---- H14 açılma
    h14 = None
    if n:
        dG, dS = ozet["paket"]["delta_K0"]["gri"], ozet["paket"]["delta_K0"]["satir"]
        e1 = ozet["etiket_birincil_gri"]
        if kirmizi:
            h14 = "BEKLER (KIRMIZI BAYRAK: " + ",".join(kirmizi) + ")"
            for k in ("etiket_birincil_gri", "etiket_ikincil_satir"):
                ozet[f"{k}_kart"] = ozet[k]
                ozet[k] = "KIRMIZI BAYRAK — etiket yok, İNCELE: tavan " + ",".join(kirmizi)
        elif e1.startswith(("DOLGUDAN BAĞIMSIZ", "ARA")) and max(dG, dS) >= MDE_PAKET:
            h14 = "AÇILIR"
        elif e1.startswith("DOLGUYA BAĞLI"):
            h14 = "AÇILMAZ (DOLGUYA BAĞLI)"
        elif e1.startswith("İNCELE"):
            h14 = "BEKLER (İNCELE)"
        else:
            h14 = f"AÇILMAZ (max(Δ̄_K0(G), Δ̄_K0(S)) = {max(dG, dS):.3f} < {MDE_PAKET})"
        if n < 3:
            h14 += f" — n = {n}, tanısal"
    # ---- karar dışı blok-bootstrap + Özet şartı
    boot = blok_bootstrap(kok, run, tamam["h01"], a.bootstrap, a.rng) if (a.bootstrap and n) else {}
    sart = {}
    if n:
        for f in DOLGULAR:
            v = [seed_basi[f"h01_s{s}"]["delta_paket"]["K0"][f] for s in tamam["h01"]]
            sart[f"delta_K0_{f}"] = {"n": n, "ayni_yon_3_3": n >= 3 and (all(x > 0 for x in v) or all(x < 0 for x in v)),
                                     "GA95": (boot.get("GA95") or {}).get(f"delta_K0_{f}")}
            ga = sart[f"delta_K0_{f}"]["GA95"]
            sart[f"delta_K0_{f}"]["GA_0_disinda"] = None if not ga else (ga[0] > 0 or ga[1] < 0)
        for r in ("R_G", "R_S", "L_0"):
            ga = (boot.get("GA95") or {}).get(r)
            sart[r] = {"GA95": ga, "GA_0.3_disinda": None if not ga else (ga[0] > R_BAGLI or ga[1] < R_BAGLI),
                       "GA_0.6_disinda": None if not ga else (ga[0] > R_BAGIMSIZ or ga[1] < R_BAGIMSIZ)} if r != "L_0" else \
                {"GA95": ga, "GA_0_disinda": None if not ga else (ga[0] > 0 or ga[1] < 0)}
    cikti = {"kart": KART, "zaman": simdi(), "seedler": seedler, "eksik": eksik,
             "kosumlar": {f"{m}_{k}_s{s}": r for (m, k, s), r in sorted(run.items())},
             "seed_basi": seed_basi, "ozet": ozet, "tavan_bayraklari": bay, "kirmizi_bayrak": kirmizi, "H14": h14,
             "notlar": notlar, "ozet_sarti": sart, "blok_bootstrap_karar_disi": boot,
             "not": "Etiketler betikle (kart 'Karar kuralı', eşikler AYNEN); karar ve yorum deney-tahlilci'nindir. Kart bantları "
                    "kural değildir (queues/k4-h13.beklenti.json ön-kayıt kopyası). (f) K0-kay: şerit/piksel/k21/k22 tam eşitlik; "
                    "k23 hücre farkı betimleyici (h13_kay_k23_hucre_farkli_kare)."}
    atomik_json(Path(a.cikti), cikti)
    kisa = {k: ozet.get(k) for k in ("n", "etiket_birincil_gri", "etiket_ikincil_satir", "alt_notlar", "kanca_secimi_H14")}
    if n:
        kisa["paket"] = {k: ozet["paket"][k] for k in ("delta_K0", "R_KM", "E", "L", "KR_eksi_K0", "delta_Kp", "D_H01")}
        kisa["I_do"] = ozet["paket"].get("I_do")
    print(json.dumps({"ozet": kisa, "H14": h14, "kirmizi": kirmizi, "eksik": eksik, "notlar": notlar}, ensure_ascii=False, indent=1))
    print(f"yazıldı: {a.cikti}")


def blok_bootstrap(kok, run, seeds, n_boot, rng_seed):
    """Karar dışı; 10 sahne bloğu × n_boot (rng_seed), H09b/H11 tasarımı. Aynı blok örneği bütün seed'lere uygulanır;
    seed-ortalama Δ'lardan R_G, R_S, L_0. preds düzeyi mAP50 (hata_kirilim.Eslesme + tur_tahlil.BlokAP); seed gürültüsünü ölçmez."""
    import numpy as np
    import hata_kirilim as hk
    from tur_tahlil import BlokAP
    coco_gt = hk.coco_yukle(kok / "data/m3fd/sahne/val/coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    bm = json.loads((kok / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    bloklar = [[i for i in img_ids if int(ilk) <= i <= int(son)] for (ilk, son, _) in bm]
    BA = {}
    for s in seeds:
        for kol in ("noop", "K0", "K0kay"):
            for sc in SENARYOLAR:
                p = kok / "runs" / run[("h01", kol, s)] / "degerlendirme" / f"preds_{sc}.json.gz"
                BA[(s, kol, sc)] = BlokAP(hk.Eslesme(coco_gt, hk.preds_oku(p)), bloklar)

    def olc(bl):
        d = {f: [] for f in DOLGULAR}
        dk = []
        for s in seeds:
            pk = {(kol, f): (BA[(s, kol, DOLGU_SEN[f]["p30"])].ap(bl) + BA[(s, kol, DOLGU_SEN[f]["p50"])].ap(bl)) / 2
                  for kol in ("noop", "K0", "K0kay") for f in DOLGULAR}
            for f in DOLGULAR:
                d[f].append(pk[("K0", f)] - pk[("noop", f)])
            dk.append(pk[("K0", "sifir")] - pk[("K0kay", "sifir")])
        D = {f: float(np.mean(v)) for f, v in d.items()}
        r = {f"delta_K0_{f}": D[f] for f in DOLGULAR}
        r["R_G"] = D["gri"] / D["sifir"] if abs(D["sifir"]) > 1e-9 else float("nan")
        r["R_S"] = D["satir"] / D["sifir"] if abs(D["sifir"]) > 1e-9 else float("nan")
        r["L_0"] = float(np.mean(dk))
        return r
    nokta = olc(list(range(len(bloklar))))
    rng = np.random.default_rng(rng_seed)
    orn = [olc(list(rng.choice(len(bloklar), size=len(bloklar), replace=True))) for _ in range(n_boot)]
    GA = {}
    for k in nokta:
        D = np.array([x[k] for x in orn], float); D = D[np.isfinite(D)]
        GA[k] = [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))] if D.size else None
    return {"nokta": nokta, "GA95": GA, "seedler": seeds,
            "P(R_G>=0.6)": float(np.nanmean([x["R_G"] >= R_BAGIMSIZ for x in orn])),
            "P(R_G<0.3)": float(np.nanmean([x["R_G"] < R_BAGLI for x in orn])),
            "_aciklama": f"karar dışı; {len(bloklar)} sahne bloğu (data/splits/m3fd_bolme_meta.json), {n_boot} yeniden örnekleme, "
                         f"rng {rng_seed}; aynı blok örneği bütün seed'lere; preds düzeyi mAP50"}


def main():
    H11._utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)
    b = sp.add_parser("birim")
    b.add_argument("--agirlik-h01", default=None, help="vars. H01 s0 best.pt (kart ebeveyni)")
    b.add_argument("--agirlik-dual", default=None, help="vars. taban dual s0 best.pt")
    b.add_argument("--n", type=int, default=3, help="eğitim görüntüsü sayısı (H09b birim örneği: 3, tohum 12345)")
    b.add_argument("--cihaz", default="cuda:0"); b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--run-dir", default=None)
    d = sp.add_parser("degerlendir")
    d.add_argument("--model", required=True, choices=sorted(MODEL_KOLLARI))
    d.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    d.add_argument("--kol", required=True, choices=KOLLAR)
    d.add_argument("--senaryolar", default=None, help="(yalnız duman) virgüllü liste; vars. 6 senaryo (p30/p50 × 3 dolgu)")
    d.add_argument("--agirlik", default=None, help="(yalnız duman) ağırlık yolu")
    d.add_argument("--bolum-dir", default=str(VAL_DIR))
    d.add_argument("--cihaz", default="cuda:0"); d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--run-dir", required=True)
    o = sp.add_parser("ozet")
    o.add_argument("--kok", default=str(WS)); o.add_argument("--seedler", default="0,1,2")
    o.add_argument("--bootstrap", type=int, default=2000); o.add_argument("--rng", type=int, default=0)
    o.add_argument("--cikti", default=str(WS / "results" / "analysis" / "h13_kahin_dolgu.json"))
    a = ap.parse_args()
    {"birim": cmd_birim, "degerlendir": cmd_degerlendir, "ozet": cmd_ozet}[a.komut](a)


if __name__ == "__main__":
    main()
