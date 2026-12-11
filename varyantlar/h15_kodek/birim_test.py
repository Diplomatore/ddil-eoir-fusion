# -*- coding: utf-8 -*-
"""H15 birim testi (CPU, model yok, val'e bakılmaz: sentetik görüntüler + bozulma.py'nin kendi öz-testi).

  1  FFmpeg ikilisi sha256 = kayıt (env/ffmpeg.json)
  2  kodlayıcı: dilim sayısı = ⌈H/16⌉, first_mb = (W/16)·s, bütün dilimler IDR (tip 5), IR akışı 4:0:0 (chroma_format_idc 0), High profil
  3  kayıpsız çözüm: 1 kare, gizleme satırı yok, iki çalıştırma bit-eşit; IR gray çıktısı = yuvj420p çıktısının Y düzlemi
  4  dilim düşürme: SPS/PPS/SEI korunur; alınan akıştan türetilen harita = düşürülen küme; ilk dilim düşse de 1 kare
  5  gizleme gerçekten çalışıyor: stderr 'concealing N DC, N AC, N MV errors in I frame', N = kayıp MB sayısı
  6  deblok kapalıyken (-skip_loop_filter all) kayıp satırlar dışı kodek-temizle bit-eşit (sızıntı yok, fark yalnız döngü-içi deblok)
  7  Kol Z: birleşik akış N kare; düşmeyen karelerde çıktı kodek-temizle bit-eşit; favor_inter ile kayıp MB'ler önceki kareye eşit
  8  geriye uyum: kodek_kur() SONRASI bozulma.boz / RD.boz, 9 ana + 6 ek senaryoda (H14 zaman dahil, sentetik komşu) ÖNCEKİYLE
     bayt-aynı; EK_SENARYOLAR'ın eski anahtarları/değerleri değişmedi; bozulma.py / rakip_degerlendir.py dosya sha256'ları değişmedi
  9  KodekKaynak: girdi sha uyuşmazlığı → SystemExit; düşmeyen modalite = kodek-temiz; kS kayıp şerit 0, dışı kodek-temiz
 10  karar kuralları: etiket_h11 / etiket_kahin / yakinlik (kart eşikleri), q_cozum
 11  bozulma.py --oztest (alt süreç) rc 0
Kullanım: env/.venv/Scripts/python.exe varyantlar/h15_kodek/birim_test.py
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analiz"), str(WS / "varyantlar" / "h11_dolgu")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np  # noqa: E402
import h15_kodek as K  # noqa: E402

SONUC = []


def kontrol(ad, ok, ayrinti=""):
    SONUC.append((ad, bool(ok), ayrinti))
    print(f"  [{'OK ' if ok else 'HATA'}] {ad}" + (f" — {ayrinti}" if ayrinti else ""), flush=True)


def sentetik(h, w, tohum):
    import cv2
    r = np.random.default_rng(tohum)
    yy, xx = np.mgrid[0:h, 0:w]
    taban = (np.sin(xx / 7.0) * 60 + np.cos(yy / 5.0) * 50 + 128)
    rgb = np.stack([taban, np.roll(taban, 9, 1), np.roll(taban, 17, 0)], -1)
    rgb = np.clip(rgb + r.normal(0, 6, rgb.shape), 0, 255).astype(np.uint8)
    ir = np.clip(taban * 0.8 + 30 + r.normal(0, 4, taban.shape), 0, 255).astype(np.uint8)
    ir[: h // 3] = 40   # düz gökyüzü benzeri bölge
    return np.ascontiguousarray(rgb), np.ascontiguousarray(ir)


def main():
    K._utf8()
    print("H15 birim testi")
    # 1
    kay = json.loads((WS / "env" / "ffmpeg.json").read_text(encoding="utf-8")) if (WS / "env" / "ffmpeg.json").exists() else {}
    s = K.ffmpeg_dogrula()
    kontrol("1 ffmpeg sha256 = kayıt", s == K.FFMPEG_SHA and kay.get("ffmpeg_sha256") == s, s[:16])
    h, w = 96, 640   # kart: slice-max-mbs=40 ⇔ 640 piksel genişlik (bir dilim = bir MB satırı)
    mbw, mbh = w // 16, h // 16
    rgb, ir = sentetik(h, w, 1)
    akis, temiz = {}, {}
    for m, x in (("rgb", rgb), ("ir", ir)):
        bs, _ = K.kodla(x, m)
        akis[m] = bs
        nal = K.nal_ayristir(bs)
        dl = K.dilimler(nal)
        sps = [e for e in nal if e["tip"] == 7]
        ok = len(dl) == mbh and [e["first_mb"] for e in dl] == [mbw * i for i in range(mbh)] and all(e["tip"] == 5 for e in dl)
        ok &= sps and sps[0]["profile_idc"] == 100 and sps[0]["chroma_format_idc"] == (1 if m == "rgb" else 0)
        kontrol(f"2 kodlayıcı {m}: {len(dl)} dilim, first_mb, IDR, profil/kroma", ok,
                f"first_mb {[e['first_mb'] for e in dl]}, cfi {sps[0].get('chroma_format_idc') if sps else None}")
        k1, giz1, _, _ = K.coz(bs, m, h, w)
        k2, _, _, _ = K.coz(bs, m, h, w)
        temiz[m] = k1[0]
        kontrol(f"3 kayıpsız çözüm {m}: 1 kare, gizleme yok, iki çalıştırma bit-eşit",
                len(k1) == 1 and not giz1 and np.array_equal(k1[0], k2[0]))
        if m == "ir":
            cmd = ["-hide_banner", "-nostdin", "-threads", "1", "-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "yuvj420p", "-"]
            rc, out, _ = K._kos(cmd, bs)
            yj = np.frombuffer(out, np.uint8)[: h * w].reshape(h, w)
            kontrol("3b IR gray çıktısı = yuvj420p Y düzlemi (aralık dönüşümü yok)", np.array_equal(yj, k1[0]))
            psnr = 10 * np.log10(255 ** 2 / max(1e-9, float(np.mean((k1[0].astype(float) - ir) ** 2))))
            kontrol("3c IR kodek-temiz PSNR > 32 dB", psnr > 32, f"{psnr:.1f} dB")
        else:
            y0 = K.bgr_i420(rgb)[:h].astype(float)
            psnr = 10 * np.log10(255 ** 2 / max(1e-9, float(np.mean((k1[0][:h].astype(float) - y0) ** 2))))
            bgr = K.goruntuye(k1[0], "rgb", h, w)
            mae = float(np.abs(bgr.astype(int) - rgb.astype(int)).mean())
            kontrol("3c RGB kodek-temiz PSNR_Y > 32 dB, BGR sırası korunmuş (MAE küçük)", psnr > 32 and mae < 8, f"{psnr:.1f} dB, MAE {mae:.2f}")
    # 4–6
    for m in ("rgb", "ir"):
        for kayip in ([0, 2], [1, 3, 4], [5]):
            bs = akis[m]
            nal = K.nal_ayristir(bs)
            alinan, db, dfm = K.dilim_dusur(bs, nal, kayip, mbw)
            tipler = sorted(set(e["tip"] for e in K.nal_ayristir(alinan)))
            harita = K.alinan_harita(alinan, mbh, mbw)
            kontrol(f"4 düşürme {m} {kayip}: SPS/PPS korunur, harita = küme", 7 in tipler and 8 in tipler and harita == kayip
                    and sorted(f // mbw for f in dfm) == kayip, f"tipler {tipler}, harita {harita}")
            kk, giz, err, _ = K.coz(alinan, m, h, w)
            n_mb = len(kayip) * mbw
            kontrol(f"5 gizleme {m} {kayip}: 1 kare, 'concealing {n_mb} DC, {n_mb} AC, {n_mb} MV errors in I frame'",
                    len(kk) == 1 and bool(giz) and giz[0][:3] == (n_mb, n_mb, n_mb) and giz[0][3] == "I", f"{giz[:1]}")
            Kd = {"h": h, "w": w}
            t_slf = K.coz(bs, m, h, w, K.EC_VARSAYILAN, K.SLF)[0][0]
            u_slf = K.coz(alinan, m, h, w, K.EC_VARSAYILAN, K.SLF)[0][0]
            msk = K.satir_maske(h, kayip)
            Y, Y0 = K.y_duzlem(kk[0], m, h), K.y_duzlem(temiz[m], m, h)
            degisti = not np.array_equal(Y[msk], Y0[msk])
            kontrol(f"6 deblok kapalı dışarı bit-eşit {m} {kayip}; kayıp satırlar gerçekten değişti",
                    K.disari_esit(u_slf, Kd, m, kayip, t_slf, pay=0) and degisti)
    # 7 Kol Z (3 karelik sentetik segment: kare 2 ve 3'te kayıp)
    seg = [sentetik(h, w, 10 + i) for i in range(3)]
    seg = [(np.roll(r, 2 * i, 1), np.roll(i_, 2 * i, 1)) for i, (r, i_) in enumerate(seg)]
    seg = [(seg[0][0], seg[0][1])] + [((seg[0][0].astype(int) + (i)).clip(0, 255).astype(np.uint8),
                                       (seg[0][1].astype(int) + i).clip(0, 255).astype(np.uint8)) for i in (1, 2)]
    for m in ("ir", "rgb"):
        parca, kay_l, tem = [], [None, [1, 2], [3]], []
        for (r_, i_), kl in zip(seg, kay_l):
            bs, _ = K.kodla(r_ if m == "rgb" else i_, m)
            tem.append(K.coz(bs, m, h, w)[0][0])
            parca.append(bs if kl is None else K.dilim_dusur(bs, K.nal_ayristir(bs), kl, mbw)[0])
        for ec in (K.EC_VARSAYILAN, K.EC_FAVOR):
            kk, giz, _, _ = K.coz(b"".join(parca), m, h, w, ec)
            ok = len(kk) == 3 and np.array_equal(kk[0], tem[0]) and len(giz) >= 2
            if ec == K.EC_FAVOR and ok:
                mm = K.mb_mae(K.y_duzlem(kk[1], m, h), K.y_duzlem(kk[0], m, h), [1, 2], mbw, h)
                pay = sum(1 for *_, v in mm if v <= K.ZAMANSAL_MAE) / len(mm)
                ok = pay >= 0.5
                kontrol(f"7 Kol Z {m} favor_inter: 3 kare, ilk kare kodek-temiz, kayıp MB'lerin zamansal payı {pay:.2f} ≥ 0.5", ok)
            else:
                kontrol(f"7 Kol Z {m} {ec}: 3 kare, ilk kare kodek-temiz, gizleme satırları", ok, f"giz {len(giz)}")
    # 8 geriye uyum
    import bozulma as BZ
    import rakip_degerlendir as RD
    sha_once = {p: hashlib.sha256((WS / "scripts" / p).read_bytes()).hexdigest() for p in ("bozulma.py", "rakip_degerlendir.py")}
    ek_once = dict(BZ.EK_SENARYOLAR)
    r = np.random.default_rng(5)
    x_rgb = r.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    x_ir = r.integers(0, 256, size=(480, 640), dtype=np.uint8)
    BZ.zaman_kaynagi_ayarla(lambda gid: (int(gid) + 1, np.roll(x_rgb, 3, 0), np.roll(x_ir, 3, 0)))
    sen = list(BZ.SENARYOLAR) + list(ek_once)

    def ozet():
        out = {}
        for s_ in sen:
            for gid in (3, 7, 11):
                a_, b_, bil = BZ.boz(x_rgb, x_ir, s_, gid, 0)
                c_, d_, bil2 = RD.boz(x_rgb, x_ir, s_, gid, 0)
                out[(s_, gid)] = (hashlib.sha256(a_.tobytes() + b_.tobytes()).hexdigest(), json.dumps(bil, sort_keys=True),
                                  hashlib.sha256(c_.tobytes() + d_.tobytes()).hexdigest())
        return out
    once = ozet()
    tmp = Path(tempfile.mkdtemp(prefix="h15_birim_"))
    try:
        # sahte önbellek (KodekKaynak için): 2 kare
        sahte_onbellek(tmp, x_rgb, x_ir)
        KQ = K.kodek_kur("yolo", tmp)
        sonra = ozet()
        kontrol("8 geriye uyum: kodek_kur sonrası 15 senaryo × 3 id bozulma.boz / RD.boz bayt-aynı ve RD.boz = BZ.boz",
                once == sonra and all(v[0] == v[2] for v in sonra.values()), f"{len(once)} çift")
        kontrol("8b EK_SENARYOLAR eski anahtar/değerleri değişmedi (kodek adları yalnız bu süreçte eklendi)",
                all(BZ.EK_SENARYOLAR[k] == v for k, v in ek_once.items()) and set(BZ.EK_SENARYOLAR) - set(ek_once) <= set(K.SEN))
        sha_sonra = {p: hashlib.sha256((WS / "scripts" / p).read_bytes()).hexdigest() for p in sha_once}
        kontrol("8c bozulma.py / rakip_degerlendir.py dosyaları değişmedi", sha_once == sha_sonra,
                ", ".join(f"{p} {v[:12]}" for p, v in sha_sonra.items()))
        # 9 KodekKaynak
        try:
            KQ.goruntu(x_rgb[::-1].copy(), x_ir, "kodek_temiz", 3)
            kontrol("9 girdi sha uyuşmazlığı → SystemExit", False)
        except SystemExit:
            kontrol("9 girdi sha uyuşmazlığı → SystemExit", True)
        rk, ik, b = KQ.goruntu(x_rgb, x_ir, "kodek_p50_sifir", 3)
        d, kayip = K.kayip_kaydi(480, "paket_kaybi_p50", 3)
        tr = K._png_oku(tmp / "kodek_temiz" / "00003_rgb.png", "rgb")
        ti = K._png_oku(tmp / "kodek_temiz" / "00003_ir.png", "ir")
        msk = K.satir_maske(480, kayip)
        x, x0, o, o0 = (rk, tr, ik, ti) if d == "rgb" else (ik, ti, rk, tr)
        kontrol("9b kS: kayıp şerit 0, dışı kodek-temiz, düşmeyen modalite kodek-temiz, bilgi alanları",
                not x[msk].any() and np.array_equal(x[~msk], x0[~msk]) and np.array_equal(o, o0)
                and b["dusen_modalite"] == d and b["kayip_serit"] == len(kayip))
        H = KQ.esleme_denetle(x_rgb, x_ir, "kodek_p30_U", 3)
        kontrol("9c esleme_denetle (U, sahte önbellek: U = kodek-temiz + kayıp şerit 77) ihlalsiz", not H, "; ".join(H[:2]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # 10 karar kuralları
    E = K.etiket_h11
    kontrol("10 etiket_h11 BAĞIMSIZ / ARA (2/3 seed) / ÇÖKTÜ / ÇEVİRİR / sınır",
            E(0.61, 2.2, [1, 2, 3], 3) == "BAĞIMSIZ" and E(0.61, 2.2, [1, -1, 3], 3) == "ARA" and E(0.29, 1.0, [1, 1, 1], 3) == "ÇÖKTÜ"
            and E(-0.1, -0.5, [-1, -1, 0.5], 3) == "ÇEVİRİR" and E(0.6, 2.15, [1, 1, 1], 3) == "BAĞIMSIZ" and E(0.3, 1.0, [1, 1, 1], 3) == "ARA"
            and E(-0.05, -0.3, [-1, 1, 1], 3) == "ÇÖKTÜ")
    R_GS = (0.608 + 0.522) / 2
    Y = K.yakinlik
    kontrol("10b yakınlık (R_GS 0.565 → eşikler 0.7825 / 0.2825)",
            Y(0.79, R_GS) == "SIFIR-BENZERİ" and Y(0.78, R_GS) == "GERÇEKÇİ-BENZERİ" and Y(0.2825, R_GS) == "GERÇEKÇİ-BENZERİ"
            and Y(0.28, R_GS) == "GERÇEKÇİDEN-SERT")
    EK_ = K.etiket_kahin
    kontrol("10c etiket_kahin", EK_(0.6, 2.15, [1, 1, 1], 3) == "DOLGUDAN BAĞIMSIZ" and EK_(0.29, 3, [1, 1, 1], 3) == "DOLGUYA BAĞLI"
            and EK_(0.7, 2.0, [1, 1, 1], 3) == "ARA")
    kontrol("10d q_cozum: n_s ≡ 1 → q = p; n_s ≡ 2 → 1−(1−q)² = p", abs(K.q_cozum([1] * 9, 0.3) - 0.3) < 1e-9
            and abs(1 - (1 - K.q_cozum([2] * 9, 0.5)) ** 2 - 0.5) < 1e-9)
    # 11
    p = subprocess.run([sys.executable, str(WS / "scripts" / "bozulma.py"), "--oztest"], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    kontrol("11 bozulma.py --oztest rc 0", p.returncode == 0, p.stdout.strip().splitlines()[-1] if p.stdout else p.stderr[-200:])
    n_ok = sum(1 for _, ok, _ in SONUC if ok)
    print(f"SONUÇ: {n_ok}/{len(SONUC)}")
    return 0 if n_ok == len(SONUC) else 1


def sahte_onbellek(kok, x_rgb, x_ir):
    """KodekKaynak birim testi için 2 karelik sahte önbellek (kodek-temiz = girdi + 1; U = kodek-temiz, kayıp şerit 77)."""
    kok.mkdir(parents=True, exist_ok=True)
    satir = []
    for gid in (3, 7):
        tr = np.clip(x_rgb.astype(int) + 1, 0, 255).astype(np.uint8)
        ti = np.clip(x_ir.astype(int) + 1, 0, 255).astype(np.uint8)
        K._png_yaz(kok / "kodek_temiz" / f"{gid:05d}_rgb.png", tr)
        K._png_yaz(kok / "kodek_temiz" / f"{gid:05d}_ir.png", ti)
        kay = {}
        for q, ana in K.ANA.items():
            d, kayip = K.kayip_kaydi(480, ana, gid)
            x = (tr if d == "rgb" else ti).copy()
            x[K.satir_maske(480, kayip)] = 77
            for kol in ("U", "Udb0", "Z"):
                K._png_yaz(kok / f"kodek_{q}_{kol}" / f"{gid:05d}_{d}.png", x)
            kay[q] = {"dusen": d, "kayip": kayip, "alinan_harita": kayip}
        satir.append({"id": gid, "h": 480, "w": 640, "girdi_sha": {"rgb": K.dizi_sha(x_rgb), "ir": K.dizi_sha(x_ir)}, "kayip": kay})
    with open(kok / "kodek_kayit.jsonl", "w", encoding="utf-8") as f:
        for r in satir:
            f.write(json.dumps(r) + "\n")
    K.atomik_json(kok / "manifest.json", {"boru": "yolo", "ihlal": [], "kol_z": {"secim": "Z-b"},
                                          "kodek_kayit_sha256": K.sha256_dosya(kok / "kodek_kayit.jsonl")})


if __name__ == "__main__":
    sys.exit(main())
