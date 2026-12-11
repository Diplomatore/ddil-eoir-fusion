# -*- coding: utf-8 -*-
"""H04 KÖPRÜSÜ — CFT taban best.pt'sinden 20 epoch ince ayar (Kol A dropout / Kol B kontrol) + ORTAK değerlendirme.
`scripts/rakip_kos.py` ve `scripts/rakip_degerlendir.py` DEĞİŞTİRİLMEZ: eğitim varyantlar/h04_cft_ince_ayar/egit.py ile,
değerlendirme `rakip_kos.py --rakip cft --sadece-degerlendir <last.pt>` ile (CFT kolunun AYNI boru hattı: temiz + 8 bozulma,
aynı bozulma seed'i) yapılır; sonra metrics.json'a H04 alanları eklenir.

Kollar (kart hipotezler/H04.md):
  --kol A  → varyant cft_ft20_md : p_d 0.30 (RGB %15 / IR %15, ikisi birden asla), yalnız eğitimde
  --kol B  → varyant cft_ft20    : p_d 0 (aynı betik; KARAR EBEVEYNİ)
İki kolda aynı: başlangıç = k3-cft-v2 taban koşumunun (aynı seed) egitim/weights/best.pt'si, --cfg (rakip_kos.py ile aynı
üretim, nc=6), hyp.scratch.yaml (değişmez), 20 epoch, batch 16, 640, --noautoanchor, seed, AMP (L4: açık, repo davranışı).
Ağırlık seçimi (kart): BİRİNCİL = son epoch (`last.pt`, strip_optimizer ile soyulmuş EMA) → metrics.json; İKİNCİL =
repo-fitness `best.pt` (yalnız RUN_DIR/egitim/weights/'a kopyalanır, yerelde ayrıca değerlendirilir; karar vermez).

Taban checkpoint bulma (--baslangic auto): runs/*/config.json kuyruk == --taban-kuyruk (vars. k3-cft-v2; '-devamN' dahil),
varyant == cft, seed == --seed ve .done rc == 0 olan TEK koşumun egitim/weights/best.pt'si (rakip_kos.py DDIL_YEREL_CALISMA
düzeni: bitince best.pt RUN_DIR/egitim/weights/'a kopyalanır). Bulunamazsa / birden fazlaysa / best.pt yoksa net HATA (rc 2).
Kuyrukta sonuç açılmadan klasör adından seçilir; seçilen run_id ve SHA256 kosum_ayar.json + metrics.json'a yazılır.

--on-kapi (yalnız aşama 3 satırları): eğitimden ÖNCE s0 kapısının eşli kuralları (on_kapi.py → beklenti_ozel.py --asama 2)
koşar; İHLAL → eğitim yok, rc 3, RUN_DIR/ON_KAPI_IHLAL.json.

metrics.json = rakip_kos.py CFT şeması (aynen) + H04 alanları:
  val_map50_karartma_ort, val_map50_paket_ort, val_map50_gorulmemis_ort (H01 türetilmişleri), val_tutma_karartma_ort
  (= karartma ort. / temiz; tavan (a)), egitim_sure_sn, epoch_sure_sn (rakip_kos ile aynı formül), son_epoch, val_map50_ic_son
  / val_map5095_ic_son (son epoch iç doğrulayıcı), en_iyi_epoch / val_map50_ic (repo-fitness, tanı), p_d, md_oran_rgb,
  md_oran_ir, md_oran_ikisi, md_oran_toplam, baslangic_agirlik_sha256, baslangic_run_id.
TEST metriği yazılmaz (rakip_kos.py assert'i + burada ayrıca).

Kullanım (kuyruk satırı; kosum.py {RUN_DIR}'i doldurur):
  python varyantlar/h04_cft_ince_ayar/varyant_kos.py --kol A --bolme sahne --seed 0 --run-dir {RUN_DIR}
  python varyantlar/h04_cft_ince_ayar/varyant_kos.py --kol B --bolme duman --seed 0 --epochs 2 --imgsz 320 --batch 8 --run-dir {RUN_DIR}
Yerel duman: ... --baslangic runs/<yerel cft duman>/egitim/weights/best.pt --amp kapali (H04_DUMAN_DIR ile enstrüman)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SCRIPTS = WS / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(BURADA))
import on_kapi  # noqa: E402  (stdlib)

KOLLAR = {"A": {"varyant": "cft_ft20_md", "p_d": 0.30}, "B": {"varyant": "cft_ft20", "p_d": 0.0}}
EGIT = BURADA / "egit.py"
TABAN_KUYRUK = "k3-cft-v2"
TABAN_VARYANT = "cft"
EPOCH_VARSAYILAN = 20   # kart: 20 ep ince ayar


def simdi():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def atomik_json(yol: Path, veri):
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def sha256(yol: Path):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 24), b""):
            h.update(parca)
    return h.hexdigest()


def taban_bul(kok: Path, seed, kuyruk=TABAN_KUYRUK, varyant=TABAN_VARYANT):
    """k3-cft-v2 (ya da -devamN) taban koşumu (varyant cft, seed s, .done rc 0) → (run_dir, best.pt). Hata → SystemExit(2).
    Yalnız config.json ve .done'daki rc okunur (sonuç değerlerine bakılmaz)."""
    adaylar, notlar = [], []
    for d in sorted((kok / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not c.exists():
            continue
        try:
            cj = json.loads(c.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        kq = str(cj.get("kuyruk") or "")
        if not (kq == kuyruk or kq.startswith(kuyruk + "-devam")) or str(cj.get("seed")) != str(seed) \
                or cj.get("varyant") != varyant:
            continue
        if not dn.exists():
            notlar.append(f"{d.name}: damga (.done) yok — koşuyor/yarım"); continue
        rc = json.loads(dn.read_text(encoding="utf-8")).get("rc")
        if rc != 0:
            notlar.append(f"{d.name}: rc={rc}"); continue
        w = d / "egitim" / "weights" / "best.pt"
        if not w.exists():
            notlar.append(f"{d.name}: rc=0 ama {w.relative_to(kok).as_posix()} YOK"); continue
        adaylar.append((d, w))
    if len(adaylar) != 1:
        raise SystemExit(f"HATA (H04 taban): kuyruk '{kuyruk}' varyant '{varyant}' seed {seed} için rc=0 ve best.pt'li "
                         f"{'koşum BULUNAMADI' if not adaylar else f'{len(adaylar)} koşum (belirsiz)'}: "
                         f"{[a[0].name for a in adaylar]} · notlar: {notlar or '-'} · aranan: {kok / 'runs'}/*/egitim/weights/best.pt")
    return adaylar[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kol", choices=["A", "B"], required=True)
    ap.add_argument("--bolme", choices=["sahne", "duman"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=EPOCH_VARSAYILAN)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=None, help="vars. Colab 8, Windows 2 (rakip_kos.py ile aynı)")
    ap.add_argument("--amp", choices=["acik", "kapali"], default="acik")
    ap.add_argument("--baslangic", default="auto", help="'auto' (taban kuyruğundan seed'e göre) ya da best.pt yolu")
    ap.add_argument("--taban-kuyruk", default=TABAN_KUYRUK)
    ap.add_argument("--bozulma", default="hepsi")
    ap.add_argument("--bozulma-seed", type=int, default=0)
    ap.add_argument("--cihaz", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--on-kapi", action="store_true", help="aşama 3: eğitimden önce s0 eşli kapısı (on_kapi.py)")
    ap.add_argument("--on-kapi-beklenti", default="kuyruk/k4-h04.beklenti.json")
    ap.add_argument("--on-kapi-kuyruklar", default="k4-h04,k3-cft-v2")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    run_dir = Path(a.run_dir or (Path(a.out).parent if a.out else os.environ.get("RUN_DIR", ""))).resolve()
    if not str(run_dir) or not run_dir.exists():
        raise SystemExit("HATA: --run-dir (ya da --out / RUN_DIR) gerekli ve var olmalı")
    kol = KOLLAR[a.kol]

    # ------------------------------------------------ ÖN-KAPI (aşama 3)
    if a.on_kapi:
        gecti, rc, cikti = on_kapi.kontrol(WS, a.on_kapi_beklenti, a.on_kapi_kuyruklar, 2)
        print(cikti, flush=True)
        if not gecti:
            atomik_json(run_dir / "ON_KAPI_IHLAL.json", {"zaman": simdi(), "rc_beklenti_ozel": rc, "kol": a.kol,
                                                         "seed": a.seed, "aciklama": "H04 s0 eşli kapısı geçilemedi → "
                                                         "bu koşum BAŞLATILMADI (kart: kuyruk DURUR; ÖLDÜR ya da İNCELE "
                                                         "kararı deney-tahlilci'de)",
                                                         "rapor": "sonuclar/beklenti-ozel-k4-h04-asama2.md"})
            print(f"[H04] ÖN-KAPI İHLAL (beklenti_ozel rc={rc}) → eğitim BAŞLATILMADI (rc 3). Rapor: "
                  f"sonuclar/beklenti-ozel-k4-h04-asama2.md", flush=True)
            sys.exit(3)
        print(f"[H04] ön-kapı geçti (rc={rc})", flush=True)

    import rakip_kos as RK
    import m3fd_gorunum
    import torch
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[H04] DUR: CUDA yok ama --cihaz cuda (sessiz CPU düşüşü yasak)", flush=True)
        sys.exit(97)
    cihaz_metin = f"cuda:0 / {torch.cuda.get_device_name(0)}" if a.cihaz == "cuda" else "cpu"
    colab = Path("/content").exists()
    workers = a.workers if a.workers is not None else (8 if colab else 2)
    veri = Path(os.environ.get("DDIL_VERI_KOK", WS / "data")).resolve()
    gorunum = Path(os.environ.get("DDIL_GORUNUM_KOK", WS / "cache" / "gorunum")).resolve()
    yerel = Path(os.environ["DDIL_YEREL_CALISMA"]).resolve() / run_dir.name if os.environ.get("DDIL_YEREL_CALISMA") else run_dir
    yerel.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ taban checkpoint
    if a.baslangic == "auto":
        taban_dir, taban = taban_bul(WS, a.seed, a.taban_kuyruk)
        taban_run = taban_dir.name
    else:
        taban = Path(a.baslangic).resolve()
        if not taban.exists():
            raise SystemExit(f"HATA: --baslangic yok: {taban}")
        taban_run = taban.parents[2].name if len(taban.parents) > 2 else None
    taban_sha = sha256(taban)
    if yerel != run_dir:   # Colab: Drive → yerel SSD kopyası (train.py iki kez okur), bayt doğrulamalı
        kopya = yerel / "taban_best.pt"
        shutil.copy2(taban, kopya)
        if sha256(kopya) != taban_sha:
            raise SystemExit("HATA: taban best.pt yerel kopyası bayt-farklı")
        taban_kullan = kopya
    else:
        taban_kullan = taban
    print(f"[H04] kol {a.kol} ({kol['varyant']}, p_d={kol['p_d']}) · taban {taban_run} · sha256 {taban_sha[:16]}…", flush=True)

    # ------------------------------------------------ cfg (rakip_kos.py CFT kolu ile AYNI üretim) + ayar
    import yaml
    gor = m3fd_gorunum.kur(veri, gorunum, a.bolme)
    my = yaml.safe_load(RK.CFT_MODEL.read_text(encoding="utf-8"))
    my["nc"] = len(RK.SINIFLAR)
    cfg = yerel / "cft_m3fd_transformerx3.yaml"
    cfg.write_text(yaml.safe_dump(my, sort_keys=False), encoding="utf-8")
    ayar = {"hipotez": "H04", "kol": a.kol, "varyant": kol["varyant"], "p_d": kol["p_d"], "bolme": a.bolme, "seed": a.seed,
            "epochs": a.epochs, "imgsz": a.imgsz, "batch": a.batch, "workers": workers, "amp": a.amp,
            "hyp": str(RK.CFT_HYP.relative_to(WS).as_posix()), "noautoanchor": True, "agirlik_secim": "son (last.pt)",
            "ikincil_agirlik": "repo-fitness best.pt (yalnız kopya)", "baslangic": str(taban), "baslangic_run_id": taban_run,
            "baslangic_sha256": taban_sha, "taban_kuyruk": a.taban_kuyruk if a.baslangic == "auto" else None,
            "bozulma": a.bozulma, "bozulma_seed": a.bozulma_seed, "cihaz": cihaz_metin, "torch": torch.__version__,
            "veri": str(veri), "gorunum": gor, "yerel_calisma": str(yerel), "colab": colab, "baslangic_zamani": simdi(),
            "egit_betigi": str(EGIT.relative_to(WS).as_posix()), "on_kapi": a.on_kapi,
            "repo_commit": {"cft": "fb591c9b163177c0e950db08e213e24ddc912d41"}}
    atomik_json(run_dir / "kosum_ayar.json", ayar)
    progress = run_dir / "progress.json"

    # ------------------------------------------------ EĞİTİM (ince ayar)
    egitim_dir = yerel / "egitim"
    komut = [sys.executable, EGIT, "--p-d", kol["p_d"], "--repo", RK.REPO["cft"], "--seed", a.seed, "--amp", a.amp, "--",
             "--weights", taban_kullan, "--cfg", cfg, "--data", gor["yaml"]["cft"], "--hyp", RK.CFT_HYP,
             "--epochs", a.epochs, "--batch-size", a.batch, "--img-size", a.imgsz, a.imgsz,
             "--device", "0" if a.cihaz == "cuda" else "cpu", "--workers", workers, "--noautoanchor",
             "--project", yerel, "--name", "egitim", "--exist-ok"]
    iy = RK.IlerlemeYazici("cft", egitim_dir / "results.txt", progress, a.epochs)
    iy.start()
    t0 = time.time()
    rc = RK.akit(komut, cwd=yerel, log_on_ek="")
    egitim_sure = time.time() - t0
    iy.dur.set(); iy.join(timeout=15)
    if rc != 0:
        print(f"[H04] EĞİTİM BAŞARISIZ rc={rc}", flush=True)
        sys.exit(rc if 0 < rc < 256 else 1)
    satirlar = RK.cft_sonuclari(egitim_dir / "results.txt")
    last, best = egitim_dir / "weights" / "last.pt", egitim_dir / "weights" / "best.pt"
    if len(satirlar) != a.epochs or not last.exists():
        raise SystemExit(f"HATA: eğitim eksik — results.txt {len(satirlar)}/{a.epochs} satır, last.pt {'var' if last.exists() else 'YOK'}")
    sys.path.insert(0, str(BURADA))
    from egit import soyulmus_mu  # noqa: E402  (torch yüklü; yalnız sözlük denetimi)
    sys.path.insert(0, str(RK.REPO["cft"]))   # pickle: CFT models/utils
    ck = torch.load(last, map_location="cpu")
    ok, ayr = soyulmus_mu(ck)
    del ck
    if not ok:
        raise SystemExit(f"HATA: last.pt soyulmamış {ayr} (train.py sonu strip_optimizer çalışmamış)")
    md = json.loads((egitim_dir / "md_sayim.json").read_text(encoding="utf-8"))
    if yerel != run_dir:   # sonuç dosyaları + last.pt (birincil) + best.pt (ikincil) → RUN_DIR (Drive)
        hedef = run_dir / "egitim"
        (hedef / "weights").mkdir(parents=True, exist_ok=True)
        for f in egitim_dir.iterdir():
            if f.is_file():
                shutil.copy2(f, hedef / f.name)
        shutil.copy2(last, hedef / "weights" / "last.pt")
        if best.exists():
            shutil.copy2(best, hedef / "weights" / "best.pt")
    degerlendirilen = run_dir / "egitim" / "weights" / "last.pt"

    # ------------------------------------------------ DEĞERLENDİRME (rakip_kos.py CFT kolu, aynen)
    ek = [sys.executable, SCRIPTS / "rakip_kos.py", "--rakip", "cft", "--bolme", a.bolme, "--seed", a.seed,
          "--imgsz", a.imgsz, "--bozulma", a.bozulma, "--bozulma-seed", a.bozulma_seed, "--cihaz", a.cihaz,
          "--sadece-degerlendir", degerlendirilen, "--run-dir", run_dir]
    rc = RK.akit(ek, cwd=WS, log_on_ek="")
    if rc != 0:
        print(f"[H04] DEĞERLENDİRME BAŞARISIZ rc={rc}", flush=True)
        sys.exit(rc if 0 < rc < 256 else 1)
    deg_ayar = json.loads((run_dir / "kosum_ayar.json").read_text(encoding="utf-8"))
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    # ------------------------------------------------ metrics.json: H04 alanları
    def s(ad):
        return m.get("val_map50" if ad == "temiz" else f"val_map50__{ad}")
    for ad, ss in (("val_map50_karartma_ort", ("rgb_karartma", "ir_karartma")),
                   ("val_map50_paket_ort", ("paket_kaybi_p30", "paket_kaybi_p50")),
                   ("val_map50_gorulmemis_ort", ("paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik", "sis",
                                                 "ir_kontrast_kaybi"))):
        if all(s(x) is not None for x in ss):
            m[ad] = sum(s(x) for x in ss) / len(ss)
    if "val_map50_karartma_ort" in m and m.get("val_map50"):
        m["val_tutma_karartma_ort"] = m["val_map50_karartma_ort"] / m["val_map50"]
    m["egitim_sure_sn"] = round(egitim_sure, 1)
    zam = iy.zamanlar
    ep = sorted(zam)
    if len(ep) >= 3:   # rakip_kos.py ile aynı: ilk epoch hariç ardışık epoch arası (doğrulama dahil)
        m["epoch_sure_sn"] = round((zam[ep[-1]] - zam[ep[1]]) / (ep[-1] - ep[1]), 2)
    else:
        m["epoch_sure_sn"] = round(egitim_sure / len(satirlar), 2)
    m["son_epoch"] = satirlar[-1]["epoch"]
    m["val_map50_ic_son"] = satirlar[-1]["map50"]
    m["val_map5095_ic_son"] = satirlar[-1]["map5095"]
    top = md.get("toplam", {})
    g = max(1, int(top.get("goruntu", 0)))
    m.update({"p_d": kol["p_d"], "md_oran_rgb": top.get("rgb_sifir", 0) / g, "md_oran_ir": top.get("ir_sifir", 0) / g,
              "md_oran_ikisi": top.get("ikisi", 0) / g,
              "md_oran_toplam": (top.get("rgb_sifir", 0) + top.get("ir_sifir", 0)) / g,
              "baslangic_agirlik_sha256": taban_sha, "baslangic_run_id": taban_run or ""})
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    atomik_json(run_dir / "metrics.json", m)
    ayar.update({"bitis": simdi(), "degerlendirilen_agirlik": str(degerlendirilen),
                 "ikincil_best_pt": str(run_dir / "egitim" / "weights" / "best.pt") if best.exists() else None,
                 "degerlendirme_kosum_ayar": deg_ayar, "md_sayim": md})
    atomik_json(run_dir / "kosum_ayar.json", ayar)
    print(f"[H04] metrics.json yazıldı: {kol['varyant']} s{a.seed} temiz={m['val_map50']:.2f} "
          f"karartma_ort={m.get('val_map50_karartma_ort', float('nan')):.2f} DDIL={m.get('val_map50_ddil_ort', float('nan')):.2f} "
          f"epoch_sure={m['epoch_sure_sn']} md_oran(RGB/IR)={m['md_oran_rgb']:.3f}/{m['md_oran_ir']:.3f}", flush=True)


if __name__ == "__main__":
    main()
