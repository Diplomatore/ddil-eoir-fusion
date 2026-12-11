# -*- coding: utf-8 -*-
"""K5 kimlik listeleri — YALNIZ kare kimliği + EME segment numarasından (etiket, tespit, metrik KULLANILMAZ). DONDURULUR.

  data/splits/m3fd_sahne_test_segayrik_train.txt     R5 ön-kaydı: train (2.948) ile EME segmenti paylaşmayan test kareleri
                                                     (data_manifest 'test_kare_ortak_segmentte' 375 ile aynı tanım → 456)
  data/splits/m3fd_sahne_test_segayrik_trainval.txt  sıkı: train ∪ val (3.368 = DAMSDet train) ile segment paylaşmayan (ek satır)
  data/splits/m3fd_sahne_test_komsu.json             H14 zaman (T) senaryosunun TEST komşu eşlemesi; val kuralıyla birebir
                                                     (aynı EME segmentinde bir önceki test karesi; segmentin ilk karesinde bir sonraki)
Dosya varsa ve içerik farklıysa DURUR (dondurma). Kullanım: env/.venv/Scripts/python.exe scripts/k5/k5_listeler.py
"""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
import veri_hazirla as VH  # noqa: E402

SP = WS / "data" / "splits"


def dondur(yol: Path, icerik: str, karsilastir=None):
    if yol.exists():
        eski = yol.read_text(encoding="utf-8")
        ayni = (karsilastir(eski, icerik) if karsilastir else eski == icerik)
        if not ayni:
            raise SystemExit(f"DUR: {yol} DONDURULMUŞ ve yeni içerik farklı")
        print(f"zaten dondurulmuş ve aynı: {yol.name} sha256 {hashlib.sha256(yol.read_bytes()).hexdigest()[:16]}…")
        return
    yol.write_text(icerik, encoding="utf-8")
    print(f"yazıldı (DONDURULDU): {yol.name} sha256 {hashlib.sha256(yol.read_bytes()).hexdigest()[:16]}…")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    tr = [Path(x).stem for x in VH.liste_oku(SP / "source" / "eme_zxsplit_train.txt")]
    te = [Path(x).stem for x in VH.liste_oku(SP / "source" / "eme_zxsplit_test.txt")]
    seg = VH.eme_segmentleri(tr, te)
    test = VH.liste_oku(SP / "m3fd_sahne_test.txt")
    trn = VH.liste_oku(SP / "m3fd_sahne_train.txt")
    val = VH.liste_oku(SP / "m3fd_sahne_val.txt")
    assert len(test) == 831 and all(i in seg for i in test)
    s_tr = {seg[i] for i in trn}
    s_tv = s_tr | {seg[i] for i in val}
    a_tr = sorted((i for i in test if seg[i] not in s_tr), key=int)
    a_tv = sorted((i for i in test if seg[i] not in s_tv), key=int)
    assert len(a_tr) == 831 - 375, len(a_tr)   # data_manifest.json sahne.test_kare_ortak_segmentte = 375
    dondur(SP / "m3fd_sahne_test_segayrik_train.txt", "\n".join(a_tr) + "\n")
    dondur(SP / "m3fd_sahne_test_segayrik_trainval.txt", "\n".join(a_tv) + "\n")
    print(f"segment-ayrık: train'e göre {len(a_tr)} · train∪val'e göre {len(a_tv)}")
    # komşu (H14 T) — val kuralı (scripts/analysis/h14_asama0.komsu_esleme_kur) test'e aynen
    gruplar = {}
    for i in sorted(test, key=int):
        gruplar.setdefault(seg[i], []).append(i)
    esleme, segment, yon = {}, {}, {}
    for s, ids in gruplar.items():
        assert len(ids) >= 2, f"segment {s}: tek kare"
        for k, i in enumerate(ids):
            esleme[i] = ids[k - 1] if k > 0 else ids[1]
            segment[i] = int(s)
            yon[i] = "onceki" if k > 0 else "sonraki"
    coco = json.loads((WS / "data" / "m3fd" / "sahne" / "test" / "coco.json").read_text(encoding="utf-8"))
    boyut = {f"{int(g['id']):05d}": (int(g["width"]), int(g["height"])) for g in coco["images"]}   # yalnız boyut (etiket okunmaz)
    assert sorted(boyut) == sorted(test)
    D = {"komsu_kendisi": sum(1 for i, j in esleme.items() if i == j),
         "farkli_segment": sum(1 for i, j in esleme.items() if seg[i] != seg[j]),
         "farkli_boyut": sum(1 for i, j in esleme.items() if boyut[i] != boyut[j]),
         "test_disi_komsu": sum(1 for j in esleme.values() if j not in boyut), "segment_sayisi": len(gruplar),
         "ilk_kare_sonraki": sum(1 for v in yon.values() if v == "sonraki"),
         "ardisik_olmayan_onceki": sum(1 for i, j in esleme.items() if yon[i] == "onceki" and int(i) - int(j) != 1)}
    if any(D[k] for k in ("komsu_kendisi", "farkli_segment", "test_disi_komsu")):
        raise SystemExit(f"komşu denetimi başarısız: {D}")
    veri = {"_aciklama": ("K5: H14 zamansal-kopya (T) senaryosunun TEST komşu eşlemesi. Kural val eşlemesiyle (m3fd_sahne_val_komsu.json, "
                          "H14 kartı) birebir: aynı EME video segmentinde M3FD kimliği bir önceki TEST karesi; segmentin ilk karesinde bir "
                          "sonraki. Yalnız kimlik + segment numarası (EME zxSplit, veri_hazirla.eme_segmentleri) + görüntü boyutu; etiket ve "
                          "model çıktısı kullanılmadı. Test kilidi açılmadan ÖNCE donduruldu."),
            "kart": "hypotheses/H14.md", "bolum": "m3fd/sahne/test", "kural": "onceki_kimlik_ayni_segment; ilk_karede_sonraki",
            "olusturma": datetime.now().isoformat(timespec="seconds"), "n": len(esleme),
            "komsu": {str(int(i)): int(j) for i, j in sorted(esleme.items(), key=lambda x: int(x[0]))},
            "segment": {str(int(i)): s for i, s in sorted(segment.items(), key=lambda x: int(x[0]))}, "denetim": D}

    def karsilastir(eski, yeni):
        e, y = json.loads(eski), json.loads(yeni)
        return e["komsu"] == y["komsu"] and e["segment"] == y["segment"]
    dondur(SP / "m3fd_sahne_test_komsu.json", json.dumps(veri, ensure_ascii=False, indent=1), karsilastir)
    print("komşu denetimi:", D)


if __name__ == "__main__":
    main()
