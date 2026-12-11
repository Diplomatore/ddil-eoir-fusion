# -*- coding: utf-8 -*-
"""H07 Kol D satırlarının sarmalayıcısı: ÖN-KAPI (on_kapi.py) → geçerse `scripts/rakip_kos.py` AYNEN.

Kullanım (kuyruk k4-h07 aşama 4):
  python varyantlar/h07_baskinlik_rgbcoco/varyant_kos.py --on-kapi d0|d12 -- --rakip yolov8_dual_rgbcoco_md --bolme sahne
         --seed 0 --epochs 100 --cache False --close-mosaic 0 --modalite-dropout 0.30 --run-dir {RUN_DIR}
'--' sonrası argümanlar rakip_kos.py'ye değiştirilmeden geçer (eğitim/değerlendirme yolu Kol N ve H01 ile aynı kod).
Kapı GEÇMEZSE: eğitim başlamaz (0 L4), RUN_DIR/ON_KAPI_IHLAL.json yazılır, rc 3 (kosum.py damgası rc=3; metrics yok →
leaderboard'a girmez). Kart: 'Tutmazsa Kol D koşmaz' / patoloji 'Tutmazsa DUR, İNCELE'.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
sys.path.insert(0, str(BURADA))
import on_kapi  # noqa: E402  (stdlib)


def main(argv):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if "--" not in argv or argv[:1] != ["--on-kapi"] or argv[1] not in ("d0", "d12"):
        raise SystemExit("kullanım: varyant_kos.py --on-kapi d0|d12 -- <rakip_kos.py argümanları>")
    mod, rk = argv[1], argv[argv.index("--") + 1:]
    if "--run-dir" not in rk:
        raise SystemExit("HATA: rakip_kos argümanlarında --run-dir yok")
    run_dir = Path(rk[rk.index("--run-dir") + 1])
    kuyruk = os.environ.get("H07_KUYRUK", "k4-h07")
    gecti, bul = on_kapi.kontrol(WS, kuyruk, mod)
    for s, k, m in bul:
        print(f"[H07 ön-kapı {mod}] [{s}] {k}: {m}", flush=True)
    if not gecti:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "ON_KAPI_IHLAL.json").write_text(json.dumps(
            {"zaman": time.strftime("%Y-%m-%dT%H:%M:%S"), "mod": mod, "kuyruk": kuyruk,
             "bulgular": [{"seviye": s, "kural": k, "mesaj": m} for s, k, m in bul],
             "sonuc": "Kol D bu satırda KOŞMADI (0 L4). Manipülasyon kapısı tutmadıysa kart etiketi MANİPÜLASYON BAŞARISIZ; "
                      "patoloji tutmadıysa DUR, İNCELE."}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[H07 ön-kapı {mod}] GEÇMEDİ → eğitim başlatılmadı (rc 3)", flush=True)
        return 3
    print(f"[H07 ön-kapı {mod}] GEÇTİ → rakip_kos.py", flush=True)
    return subprocess.run([sys.executable, str(WS / "scripts" / "rakip_kos.py")] + rk, cwd=str(WS)).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
