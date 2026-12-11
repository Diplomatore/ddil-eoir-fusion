# -*- coding: utf-8 -*-
"""H04 s0 KAPISI'nın aşama-3 satırlarındaki ÖN-KAPI uygulaması (yalnız stdlib).

Neden: kartın s0 kapısı Kol A ile Kol B'nin s0 EŞLİ farkı (A_s0 − B_s0) üzerinden tanımlı ve iki kol aynı aşamada (2)
koşuyor. `kuyruk.py kos --kademeli` aşamalar arasında yalnız yerleşik `beklenti_kontrol.py`'yi çağırır; o betik eşli
farkı yalnız ana metrikte ve kurala özgü metrik olmadan hesaplayabildiği için kartın kuralları (karartma ort., temiz,
DDIL, tutma, epoch süresi oranı, Kol B geçerliliği) `ozel_kurallar`'da (scripts/beklenti_ozel.py, asamalar [2]) durur.
Her aşama-3 satırı (varyant_kos.py --on-kapi) eğitime başlamadan ÖNCE bu kapıyı koşar; İHLAL (rc 2) ya da kural/veri
yok (rc 3) → koşum BAŞLAMAZ (rc 3, eğitim yok, 0 L4) ve RUN_DIR/ON_KAPI_IHLAL.json yazılır. Yerleşik aşama-2 kapısı
(beklenti_kontrol) ayrıca kuyruk.py tarafından koşar; ikisi birlikte = kartın s0 kapısı.
"""
import json
import subprocess
import sys
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]


def kontrol(kok=WS, beklenti="queues/k4-h04.beklenti.json", kuyruklar="k4-h04,k3-cft-v2", asama=2, python=None):
    """Dönüş: (gecti: bool, rc: int, cikti: str). rc: beklenti_ozel çıkış kodu (0 GEÇTİ · 1 UYARI · 2 İHLAL · 3 veri yok)."""
    kok = Path(kok)
    bp = Path(beklenti)
    bp = bp if bp.is_absolute() else kok / bp
    if not bp.exists():
        return False, 3, f"beklenti dosyası yok: {bp}"
    r = subprocess.run([python or sys.executable, str(WS / "scripts" / "beklenti_ozel.py"), "--kok", str(kok),
                        "--beklenti", str(bp), "--kuyruklar", kuyruklar, "--asama", str(asama)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode in (0, 1), r.returncode, (r.stdout or "") + (r.stderr or "")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    g, rc, c = kontrol()
    print(c)
    print("ÖN-KAPI", "GEÇTİ" if g else "İHLAL", f"rc={rc}")
    sys.exit(0 if g else 3)
