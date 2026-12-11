# Ortam Kurulumu — DDIL EO/IR Füzyon

## Hesaplama hedefi
- **Tam koşumlar:** Colab Pro, **L4 24 GB** (sabit donanım sınıfı; başka GPU'da tam koşum yok). Köprü: Google Drive
  for desktop — yerel `<DRIVE_KOK>\DDIL-eoir-guvenilirlik-fuzyon\` ↔ Colab `<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/`.
  Desen: 3.1'deki `colab/paket_hazirla.py` + defter (`deney_workspace/3-1-dermamnist-dinov2/colab/`).
  Colab'da veri her oturumda `/content/data`'ya (yerel SSD) açılır; Drive'dan dosya-dosya okumak YASAK (yavaş).
- **Duman testleri:** yerel GTX 1650 4 GB (FP32; bu kartta AMP yavaş), Windows 11.

## Yerel venv (duman)
```
cd env
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv/Scripts/python.exe ultralytics==8.3.40 opencv-python-headless pycocotools gdown scipy pandas matplotlib pyyaml tqdm seaborn thop timm
uv pip freeze --python .venv/Scripts/python.exe > requirements.lock
```
Python: `env/.venv/Scripts/python.exe`. Orkestra betikleri: uv Python 3.11
(`<PYTHON311>`), `PYTHONIOENCODING=utf-8`.

## Colab ortamı
Colab'ın kendi torch'u kullanılır, sürümü defter hücre 1'de `env/colab-ortam.json`'a yazılır. `ultralytics==8.3.40`
ve diğer pinler `requirements.lock`'tan alınır (torch satırları hariç). CFT kendi `requirements.txt`'iyle kurulur
(rakip-kurucu `baselines/SETUP.md`'de belgeler).
