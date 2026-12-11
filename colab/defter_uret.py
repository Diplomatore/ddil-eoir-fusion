#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""defter_uret.py — colab/k3_baseline.ipynb (kuyruk k3-yolo), colab/k3_cft.ipynb (kuyruk k3-cft),
colab/k4_h01.ipynb (kuyruk k4-h01, K4 H01 modalite-dropout), colab/k4_h02.ipynb (kuyruk k4-h02, K4 H02 uzamsal
kapı) ve colab/k4_h04.ipynb (kuyruk k4-h04, K4 H04 CFT ince ayar; yalnız bu defterde hücre 1 sonu + hücre 5 başında
beklenti/taban ön koşulu, `on_kosul`) ve colab/k4_h05.ipynb (kuyruk k4-h05, K4 H05 dilim-modu dropout; ebeveyn k4-h01 + taban
k3-yolo-v3 özel kapıda, 2026-12-08) defterlerini tek kaynaktan üretir (defterler aynı hücre mantığını paylaşır; yalnız kuyruk adı ve açıklama farklı).
Özel kapı (hücre 6, beklenti_ozel.py) referans kuyrukları: varsayılan [YOLO_AD] (k3 dışı kuyruklarda); `ek_kuyruklar`
verilen defterde (k4_h02: ebeveyn k4-h01 + taban k3-yolo-v3) hücre 1'e EK_KUYRUKLAR yazılır ve hücre 6 onu kullanır.
ek_kuyruklar verilmeyen defterlerin üretilen içeriği bayt düzeyinde değişmez.
2026-12-08 (K4b): k4_h02b / k4_h07 / k4_h06 (yeni paket k4b-paket.zip) + k4_h05 yeniden üretimi (k3-paket.zip, eef690140d51)
PAKET KORUMALI: hücre 1'e BEKLENEN_PAKET gömülür, eski paket açılmaz, queues/<AD>.jsonl assert edilir (ORTAK_1_PAKET_KORUMALI).
k4_h06'da hücre 1 sonu + hücre 5 başı H06_ON_KOSUL (beklenti yoksa uret_k4_h06_beklenti.py). Diğer beş defter bayt-aynı.
2026-12-09 (K4c): k4_h05b (kuyruk k4-h05b, H05-tamamlama s1/s2; yeni paket k4c-paket.zip). k4b defterlerinin sürümü sabit
(K4B_SURUM 545b129aeffd) → k4_h02b/k4_h07/k4_h06 ve diğer tüm defterler bayt-aynı üretilir.
Kullanım: PYTHONIOENCODING=utf-8 <uv-python> colab/defter_uret.py
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BURADA = Path(__file__).resolve().parent
YOLO_AD = "k3-yolo-v3"   # 2026-12-06: kalibrasyon v2 YEŞİL (82.50) → sahne tam koşumları cache=False, close_mosaic=0
TABAN_AD = "k3-yolo-v3"    # RGB/IR-only tabanlarının bulunduğu kuyruk (CFT özel kapısı için)

ORTAK_1 = r'''# 1) Drive'ı bağla, paketi çalışma köküne aç (runs/ pakette yok → önceki sonuçlar korunur)
from google.colab import drive
drive.mount('/content/drive')
import os, sys, json, zipfile, hashlib, pathlib, subprocess, shutil, time
KOK = pathlib.Path('<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon')
PAKET = KOK / 'k3-paket.zip'
assert PAKET.exists() or (KOK / 'scripts' / 'rakip_kos.py').exists(), \
    f'{PAKET} bulunamadı. OKU-BENI.md adım 1: k3-paket.zip Drive > yz > DDIL-eoir-guvenilirlik-fuzyon altında olmalı.'
if PAKET.exists():
    with zipfile.ZipFile(PAKET) as z:
        yeni = json.loads(z.read('PAKET.json'))
        eski_yol = KOK / 'PAKET.json'
        eski = json.loads(eski_yol.read_text(encoding='utf-8')) if eski_yol.exists() else {}
        if eski.get('surum') != yeni['surum']:
            z.extractall(KOK)
            print('paket açıldı → sürüm', yeni['surum'], '·', len(yeni['dosyalar']), 'dosya')
        else:
            print('paket zaten açık → sürüm', yeni['surum'])
os.chdir(KOK)
print('çalışma kökü:', os.getcwd())
# rakip_kos.py ortamı: veri ve görünüm yerel SSD'de; eğitim çıktıları yerelde, bitince best.pt + sonuçlar Drive runs/'a
os.environ.update({'DDIL_VERI_KOK': '/content/data', 'DDIL_GORUNUM_KOK': '/content/gorunum',
                   'DDIL_YEREL_CALISMA': '/content/calisma', 'PYTHONIOENCODING': 'utf-8',
                   'MPLBACKEND': 'Agg'})   # Colab'ın inline backend'i venv311'de yok → alt süreçler çöküyordu (2026-12-01)

def kos(cmd, **kw):
    """Komutu koşar, çıktıyı canlı basar, dönüş kodunu verir."""
    print('$', ' '.join(map(str, cmd)), flush=True)
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, **kw)
    for satir in p.stdout:
        print(satir, end='', flush=True)
    return p.wait()
'''

ORTAK_2 = r'''# 2) Donanım: yalnız NVIDIA L4 (topic.md — karşılaştırılan TÜM koşumlar aynı sınıfta). L4 değilse DUR.
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
print('GPU:', gpu)
assert 'L4' in gpu, (f'GPU L4 DEĞİL: {gpu!r}. Çalışma zamanı > Çalışma zamanı türünü değiştir > L4 GPU seç, '
                     'sonra defteri baştan çalıştır. Başka GPU ile ölçüm YAPILMAZ.')
mesgul = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,name', '--format=csv,noheader'],
                        capture_output=True, text=True).stdout.strip()
assert not mesgul, f'GPU başka bir süreçle meşgul: {mesgul} (aynı GPU\'da ikinci eğitim yok)'
import psutil
print(f'CPU: {os.cpu_count()} çekirdek · RAM: {psutil.virtual_memory().total / 1e9:.1f} GB · /content boş: '
      f'{shutil.disk_usage("/content").free / 1e9:.0f} GB')
'''

ORTAK_3 = r'''# 3) Pinli kurulum — AYRI Python 3.11 sanal ortamı (/content/venv311). Colab çekirdeği Python 3.13'e geçti ve
#    torch 2.5.1 / torchvision 0.20.1 için cp313 tekerleği yok (2026-11-29 hatası). Yerel duman ortamı (env/.venv) da 3.11.
#    Çekirdeğin kendi Python'una hiçbir şey kurulmaz; bu hücreden sonra tüm 'python' çağrıları venv'e gider (PATH).
VENV = pathlib.Path('/content/venv311')
PY = VENV / 'bin' / 'python'
UV = [sys.executable, '-m', 'uv']
if not PY.exists():
    assert kos([sys.executable, '-m', 'pip', 'install', '-q', 'uv']) == 0, 'uv kurulamadı'
    assert kos(UV + ['python', 'install', '3.11']) == 0, 'uv Python 3.11 kuramadı'
    assert kos(UV + ['venv', '--seed', '--python', '3.11', str(VENV)]) == 0, 'venv oluşturulamadı'
assert kos(UV + ['pip', 'install', '--python', str(PY), 'torch==2.5.1', 'torchvision==0.20.1',
                 '--index-url', 'https://download.pytorch.org/whl/cu121']) == 0, 'torch kurulamadı — çıktıyı şefe getir'
assert kos(UV + ['pip', 'install', '--python', str(PY), '-r', 'env/requirements-colab.txt']) == 0, \
    'requirements-colab kurulamadı — çıktıyı şefe getir'
os.environ['PATH'] = f"{VENV / 'bin'}:{os.environ['PATH']}"
os.environ['VIRTUAL_ENV'] = str(VENV)
assert shutil.which('python') == str(PY), f"PATH'teki python venv değil: {shutil.which('python')}"
dogrula = r"""
import json, platform, torch, torchvision, numpy, cv2, pycocotools, timm, einops, scipy
print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__, 'torchvision': torchvision.__version__,
  'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(), 'cuda_var': torch.cuda.is_available(),
  'cihaz': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'numpy': numpy.__version__,
  'opencv': cv2.__version__, 'timm': timm.__version__, 'einops': einops.__version__, 'scipy': scipy.__version__}))
"""
r = subprocess.run(['python', '-c', dogrula], capture_output=True, text=True)
print(r.stderr[-2000:])
ortam = json.loads(r.stdout.strip().splitlines()[-1])
print(json.dumps(ortam, indent=1, ensure_ascii=False))
for k, v in {'python': '3.11', 'torch': '2.5.1','torchvision': '0.20.1', 'numpy': '2.4.6', 'timm': '1.0.31'}.items():
    assert str(ortam[k]).startswith(v), f'{k} pinli sürüm değil: {ortam[k]} ≠ {v} (kurulum hücresini tekrar çalıştır)'
assert ortam['cuda_var'] and 'L4' in ortam['cihaz'], f'torch CUDA/L4 görmüyor: {ortam}'
# rakip kodu bütünlüğü: paket SHA256 listesiyle baselines/ dosyaları (değiştirilmemiş olmalı — R2)
paket = json.loads((KOK / 'PAKET.json').read_text(encoding='utf-8'))
bozuk = [ad for ad, h in paket['dosyalar'].items() if ad.startswith('baselines/') and
         hashlib.sha256((KOK / ad).read_bytes()).hexdigest() != h]
assert not bozuk, f'baselines/ dosyaları paketten farklı (R2 ihlali?): {bozuk[:5]}'
print('baselines/ bütünlüğü doğrulandı:', sum(1 for a in paket['dosyalar'] if a.startswith('baselines/')), 'dosya')
ortam.update({'nvidia_smi': gpu, 'zaman': time.strftime('%Y-%m-%dT%H:%M:%S'), 'paket_surum': paket['surum']})
pathlib.Path('env').mkdir(exist_ok=True)
pathlib.Path(f'env/ortam-colab-{AD}.json').write_text(json.dumps(ortam, indent=1, ensure_ascii=False), encoding='utf-8')
pathlib.Path(f'env/requirements-colab-{AD}.lock').write_text(
    subprocess.run(['python', '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout, encoding='utf-8')
print(f'kurulum doğrulandı → env/ortam-colab-{AD}.json')
'''

ORTAK_4 = r'''# 4) Veri (şef kararı): Drive'daki M3FD_Detection.zip → /content; yoksa gdown ile ÖNCE Drive'a (kalıcı, bir kez) → /content.
#    sha256 doğrula → veri_hazirla.py (K2) /content/data'ya kurar (bölme listeleri paketteki data/splits'ten OKUNUR).
sys.path.insert(0, str(KOK / 'scripts'))
import veri_hazirla as VH                          # yalnız stdlib içe aktarır; sabitler için
M3 = VH.M3FD
DRIVE_ZIP = KOK / 'data' / 'raw' / M3['dosya']
YEREL_ZIP = pathlib.Path('/content') / M3['dosya']
isaret = YEREL_ZIP.with_suffix('.sha256')
if not (YEREL_ZIP.exists() and YEREL_ZIP.stat().st_size == M3['bayt'] and isaret.exists()):
    if not (DRIVE_ZIP.exists() and DRIVE_ZIP.stat().st_size == M3['bayt']):
        DRIVE_ZIP.parent.mkdir(parents=True, exist_ok=True)
        try:
            import gdown
        except ImportError:
            kos([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'])
            import gdown
        print('Drive\'da zip yok → gdown ile Drive\'a indiriliyor (bir kez, ~6.1 GB):', M3['gdrive_id'])
        try:
            gdown.download(id=M3['gdrive_id'], output=str(DRIVE_ZIP), quiet=False, resume=True)
        except Exception as e:
            print('\n' + '=' * 90)
            print('GDOWN BAŞARISIZ:', repr(e)[:400])
            print('Google Drive kotası dolmuş olabilir ("Too many users have viewed or downloaded this file").')
            print('ÇÖZÜM: tarayıcıda şu klasörü aç →', M3['gdrive_klasor'])
            print("        M3FD_Detection.zip'e sağ tıkla → 'Kopyasını oluştur' → kopyayı Drive'ım > yz > "
                  "DDIL-eoir-guvenilirlik-fuzyon > data > raw altına 'M3FD_Detection.zip' adıyla taşı; defteri baştan çalıştır.")
            print('=' * 90)
            raise SystemExit('veri indirilemedi — yukarıdaki adımı uygula')
        assert DRIVE_ZIP.exists() and DRIVE_ZIP.stat().st_size == M3['bayt'], \
            f'indirilen zip boyutu beklenenden farklı ({DRIVE_ZIP.stat().st_size if DRIVE_ZIP.exists() else 0} ≠ {M3["bayt"]}) — kota sayfası inmiş olabilir; yukarıdaki elle kopya adımını uygula'
    print('Drive → /content kopyalanıyor ...'); t0 = time.time()
    shutil.copyfile(DRIVE_ZIP, YEREL_ZIP)
    print(f'kopyalandı ({time.time() - t0:.0f} s); sha256 hesaplanıyor ...')
    h = hashlib.sha256()
    with open(YEREL_ZIP, 'rb') as f:
        for parca in iter(lambda: f.read(1 << 24), b''):
            h.update(parca)
    assert h.hexdigest() == M3['sha256'], f'SHA256 UYUŞMUYOR: {h.hexdigest()} ≠ {M3["sha256"]} — dur, şefe bildir'
    isaret.write_text(f"{h.hexdigest()}  {YEREL_ZIP.name}\n")   # veri_hazirla.py aynı biçimdeki işareti tanır
    print('sha256 OK', h.hexdigest())
if pathlib.Path('/content/splits').exists():
    shutil.rmtree('/content/splits')
shutil.copytree(KOK / 'data' / 'splits', '/content/splits')     # Drive'daki listelere iki oturum aynı anda yazmasın
t0 = time.time()
rc = kos(['python', '-I', 'scripts/veri_hazirla.py', '--kok', '/content/data', '--splits', '/content/splits',
          '--zip', str(YEREL_ZIP), '--adim', 'hepsi', '--bagla', 'copy'])
assert rc == 0, 'veri_hazirla.py başarısız — çıktıyı şefe getir'
beklenen = {'m3fd/sahne/train': 2948, 'm3fd/sahne/val': 420, 'm3fd/lituyum8020/train': 3360,
            'm3fd/lituyum8020/test': 840, 'm3fd_duman/train': 64, 'm3fd_duman/val': 32}
for d, n in beklenen.items():
    m = len(list(pathlib.Path('/content/data', d, 'images_rgb').glob('*.png')))
    assert m == n, f'{d}: {m} görüntü (beklenen {n}, yerel K2 sayımı)'
# bölüm liste imzaları (veri_hazirla .tamam = sha256(id listesi)) yereldeki K2 çıktısıyla BİREBİR aynı olmalı
IMZA = {
    'm3fd/sahne/train': '42dccdcb4dcf23712b9c41a0294ea26d45c68fb10be021045793920bebe4a7de',
    'm3fd/sahne/val': '601065cca201b2631bec4236a1c79be758199f7e111eec1abff8a57aa0d86c17',
    'm3fd/lituyum8020/train': 'af04573490205671721fdf0587f0b6afbcdcbcd9fad0e6348b570a7cbd068fcd',
    'm3fd/lituyum8020/test': 'b86da8ddf34b6c3ff61101b5e115666c021e334ba3303eb68c84f441ddfd6fb3',
    'm3fd_duman/train': '87cd2f3fa08eae9ef48b91872820b3e5166df32772fac6f57d64d0c84d564838',
    'm3fd_duman/val': '6545bb76c72f9a621d74b61942ad0a9588d0113eeddbf69a4e8b7f1644da13d3'}
for d, h in IMZA.items():
    c = pathlib.Path('/content/data', d, '.tamam').read_text().strip()
    assert c == h, f'{d}: liste imzası yerelden farklı ({c[:12]} ≠ {h[:12]}) — bölme farkı, DUR'
print(f'veri hazır, bölme imzaları yerelle aynı ({time.time() - t0:.0f} s) → /content/data')
'''

ORTAK_5 = r'''# 5) KUYRUK — kademeli (aşama kapıları otomatik; ihlalde sonraki aşama BAŞLAMAZ, rc=3)
done = KOK / 'runs' / 'kuyruklar' / f'{AD}.KUYRUK.done'
baslat = KOK / 'runs' / 'kuyruklar' / f'{AD}.baslat.json'
if done.exists():
    print('Bu kuyruk zaten bitmiş/durmuş — tekrar koşulmaz. Damga:\n', done.read_text(encoding='utf-8')[:1500])
    print('→ hücre 5b (devam varsa) ve hücre 6.')
elif baslat.exists():
    print('UYARI: kuyruk önceki bir oturumda BAŞLAMIŞ ama bitmemiş (oturum koptu). → Bu hücreyi geç, 5b (DEVAM) çalışır.')
else:
    t0 = time.time()
    rc = kos(['python', 'orkestra/kuyruk.py', '--kok', '.', 'kos', AD, '--kademeli', '--paralel', '1'])
    print(f'\nkuyruk rc={rc} · süre {(time.time() - t0) / 3600:.2f} sa  (0=hepsi başarılı, 1=başarısız koşum var, 3=aşama kapısında DURDU)')
    if rc == 3:
        print(f'Aşama kapısı İHLAL → results/beklenti-{AD}-asama*.md. Sonraki aşama başlatılmadı. Hücre 6 ile zipla, şefe getir.')
'''

ORTAK_5B_MD = r'''### 5b) DEVAM — oturum koptuysa kendiliğinden devreye girer (normal akışta hiçbir şey yapmaz)
Son kuyruk başlamış ama damgasızsa: ölü koşumlar `rc=96` ile damgalanır (yetim); sonra yeni bir kuyruk adıyla
(`<ad>-devamN`) **yalnız başarıyla bitmemiş satırlar** koşar. Aşama kapısı geçilmiş aşamaların bitmiş satırları
atlanır; satırları bitmiş ama kapısı hiç koşmamış bir aşama varsa kapı önce elle koşturulur (geçmezse DUR).
Bir kuyruk aşama kapısında DURDU ise devam YOK → sonucu zipleyip şefe getir. Beklenti dosyası **bayt bayt aynı** kopyalanır.'''

ORTAK_5B = r'''# 5b) DEVAM
KL = KOK / 'runs' / 'kuyruklar'

def damga(ad):
    p = KL / f'{ad}.KUYRUK.done'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None

devamlar = sorted((p.stem for p in (KOK / 'queues').glob(f'{AD}-devam*.jsonl')), key=lambda a: int(a.rsplit('devam', 1)[1]))
aile = [AD] + devamlar
son = aile[-1]
durdu = [k for k in aile if damga(k) and damga(k).get('durduruldu_asama') is not None]
baslamis = (KL / f'{son}.baslat.json').exists()

def basarili():                        # (varyant, seed) → kuyruk adı  (bu ailenin rc=0 koşumları)
    s = {}
    for d in (KOK / 'runs').glob('*/'):
        c, dn = d / 'config.json', d / '.done'
        if c.exists() and dn.exists():
            cj, dj = json.loads(c.read_text(encoding='utf-8')), json.loads(dn.read_text(encoding='utf-8'))
            if cj.get('kuyruk') in aile and dj.get('rc') == 0:
                s[(cj.get('varyant'), str(cj.get('seed')))] = cj.get('kuyruk')
    return s

def kapi_gecti(k):
    for p in (KOK / 'results').glob(f'beklenti-{AD}*-asama{k}.md'):
        if 'GEÇTİ' in p.read_text(encoding='utf-8').splitlines()[0]:
            return True
    return False

if damga(son) is not None or (son == AD and not baslamis):
    print(f'DEVAM GEREKMİYOR: son kuyruk {son} ' + ('bitmiş.' if damga(son) else 'hiç başlamamış (hücre 5 koşar).') + ' → hücre 6')
elif durdu:
    print(f'Kuyruk(lar) aşama kapısında DURDU: {durdu} → devam YOK. Hücre 6 ile zipla, şefe getir.')
elif not baslamis:
    print(f'{son} yazılmış ama hiç başlatılmamış → şimdi başlatılıyor')
    rc = kos(['python', 'orkestra/kuyruk.py', '--kok', '.', 'kos', son, '--kademeli', '--paralel', '1'])
    print(f'{son} rc={rc}')
else:
    kos(['python', 'orkestra/kosum.py', '--kok', '.', 'durum', '--yetim-damgala'])
    satirlar = [json.loads(l) for l in open(f'queues/{AD}.jsonl', encoding='utf-8') if l.strip() and not l.startswith('#')]
    asamalar = sorted({int(j.get('asama', 3)) for j in satirlar})
    B = basarili()
    kalan, dur = [], False
    for k in asamalar:
        sk = [j for j in satirlar if int(j.get('asama', 3)) == k]
        eksik = [j for j in sk if (j['varyant'], str(j['seed'])) not in B]
        if eksik:
            # ara aşama yarımsa aşamanın TAMAMI yeniden (kapı bütün kollarla koşsun); son aşamada yalnız eksikler
            kalan += eksik if k == asamalar[-1] else sk
            continue
        if k == asamalar[-1] or kapi_gecti(k) or kalan:
            continue
        kuyruklar = {B[(j['varyant'], str(j['seed']))] for j in sk}
        if len(kuyruklar) == 1:            # satırlar bitmiş ama kapı hiç koşmamış → şimdi koştur
            q = kuyruklar.pop()
            rc = kos(['python', 'orkestra/beklenti_kontrol.py', '--kok', '.', '--kuyruk', q, '--asama', str(k)])
            if rc in (2, 3):
                print(f'AŞAMA {k} kapısı GEÇEMEDİ (rc={rc}) → devam YOK; hücre 6, şefe getir.'); dur = True; break
        else:                              # aşama satırları iki kuyruğa bölünmüş → aşamayı yeniden koş (kapı yeni kuyrukta)
            kalan += sk
    if dur:
        pass
    elif not kalan:
        print('kalan koşum yok → hücre 6')
    else:
        YENI = f'{AD}-devam{len(devamlar) + 1}'
        (KOK / 'queues' / f'{YENI}.jsonl').write_text(''.join(json.dumps(j, ensure_ascii=False) + '\n' for j in kalan), encoding='utf-8')
        shutil.copyfile(KOK / 'queues' / f'{AD}.beklenti.json', KOK / 'queues' / f'{YENI}.beklenti.json')
        print(f'{YENI}: {len(kalan)} satır →', [(j['varyant'], j['seed']) for j in kalan])
        t0 = time.time()
        rc = kos(['python', 'orkestra/kuyruk.py', '--kok', '.', 'kos', YENI, '--kademeli', '--paralel', '1'])
        print(f'\n{YENI} rc={rc} · süre {(time.time() - t0) / 3600:.2f} sa')
'''

ORTAK_6 = r'''# 6) Durum + son aşama kural raporu + §6 özel tavan kuralları (bilgi; karar verici replikasyon kapısını şef yerelde koşar) + sonuç zip'i
kos(['python', 'orkestra/kosum.py', '--kok', '.', 'durum'])
kos(['python', 'orkestra/kuyruk.py', '--kok', '.', 'liste'])
aile = sorted(p.stem for p in (KOK / 'queues').glob(f'{AD}*.jsonl'))
son_asama = max(int(json.loads(l).get('asama', 3)) for l in open(f'queues/{AD}.jsonl', encoding='utf-8') if l.strip())
for q in aile:
    if (KOK / 'runs' / 'kuyruklar' / f'{q}.KUYRUK.done').exists():
        kos(['python', 'orkestra/beklenti_kontrol.py', '--kok', '.', '--kuyruk', q, '--asama', str(son_asama)])
for k in range(1, son_asama + 1):
    kos(['python', 'scripts/beklenti_ozel.py', '--kok', '.', '--beklenti', f'queues/{AD}.beklenti.json',
         '--kuyruklar', ','.join(aile + ([] if AD.startswith(('k3-yolo', 'k3-teshis')) else [YOLO_AD])), '--asama', str(k)])
ZIP = KOK / f'{AD}_sonuc.zip'
n = 0
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for d in sorted((KOK / 'runs').glob('*/')):
        c = d / 'config.json'
        if d.name == 'kuyruklar' or not c.exists() or json.loads(c.read_text(encoding='utf-8')).get('kuyruk') not in aile:
            continue
        for p in sorted(d.rglob('*')):
            if p.is_file() and p.suffix not in ('.pt', '.pth', '.tmp'):
                z.write(p, p.relative_to(KOK).as_posix()); n += 1
    for p in sorted((KOK / 'runs' / 'kuyruklar').glob(f'{AD}*')):
        z.write(p, p.relative_to(KOK).as_posix()); n += 1
    for klasor in ('kuyruk', 'sonuclar'):
        for p in sorted((KOK / klasor).glob('*')):
            if p.is_file() and AD in p.name:
                z.write(p, p.relative_to(KOK).as_posix()); n += 1
    for p in (f'env/ortam-colab-{AD}.json', f'env/requirements-colab-{AD}.lock', 'PAKET.json', 'runs/BILDIRIM.log'):
        if (KOK / p).exists():
            z.write(KOK / p, p); n += 1
print(f'{ZIP} yazıldı · {n} dosya · {ZIP.stat().st_size / 1e6:.1f} MB  (best.pt ağırlıkları zip DIŞI, Drive runs/ altında kalır)')
print(f'İNDİR: Drive > yz > DDIL-eoir-guvenilirlik-fuzyon > {ZIP.name} → bilgisayarda WS/colab/gelen/ altına koy (açma, şef açar).')
try:
    from google.colab import files
    files.download(str(ZIP))
except Exception as e:
    print('otomatik indirme olmadı (sorun değil, Drive\'dan indir):', e)
'''


OZEL_KUYRUK_IFADE = "','.join(aile + ([] if AD.startswith(('k3-yolo', 'k3-teshis')) else [YOLO_AD]))"

# PAKET KORUMASI (2026-12-08, şef): k4_h05 Colab'da "kuyruk dosyası yok" hatasıyla düştü — Drive senkronu bitmeden Colab eski
# k3-paket.zip'i (afe1b0ad9c97) görmüştü. Korumalı defterlerde hücre 1'in paket bölümü bununla DEĞİŞİR (ORTAK_1'in geri kalanı aynı):
#  - BEKLENEN_PAKET deftere gömülü; açık paket (KOK/PAKET.json) BEKLENEN değilse ya da onu 'kapsar' listesinde bildirmiyorsa
#    Drive'daki zip'in sürümüne bakılır; zip de uymuyorsa AÇMADAN durulur (eski paket yenisinin üzerine açılmaz).
#  - açıldıktan sonra assert (KOK/'queues'/f'{AD}.jsonl').exists().
#  - 'kapsar': yeni paket, eski bir sürümün kuyruklarını bayt-aynı davranışla içeriyorsa PAKET.json'da bildirir (paket_hazirla.py
#    KAPSAR); o zaman eski sürümü bekleyen defter (k4_h05 → eef690140d51) yeni paketi geri sarmaz.
# Korumasız (eski) defterler ORTAK_1'i aynen kullanır → bayt-aynı.
ORTAK_1_PAKET_ESKI = r'''PAKET = KOK / 'k3-paket.zip'
assert PAKET.exists() or (KOK / 'scripts' / 'rakip_kos.py').exists(), \
    f'{PAKET} bulunamadı. OKU-BENI.md adım 1: k3-paket.zip Drive > yz > DDIL-eoir-guvenilirlik-fuzyon altında olmalı.'
if PAKET.exists():
    with zipfile.ZipFile(PAKET) as z:
        yeni = json.loads(z.read('PAKET.json'))
        eski_yol = KOK / 'PAKET.json'
        eski = json.loads(eski_yol.read_text(encoding='utf-8')) if eski_yol.exists() else {}
        if eski.get('surum') != yeni['surum']:
            z.extractall(KOK)
            print('paket açıldı → sürüm', yeni['surum'], '·', len(yeni['dosyalar']), 'dosya')
        else:
            print('paket zaten açık → sürüm', yeni['surum'])
os.chdir(KOK)
'''
ORTAK_1_PAKET_KORUMALI = r'''PAKET = KOK / '__PAKET_ADI__'
BEKLENEN_PAKET = '__BEKLENEN_PAKET__'   # bu defterin yazıldığı paket sürümü (PAKET.json 'surum')
ESKI_MESAJ = ("Drive'daki {ad} eski (sürüm {s}); Drive senkronu bitmemiş olabilir — Drive web'de dosyanın değiştirilme "
              "saatini kontrol et, birkaç dakika sonra defteri baştan çalıştır")

def _uyumlu(m):
    return m.get('surum') == BEKLENEN_PAKET or BEKLENEN_PAKET in (m.get('kapsar') or [])

_acik_yol = KOK / 'PAKET.json'
_acik = json.loads(_acik_yol.read_text(encoding='utf-8')) if _acik_yol.exists() else {}
if _uyumlu(_acik):
    print('paket zaten açık → sürüm', _acik.get('surum'), '' if _acik.get('surum') == BEKLENEN_PAKET else f'(kapsar {BEKLENEN_PAKET})')
else:
    assert PAKET.exists(), (f'{PAKET} bulunamadı (beklenen sürüm {BEKLENEN_PAKET}). Şefin Drive > yz > DDIL-eoir-guvenilirlik-fuzyon '
                            'altına koyduğu paket bu adla orada olmalı; Drive senkronu bitmemiş olabilir — birkaç dakika sonra defteri baştan çalıştır.')
    with zipfile.ZipFile(PAKET) as z:
        yeni = json.loads(z.read('PAKET.json'))
        if not _uyumlu(yeni):
            print('beklenen paket sürümü:', BEKLENEN_PAKET, "· Drive'daki zip:", yeni.get('surum'), '· açık:', _acik.get('surum'))
            raise SystemExit(ESKI_MESAJ.format(ad=PAKET.name, s=yeni.get('surum')))
        z.extractall(KOK)
        print('paket açıldı → sürüm', yeni['surum'], '·', len(yeni['dosyalar']), 'dosya')
    _acik = json.loads(_acik_yol.read_text(encoding='utf-8'))
os.chdir(KOK)
assert (KOK / 'queues' / f'{AD}.jsonl').exists() and _uyumlu(_acik), ESKI_MESAJ.format(ad=PAKET.name, s=_acik.get('surum'))
print('paket koruması tamam: sürüm', _acik.get('surum'), '· kuyruk', f'queues/{AD}.jsonl', 'var')
'''


def defter(ad, baslik_md, ek_kuyruklar=None, on_kosul=None, paket=None, beklenen_paket=None):
    bas = f"AD = '{ad}'   # bu defterin kuyruğu\nYOLO_AD = '{TABAN_AD}'   # RGB/IR-only tabanlarının kuyruğu (özel kapı)\n"
    h1, h5 = ORTAK_1, ORTAK_5
    if beklenen_paket:  # korumalı defter (2026-12-08): paket bölümü değişir, ORTAK_1'in geri kalanı aynı
        assert paket and ORTAK_1.count(ORTAK_1_PAKET_ESKI) == 1
        h1 = ORTAK_1.replace(ORTAK_1_PAKET_ESKI, ORTAK_1_PAKET_KORUMALI.replace('__PAKET_ADI__', paket)
                             .replace('__BEKLENEN_PAKET__', beklenen_paket))
    if on_kosul:       # yalnız bu defter: hücre 1 sonuna ve hücre 5 başına ön koşul denetimi (diğer defterler bayt-aynı)
        h1 = h1 + "\n" + on_kosul
        h5 = on_kosul + "\n" + ORTAK_5
    h6 = ORTAK_6
    if ek_kuyruklar:   # yalnız bu defter: özel kapı ebeveyn/taban kuyrukları açıkça (diğer defterler bayt-aynı)
        bas += f"EK_KUYRUKLAR = {list(ek_kuyruklar)!r}   # özel kapı (beklenti_ozel) referans kuyrukları: ebeveyn + taban\n"
        assert ORTAK_6.count(OZEL_KUYRUK_IFADE) == 1
        h6 = ORTAK_6.replace(OZEL_KUYRUK_IFADE, "','.join(aile + [q for q in EK_KUYRUKLAR if q not in aile])")
    hucreler = [("markdown", baslik_md),
                ("code", bas + h1),
                ("code", ORTAK_2), ("code", ORTAK_3), ("code", ORTAK_4), ("code", h5),
                ("markdown", ORTAK_5B_MD), ("code", ORTAK_5B), ("code", h6)]
    cells = []
    for tur, kaynak in hucreler:
        c = {"cell_type": tur, "metadata": {}, "source": kaynak.strip("\n").splitlines(keepends=True)}
        if tur == "code":
            c.update({"execution_count": None, "outputs": []})
        cells.append(c)
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


YOLO_MD = """# K3 — Rakip tam koşumları · dual-stream YOLOv8n orta-füzyon + RGB-only + IR-only · kuyruk `k3-yolo-v3`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · rakip: YOLOv11-RGBT @ `9cc2e20` (AGPL-3.0) · M3FD sahne bölmesi.
Kalibrasyon v2 replikasyon kapısı **YEŞİL** (82.50 mAP50; literatür 79.7–81.16 ±1.6). Ayarlar: `cache=False`, `close_mosaic=0`
(Wan checkpoint ayarı; baselines/DIAGNOSIS-calib-2026-12-06.md; close_mosaic kullanıcı kararı 2026-12-06).

| aşama | varyant | seed | ayar | amaç |
|---|---|---|---|---|
| 1 duman | `yolov8_{dual,rgb,ir}_duman` | 0 | m3fd_duman, 2 ep, 320 | yeni bayrak yolu her kolda |
| 2 tam | `yolov8_{rgb,ir,dual}` | 0,1,2 | sahne, 640, **100 ep** | rakip tabanları + bozulma değerlendirmesi (epoch 100: kullanıcı kararı 2026-11-26) |

Kapılar `kuyruk.py kos --kademeli` içinde otomatik (`queues/k3-yolo-v3.beklenti.json`, koşumdan önce yazıldı).
**Tahmini süre:** ≈ 8–9 L4-saat. Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
CFT ikinci defterde (`k3_cft.ipynb`) — ikinci sekmede aynı anda çalıştır.
"""

CFT_MD = """# K3 — Rakip koşumu · CFT (Cross-Modality Fusion Transformer) · kuyruk `k3-cft-v2` (yalnız tam koşumlar)

DDIL EO/IR · Colab Pro, **NVIDIA L4** · rakip: DocF/multispectral-object-detection @ `fb591c9` (AGPL-3.0) ·
yolov5l + 3×transformer füzyon, ön-eğitim `yolov5l.pt` (README), 640, batch 16, **100 epoch**.

| aşama | varyant | seed | ayar | not |
|---|---|---|---|---|
| 3 tam | `cft` | 0, 1, 2 | sahne, 640, **100 ep** | YOLO kollarıyla eşit epoch (kullanıcı kararı 2026-12-07, bütçe 45 L4-sa) |

Duman ve ön-uçuş `k3-cft` kuyruğunda 2026-12-06'da GEÇERLİ koştu (val 21.0/20.8 @6 ep); kuyruk yalnız bütçe kapısında (157 s/epoch > 156) durmuştu → tekrar edilmez.
Val kapısı mekanik + patoloji/tavan; CFT replikasyonu (68.2 ±2) K5'te testte okunur.

**Tahmini süre:** ≈ 13,6 L4-saat (koşum başına ≈4,5 sa). Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
`k4_h01.ipynb` ile aynı anda ikinci sekmede çalıştırılabilir.
"""

H01_MD = """# K4 · H01 — Modalite-dropout eğitimi (p_d = 0.30) · kuyruk `k4-h01`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H01.md` (KULLANICI ONAYI 2026-12-07) · ebeveyn `yolov8_dual`
(ön-eğitimsiz YOLOv8n orta-füzyon, sahne 100 ep, `cache=False`, `close_mosaic=0`; k3-yolo-v3 koşumları).

**Değişen tek şey:** eğitimde her ön-işlenmiş (mozaik sonrası) görüntüde bağımsız olarak %15 olasılıkla RGB kanalları (0:3),
%15 olasılıkla IR kanalı (3) sıfırlanır; ikisi birden asla. Değerlendirme, mimari (4.362.434 parametre), hiperparametreler,
epoch, seed kümesi {0,1,2} ve best.pt seçimi ebeveynle aynı. Kod: `variants/h01_modality_dropout/egit.py`
(`MDTrainer`, yalnız `preprocess_batch`), kol `scripts/rakip_kos.py --rakip yolov8_dual_md`.
**Beklenen:** karartma ort. Δ +5…+13, DDIL ort. Δ +2.5…+8.5, temiz Δ −1.0…+0.5 (taban 3-seed ortalamalarına göre).

| aşama | varyant | seed | ayar | kapı (`queues/k4-h01.beklenti.json`, koşumdan önce yazıldı) |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_md_duman` | 0 | m3fd_duman, 2 ep, 320 | mekanik: çalışıyor, param 4.362.434, metrik sonlu |
| 2 ön-uçuş = s0 tam | `yolov8_dual_md` | 0 | sahne, 640, **100 ep** | **s0 kapısı:** karartma ort. ≥ 16.47 (taban s0 13.47 + 3.0), temiz ∈ [31.26, 36.26], tavanlar (a)–(e) yok |
| 3 tam | `yolov8_dual_md` | 1, 2 | sahne, 640, 100 ep | tavanlar + mekanik |

s0 kapısı geçilemezse kuyruk **DURUR** (rc=3), s1/s2 koşmaz (kart: ÖLDÜR, n=1) — ≈1 L4-sa'te biter.
**Tahmini süre:** ≈ **3 L4-saat** (s0 ≈ 1.0 + s1/s2 ≈ 1.9 + kurulum/duman ≈ 0.2).
**CFT ile paralel ikinci sekme:** `k3_cft.ipynb` ile aynı anda, AYRI bir Colab oturumunda (ayrı L4) çalıştırılabilir; iki oturum
aynı Drive klasörünü paylaşır ama farklı kuyruk adları ve koşum klasörleri yazar. Paket sürümü değiştiyse hücre 1 paketi
açar; değişen dosyalar CFT yolunu etkilemez (`rakip_kos.py` mevcut kollarda bayt düzeyinde aynı davranır).
Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

H02_MD = """# K4 · H02 — Uzamsal (konum başına) güvenilirlik kapısı · kuyruk `k4-h02`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H02.md` (ön koşul H01 TUT: sağlandı, `results/tahlil-tur1.md`) ·
ebeveyn **H01** `yolov8_dual_md` (modalite-dropout p_d = 0.30; k4-h01 koşumları `20261207-044840/054530/064208`).

**Değişen tek şey:** orta-füzyon modelinin P3/P4/P5 `Concat`'leri (katman 21/22/23) `Concat(w_rgb ⊙ F_rgb, w_ir ⊙ F_ir)` kapısıyla
değişir; `[w_rgb, w_ir] = 2·σ(Conv1×1(SiLU(Conv3×3(Concat(F_rgb, F_ir)))))`, konum başına harita, son 1×1 sıfır başlangıçlı
(başlangıçta w ≡ 1 → ağ H01 ile bit-eşit; her koşumda eğitim başında sınanır). Eğitim (H01 modalite-dropout'u dahil, aynı maskeler),
değerlendirme, hiperparametreler, epoch, seed kümesi {0,1,2} H01 ile aynı. Parametre 4.362.434 → **4.491.608** (+%3).
Kod: `variants/h02_spatial_gate/` (`egit.py` KapiTrainer, `degerlendir.py` → ek çıktı `degerlendirme/kapi_ozet.json`),
kol `scripts/rakip_kos.py --rakip yolov8_dual_kapi`.
**Beklenen (H01'e göre):** paket ort. Δ +1…+5, DDIL ort. Δ 0…+3.5, temiz Δ −1.0…+0.5.

| aşama | varyant | seed | ayar | kapı (`queues/k4-h02.beklenti.json`, koşumdan önce yazıldı) |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_kapi_duman` | 0 | m3fd_duman, 2 ep, 320 | mekanik: çalışıyor, param 4.491.608, özdeşlik farkı 0 |
| 2 ön-uçuş = s0 tam | `yolov8_dual_kapi` | 0 | sahne, 640, **100 ep** | **s0 kapısı (H01 s0'a göre):** DDIL ≥ 24.96 (+0.5), paket ort. > 22.30, temiz ∈ [33.28, 38.28], tavanlar yok, epoch ≤ 46.1 s |
| 3 tam | `yolov8_dual_kapi` | 1, 2 | sahne, 640, 100 ep | mekanik; Δ̄ tavanları hücre 6'daki özel kapıda (ebeveyn k4-h01 + taban k3-yolo-v3) |

s0 kapısı geçilemezse kuyruk **DURUR** (rc=3), s1/s2 koşmaz (kart: ÖLDÜR, n=1) — ≈1.1 L4-sa'te biter.
**Tahmini süre:** ≈ **3.1 L4-saat** (s0 ≈ 1.0 + s1/s2 ≈ 2.0 + kurulum/duman ≈ 0.2; kapı ek yükü yerel dumanda ≈ +%7 gecikme).
**CFT ile paralel ikinci sekme:** `k3_cft.ipynb` ile aynı anda, AYRI bir Colab oturumunda (ayrı L4) çalıştırılabilir; farklı kuyruk adları ve
koşum klasörleri yazar. Hücre 1 yeni paket sürümünü açar: yalnız EKLEME (H02 dosyaları, k4-h02 kuyruğu, bu defter) ve `rakip_kos.py`'ye yeni
kol; mevcut kollar (cft dahil) bayt düzeyinde aynı davranır, `rakip_degerlendir.py` ve baselines/ değişmedi.
Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

H04_ON_KOSUL = r'''# H04 ÖN KOŞULU (yalnız bu defter): beklenti dosyası CFT taban (k3-cft-v2) sonuçlarından FORMÜLLE üretilir.
# Dosya yoksa ŞEF'in pinli üreticisi (queues/uret_k4_h04_beklenti.py, formül H04 kartında sabit) burada, Drive'daki CFT
# koşumları üzerinde, k4-h04'ün HİÇBİR koşumu yokken bir kez koşulur (2026-12-07 kullanıcı kararı: CFT biter bitmez H04
# gece başlasın). Üretici 3 CFT seed'i rc=0 değilse ya da k4-h04 koşumu varsa DURUR (rc 2) → kuyruk başlamaz.
BEKLENTI = KOK / 'queues' / f'{AD}.beklenti.json'
if not BEKLENTI.exists():
    print('queues/' + BEKLENTI.name + ' yok → CFT taban sonuçlarından üretiliyor (uret_k4_h04_beklenti.py)...')
    _rc = kos([sys.executable, 'queues/uret_k4_h04_beklenti.py', '--kok', '.'])
    if _rc != 0 or not BEKLENTI.exists():
        raise SystemExit(f"DUR: beklenti üretilemedi (rc {_rc}). Büyük olasılıkla k3-cft-v2'nin 3 seed'i henüz bitmedi "
                         '(k3_cft.ipynb sekmesine bak). CFT bitince bu defteri baştan çalıştır. Kuyruk BAŞLATILMADI, L4 harcanmadı.')
    print('beklenti üretildi (ön-kayıt: k4-h04 koşumu yokken):', BEKLENTI)
_tb = json.loads(BEKLENTI.read_text(encoding='utf-8')).get('taban', {})
_eksik = [r for r in _tb.get('run_id', {}).values() if not (KOK / 'runs' / r / 'egitim' / 'weights' / 'best.pt').exists()]
if not _tb.get('run_id') or _eksik:
    raise SystemExit(f'DUR: CFT taban best.pt Drive\'da yok: {_eksik or "beklenti.taban.run_id boş"} '
                     '(beklenen runs/<id>/egitim/weights/best.pt). Şefe haber ver. Kuyruk BAŞLATILMADI.')
print('H04 ön koşulu tamam: beklenti var · taban best.pt\'leri Drive\'da:', _tb['run_id'])
'''

H04_MD = """# K4 · H04 — CFT'ye modalite-dropout ince ayarı (genellik testi) · kuyruk `k4-h04`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H04.md` (KULLANICI KARARI 2026-12-07) · başlangıç ağırlıkları = CFT taban
(`k3-cft-v2`, aynı seed) `egitim/weights/best.pt`. **Önce k3-cft-v2'nin 3 seed'i bitmiş olmalı** (beklenti dosyası yoksa defter onu CFT sonuçlarından formülle kendisi üretir; CFT bitmemişse durur)
(yoksa hücre 1 DURUR; kuyruk başlamaz).

**İki kol, tek fark:** Kol A `cft_ft20_md` eğitim yükleyicisinden çıkan her (mozaik sonrası) görüntüde %15 RGB (kanal 0:3), %15 IR (3:6)
sıfırlar (ikisi birden asla); Kol B `cft_ft20` (karar ebeveyni) aynı betik, dropout yok. İkisi de taban best.pt'den **20 epoch** ince ayar
(hyp.scratch değişmez, `--noautoanchor` + anchor koruma, aynı batch dizisi), birincil ağırlık = **son epoch** (`last.pt`); repo-fitness
`best.pt` ikincil (yalnız kopyalanır). Değerlendirme CFT kolunun aynı boru hattı (temiz + 8 bozulma). Kod: `variants/h04_cft_finetune/`.
**Beklenen (Δ̄ A−B):** karartma ort. +4…+12, DDIL +2.5…+8, temiz −2.0…+0.5.

| aşama | varyant | seed | ayar | kapı (`queues/k4-h04.beklenti.json`, CFT taban sonuçlarından formülle, koşumdan önce) |
|---|---|---|---|---|
| 1 duman | `cft_ft20_md_duman`, `cft_ft20_duman` | 0 | m3fd_duman, 2 ep, 320 | mekanik, param, iki kol farklı |
| 2 ön-uçuş | `cft_ft20_md`, `cft_ft20` | 0 | sahne, 640, **20 ep** | **s0 kapısı:** Δ_s0 karartma ≥ +2.0, Δ_s0 temiz ≥ −2.0, tavanlar yok, temiz(B_s0) ≥ taban s0 − 3.0, epoch oranı ≤ 1.5 |
| 3 tam | `cft_ft20_md`, `cft_ft20` | 1, 2 | sahne, 640, 20 ep | her satır eğitimden önce s0 eşli kapısını sınar (`--on-kapi`); Δ̄ tavanları hücre 6'da |

s0 kapısı geçilemezse s1/s2 **eğitilmez**: yerleşik kapı İHLAL ise kuyruk durur (rc=3); eşli kural İHLAL ise aşama-3 satırları saniyeler
içinde `rc=3` ile çıkar (`ON_KAPI_IHLAL.json`, 0 L4). Her iki durumda da sonucu hücre 6 ile zipleyip şefe getir.
**Tahmini süre:** ≈ **6.8 L4-saat** (kurulum 0.3 + duman 0.2 + s0 iki kol ≈ 2.1 + s1/s2 dört koşum ≈ 4.2; kart tavanı 7.0).
s0 kapısında durursa ≈ 2.6. **Drive:** koşum başına `last.pt` + `best.pt` (≈ 2 × 0.41 GB) → toplam ≈ 6.6 GB boş yer gerekir.
Tek L4, paralel yok. Hücre 1 yeni paket sürümünü açar: yalnız EKLEME (H04 dosyaları, k4-h04 kuyruğu + üretici, bu defter) ve
`beklenti_ozel.py`'ye geriye uyumlu yeni kural türleri; `rakip_kos.py`, `rakip_degerlendir.py`, baselines/ ve diğer defterler değişmedi.
Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

H05_MD = """# K4 · H05 — Modalite-dropout'a dilim (blok) modu, eşit bütçe · kuyruk `k4-h05`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H05.md` (kullanıcı onayı gerekmez; ONCELIK tur 3) · ebeveyn **H01**
`yolov8_dual_md` (modalite-dropout p_d = 0.30; k4-h01 koşumları `20261207-044840/054530/064208`). H02'nin kapısı YOK.

**Değişen tek şey:** H01'in AYNI u çekilişiyle bozulan görüntülerin yarısında (RGB: 0.075 ≤ u < 0.15, IR: 0.225 ≤ u < 0.30) tam
sıfırlama yerine o modalitenin rastgele kare-blok ızgarası kısmen sıfırlanır (hücre c ∈ {32, 48, 64} px, rastgele faz, hücre başına
Bernoulli(q), q ~ U(0.2, 0.6)). Toplam bozma 0.30, temiz 0.70, RGB/IR dengesi, mimari (4.362.434 parametre), hiperparametreler, epoch,
seed kümesi {0,1,2}, best.pt seçimi ve değerlendirme H01 ile aynı. Eğitim kodu değerlendirme bozulma üreticisini (`scripts/bozulma.py`)
içe aktarmaz. Kod: `variants/h05_slice_dropout/egit.py` (`DilimTrainer`, yalnız `preprocess_batch`), kol
`scripts/rakip_kos.py --rakip yolov8_dual_md_dilim`.
**Beklenen (H01'e göre, Δ̄):** paket ort. +0.5…+4.5 (ana metrik), karartma ort. −2.0…+0.5, DDIL −0.75…+2.5, temiz −1.0…+0.5.

| aşama | varyant | seed | ayar | kapı (`queues/k4-h05.beklenti.json`, koşumdan önce yazıldı) |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_md_dilim_duman` | 0 | m3fd_duman, 2 ep, 320 | mekanik: çalışıyor, param 4.362.434, blok modu devrede (md_* sayaçları) |
| 2 ön-uçuş = s0 tam | `yolov8_dual_md_dilim` | 0 | sahne, 640, **100 ep** | **s0 kapısı (H01 s0'a göre):** paket ort. ≥ 23.10 (+0.8), karartma ort. ≥ 23.62 (−3), temiz ≥ 33.28 (−2), tavanlar (a)–(f) yok, epoch ≤ 38.4 s |
| 3 tam | `yolov8_dual_md_dilim` | 1, 2 | sahne, 640, 100 ep | mekanik + tavan (a); Δ̄ tavanları ve öldürme kuralları hücre 6'daki özel kapıda (ebeveyn k4-h01 + taban k3-yolo-v3) |

s0 kapısı geçilemezse kuyruk **DURUR** (rc=3), s1/s2 koşmaz (kart: ÖLDÜR, n=1; tavan bayrağında İNCELE) — ≈1.2 L4-sa'te biter.
**Tahmini süre:** ≈ **3.1 L4-saat** (kurulum/duman ≈ 0.2 + s0 ≈ 0.95 + s1/s2 ≈ 1.9; kart tavanı 3.3). Tek L4, paralel yok.
Hücre 1 yeni paket sürümünü açar: yalnız EKLEME (H05 dosyaları, k4-h05 kuyruğu, bu defter), `rakip_kos.py`'ye yeni kol ve
`beklenti_ozel.py`'ye yeni kural türü (`esli_fark_fark`); mevcut kollar ve kural türleri bayt düzeyinde aynı davranır,
`rakip_degerlendir.py` ve baselines/ değişmedi. Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

PAKET_KORUMA_MD = """
**Paket koruması (2026-12-08):** hücre 1, deftere gömülü paket sürümünü (`BEKLENEN_PAKET`) Drive'daki `{paket}` ile karşılaştırır;
Drive senkronu bitmemişse ya da paket eskiyse açmadan durur ("Drive'daki … eski (sürüm …)"): Drive web'de dosyanın değiştirilme saatine
bak, birkaç dakika sonra defteri baştan çalıştır. L4 harcanmaz."""

H02B_MD = """# K4 · H02-tamamlama — H02 s1, s2 (karar DEĞİŞMEZ) · kuyruk `k4-h02b`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H02.md` (karar **ÖLDÜR, n = 1**, `results/tahlil-H02.md`; bu kuyruk kararı
değiştirmez) · ONCELIK "TUR 3+ KEŞİF PORTFÖYÜ" K.7: H06'nın etkileşim hücresi (I_kapı) ve H09'un n = 3 tanı modeli için H02 kolunu
3 seed'e tamamlar. Satırlar `k4-h02.jsonl`'ün duman ve s1/s2 satırlarıyla **komut, kural ve zaman sınırı bakımından birebir aynı**
(s0 zaten var: `runs/20261208-051836_yolov8_dual_kapi_s0`). Kod değişmedi: `scripts/rakip_kos.py --rakip yolov8_dual_kapi`.

| aşama | varyant | seed | ayar | kapı (`queues/k4-h02b.beklenti.json`, koşumdan önce yazıldı) |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_kapi_duman` | 0 | m3fd_duman, 2 ep, 320 | mekanik: yeni pakette kol çalışıyor, param 4.491.608, özdeşlik farkı 0 |
| 3 tam | `yolov8_dual_kapi` | 1, 2 | sahne, 640, **100 ep** | yalnız patoloji (sonlu, seed'ler farklı, param, özdeşlik, kapı kancası, epoch süresi); tavanlar hücre 6'daki özel kapıda |

Yön/büyüklük kuralı YOK (karar değişmez). **Tahmini süre:** ≈ **2.1 L4-saat** (duman ≈ 0.1 + s1/s2 ≈ 2 × 1.0).
**L4 sırası (şef):** H05 → **H02b** → H07 → H06. Tek L4, paralel yok.
Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

H06_ON_KOSUL = r'''# H06 ÖN KOŞULU (yalnız bu defter): beklenti dosyası H05 sonuçlarından FORMÜLLE üretilir (kart H06 's0 kapısı': ebeveyn
# H05 s0 değerleri kuyruk yazılırken formülle girer). Dosya yoksa pinli üretici (queues/uret_k4_h06_beklenti.py) burada, Drive'daki
# H05 koşumları üzerinde, k4-h06'nın HİÇBİR koşumu yokken bir kez koşulur. Üretici H05'in 3 seed'i rc=0 değilse, H05 özel kapısı
# İHLAL ise ya da k4-h06 koşumu varsa DURUR → kuyruk başlamaz, L4 harcanmaz.
BEKLENTI = KOK / 'queues' / f'{AD}.beklenti.json'
if not BEKLENTI.exists():
    print('queues/' + BEKLENTI.name + ' yok → H05 sonuçlarından üretiliyor (uret_k4_h06_beklenti.py)...')
    _rc = kos([sys.executable, 'queues/uret_k4_h06_beklenti.py', '--kok', '.'])
    if _rc != 0 or not BEKLENTI.exists():
        raise SystemExit(f"DUR: beklenti üretilemedi (rc {_rc}). Büyük olasılıkla k4-h05'in 3 seed'i henüz bitmedi ya da H05 "
                         'özel kapısı geçmedi (çıktıya bak). Şefe haber ver. Kuyruk BAŞLATILMADI, L4 harcanmadı.')
    print('beklenti üretildi (ön-kayıt: k4-h06 koşumu yokken):', BEKLENTI)
print('H06 ön koşulu tamam: beklenti var →', BEKLENTI)
'''

H06_MD = """# K4 · H06 — Dilim dropout + uzamsal kapı (H05 + H02 kapısı) · kuyruk `k4-h06`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H06.md` · ebeveyn **H05** `yolov8_dual_md_dilim` (k4-h05, 3 seed).
**Önce k4-h05'in 3 seed'i bitmiş ve şef H05 tahlilini görmüş olmalı** (beklenti dosyası yoksa defter onu H05 sonuçlarından formülle
kendisi üretir; H05 bitmemişse ya da H05 özel kapısı İHLAL ise DURUR).

**Değişen tek şey:** katman 21/22/23 `Concat` → H02'nin `UzamsalKapiConcat`'i (gizli 16, son 1×1 sıfır → başlangıçta w ≡ 1, ağ H05 ile
aynı fonksiyonu hesaplar). Eğitim artırımı (H05'in dilim dropout'u: aynı u çekilişi, aynı blok RNG'si), hiperparametreler, epoch, seed
kümesi {0,1,2}, best.pt seçimi ve değerlendirme H05 ile aynı. Parametre 4.491.608. Kod: `variants/h06_slice_gate/egit.py`
(H02 ve H05 modülleri içe aktarılır), kol `scripts/rakip_kos.py --rakip yolov8_dual_md_dilim_kapi`.
**Beklenen (H05'e göre, Δ̄):** paket ort. −3.0…+3.5 (ana metrik), temiz −1.0…+0.5; keşif: mekanizma oranı P3 0.45…0.95, I_kapı +1…+8.

| aşama | varyant | seed | ayar | kapı (`queues/k4-h06.beklenti.json`, H05 sonuçlarından formülle, koşumdan önce) |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_md_dilim_kapi_duman` | 0 | m3fd_duman, 2 ep, 320 | mekanik, param 4.491.608, md sayımı H05 dumanıyla aynı |
| 2 ön-uçuş = s0 tam | `yolov8_dual_md_dilim_kapi` | 0 | sahne, 640, **100 ep** | **yalnız patoloji:** Δ_s0 temiz ≥ −3.0, epoch ve gecikme ≤ 1.5 × H05 s0, tavanlar yok, md sayımı H05 s0 ile aynı |
| 3 tam | `yolov8_dual_md_dilim_kapi` | 1, 2 | sahne, 640, 100 ep | mekanik + tavanlar; Δ̄ ve öldürme kuralları hücre 6'daki özel kapıda (ebeveyn k4-h05, H02 hücresi k4-h02/k4-h02b, taban k3-yolo-v3) |

Paket ya da DDIL yönü kapıyı DURDURMAZ (keşif kartı). **Tahmini süre:** ≈ **3.3 L4-saat** (kart tavanı 3.6).
**L4 sırası (şef):** H05 → H02b → H07 → **H06**. Tek L4, paralel yok.
Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

H07_MD = """# K4 · H07 — Baskınlığın nedensel testi: yalnız RGB dalı COCO başlatmalı · kuyruk `k4-h07`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H07.md` (**KULLANICI ONAYLI**) · 2×2 tasarım: başlatma {sıfırdan, RGB-COCO} ×
dropout {yok, p_d 0.30}. Sıfırdan hücreleri var (taban `yolov8_dual`, H01 `yolov8_dual_md`).

**Değişen tek şey:** dual YOLOv8n'nin RGB dalı (yaml katman 2–10) COCO `yolov8n.pt`'nin `model.0–8` tensörleriyle (BN dahil) başlatılır;
ağırlık sha256 ile **pinli** (`f59b3d83…`, paket içinde; yoksa GitHub ultralytics/assets'ten indirilip doğrulanır). IR dalı, füzyon, baş,
hiperparametreler, epoch (100), seed {0,1,2} ebeveynle aynı. **Kol N** `yolov8_dual_rgbcoco` (dropout yok, ebeveyn taban), **Kol D**
`yolov8_dual_rgbcoco_md` (H01 dropout'u, ebeveyn H01), **tanı kolu** `yolov8_rgb_coco` (RGB-only, standart COCO aktarımı; karar dışı).
Kod: `variants/h07_dominance_rgbcoco/`. Birincil keşif ölçüsü ΔK (kapanma asimetrisi), manipülasyon kontrolü ΔD (baskınlık endeksi);
temiz/DDIL kazancı katkı diye yazılmaz.

| aşama | varyant | seed | ayar | kapı (`queues/k4-h07.beklenti.json`, koşumdan önce yazıldı) |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_rgbcoco{,_md}_duman`, `yolov8_rgb_coco_duman` | 0 | m3fd_duman, 2 ep, 320 | mekanik, ağırlık pin'i, yüklenen tensör sayısı |
| 2 ön-uçuş | `yolov8_dual_rgbcoco` | 0 | sahne, 640, **100 ep** | **N_s0 patoloji:** temiz ≥ 30.26, epoch ≤ 38.55 s, tavan (a)(c), yükleme 150 tensör |
| 3 tam | `yolov8_dual_rgbcoco` 1, 2 · `yolov8_rgb_coco` 0, 1, 2 | | sahne, 640, 100 ep | mekanik + tavan (a)(c) |
| 4 Kol D | `yolov8_dual_rgbcoco_md` | 0, 1, 2 | sahne, 640, 100 ep | **her satırda ön-kapı:** kayma yoksa Kol D KOŞMAZ (ΔD_s0 ≤ −0.05 ya da n = 3'te ΔD̄ ≤ −0.10); s1/s2 ayrıca D_s0 patolojisi |

Manipülasyon kapısı tutmazsa Kol D satırları saniyeler içinde `rc=3` ile çıkar (`ON_KAPI_IHLAL.json`, 0 L4) — bu bir sonuçtur
(kart etiketi MANİPÜLASYON BAŞARISIZ), arıza değil; hücre 6 ile zipleyip şefe getir.
**Tahmini süre:** ≈ **7.8 L4-saat** (duman ≈ 0.15 + Kol N 3 × 0.95 + tanı 3 × 0.64 + Kol D 3 × 0.95; kart tavanı 8.5);
Kol D atlanırsa ≈ **4.9**. **L4 sırası (şef):** H05 → H02b → **H07** → H06. Tek L4, paralel yok.
Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

H05B_MD = """# K4 · H05-tamamlama — H05 s1, s2 (karar DEĞİŞMEZ) · kuyruk `k4-h05b`

DDIL EO/IR · Colab Pro, **NVIDIA L4** · kart `hypotheses/H05.md` (karar **ÖLDÜR (vi), n = 1**, `results/tahlil-H11-d1.md`; bu kuyruk kararı
değiştirmez) · tetik `hypotheses/BUDAMA.md` §2 madde 1 (geri dönüş koşulu: H11 d2'de "dolgu biçimi sonucu çevirir" 3 seed'li çiftte durmadı).
Amaç: sıfır-dolgu imzası bulgusunun **n = 3** tekrarı (s1/s2 ağırlıkları sonra yerelde H11 dolgu ek değerlendirmesine girer).
Satırlar `k4-h05.jsonl`'ün duman ve s1/s2 satırlarıyla **komut, satır kuralı ve zaman sınırı bakımından birebir aynı**
(s0 zaten var: `runs/20261208-100019_yolov8_dual_md_dilim_s0`). Kod değişmedi: `scripts/rakip_kos.py --rakip yolov8_dual_md_dilim`.

| aşama | varyant | seed | ayar | kapı (`queues/k4-h05b.beklenti.json`, koşumdan önce yazıldı) |
|---|---|---|---|---|
| 1 duman | `yolov8_dual_md_dilim_duman` | 0 | m3fd_duman, 2 ep, 320 | k4-h05 duman kuralları aynen (param, blok modu sayaçları) |
| 2 tam | `yolov8_dual_md_dilim` | 1 | sahne, 640, **100 ep** | **yalnız patoloji:** NaN, temiz ≥ 33.27 (H01 s1 − 3), epoch ≤ 75 s, param, md sayaçları → ihlalde s2 başlamaz |
| 3 tam | `yolov8_dual_md_dilim` | 2 | sahne, 640, 100 ep | patoloji + tavan (a); Δ̄ tavanları hücre 6'daki özel kapıda (bilgi) |

Sonucun yönü DURDURMAZ. **Tavan (b) (Δ̄ paket > +8) bu kuyrukta UYARI** (teşhis kapalı: sıfır-imza, tahlil-H11-d1) — aşılması beklenen sonuçtur.
**Tahmini süre:** ≈ **2.2 L4-saat** (kurulum/veri ≈ 0.2 + duman ≈ 0.1 + s1/s2 ≈ 2 × 0.95). **L4 sırası:** H07 bittikten SONRA. Tek L4, paralel yok.
Paket `k4c-paket.zip` = k4b + yalnız EKLEME (k4-h05b kuyruğu, beklenti üreticisi, bu defter); `bozulma.py`/`rakip_degerlendir.py` k4b'deki
(H01/H05 s0'ı ölçen) sürüme pinli. H07 oturumu sürerken açılması H07'yi etkilemez (k4b dosyaları bayt-aynı, PAKET.json `kapsar` k4b).
Sekmeyi açık tut; oturum koparsa baştan **Tümünü çalıştır** (hücre 5b devam ettirir).
"""

# Yeni paket (2026-12-08, K4b): k3-paket.zip'e DOKUNULMAZ (k4_h05 onu, sürüm eef690140d51 ile kullanır). H02b/H06/H07 K4B_PAKET'i kullanır.
# 2026-12-09 (K4c): k4b-paket.zip'e de DOKUNULMAZ (k4_h02b/k4_h07/k4_h06 sürüm 545b129aeffd'ye bağlı; sürüm SABİT yazıldı → bu defterler
# bayt-aynı kalır). Yeni defter k4_h05b YENI_PAKET = k4c-paket.zip (paket_hazirla.py; KAPSAR eef690140d51 + 545b129aeffd).
ESKI_PAKET, ESKI_PAKET_SURUM = "k3-paket.zip", "eef690140d51"
K4B_PAKET, K4B_SURUM = "k4b-paket.zip", "545b129aeffd"
YENI_PAKET = "k4c-paket.zip"


def yeni_paket_surumu():
    """paket_hazirla.py ile AYNI hesap (colab/ hariç içerik özeti) → defterlere gömülür; paket_hazirla zip'te tekrar doğrular."""
    sys.path.insert(0, str(BURADA))
    import paket_hazirla
    return paket_hazirla.surum_hesapla(paket_hazirla.topla(defterler=False))


if __name__ == "__main__":
    yeni_surum = yeni_paket_surumu()
    print("yeni paket", YENI_PAKET, "sürüm", yeni_surum)
    for dosya, ad, md, ek, pk in (("k3_baseline.ipynb", YOLO_AD, YOLO_MD, None, None), ("k3_cft.ipynb", "k3-cft-v2", CFT_MD, None, None),
                              ("k4_h01.ipynb", "k4-h01", H01_MD, None, None),
                              ("k4_h02.ipynb", "k4-h02", H02_MD, ["k4-h01", TABAN_AD], None),
                              ("k4_h04.ipynb", "k4-h04", H04_MD, ["k3-cft-v2"], None),
                              ("k4_h05.ipynb", "k4-h05", H05_MD + PAKET_KORUMA_MD.format(paket=ESKI_PAKET), ["k4-h01", TABAN_AD],
                               (ESKI_PAKET, ESKI_PAKET_SURUM)),
                              ("k4_h02b.ipynb", "k4-h02b", H02B_MD + PAKET_KORUMA_MD.format(paket=K4B_PAKET),
                               ["k4-h02", "k4-h01", TABAN_AD], (K4B_PAKET, K4B_SURUM)),
                              ("k4_h07.ipynb", "k4-h07", H07_MD + PAKET_KORUMA_MD.format(paket=K4B_PAKET), None, (K4B_PAKET, K4B_SURUM)),
                              ("k4_h06.ipynb", "k4-h06", H06_MD + PAKET_KORUMA_MD.format(paket=K4B_PAKET),
                               ["k4-h05", "k4-h02", "k4-h02b", "k4-h01", TABAN_AD], (K4B_PAKET, K4B_SURUM)),
                              ("k4_h05b.ipynb", "k4-h05b", H05B_MD + PAKET_KORUMA_MD.format(paket=YENI_PAKET),
                               ["k4-h05", "k4-h01", TABAN_AD], (YENI_PAKET, yeni_surum))):
        on = H04_ON_KOSUL if ad == "k4-h04" else (H06_ON_KOSUL if ad == "k4-h06" else None)
        nb = defter(ad, md, ek, on, *(pk or (None, None)))
        (BURADA / dosya).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        # sözdizimi denetimi
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), dosya, "exec")
        print("yazıldı:", BURADA / dosya, len(nb["cells"]), "hücre")
