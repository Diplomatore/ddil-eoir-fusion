# K4 tur 1 tahlili (H01): görülmüş-sahne (train420) ve yerel sahne/val temiz yeniden değerlendirmesi. Yalnız temiz, GTX 1650.
# best.pt'ler Drive'dan cache/analysis/agirlik/<run_id>.pt olarak kopyalanır. TEST KÜMESİNE DOKUNMAZ.
cd "<WS>"
export PYTHONIOENCODING=utf-8
PY=env/.venv/Scripts/python.exe
A=cache/analysis/agirlik
for id in 20261207-044840_yolov8_dual_md_s0 20261207-054530_yolov8_dual_md_s1 20261207-064208_yolov8_dual_md_s2 20261206-170559_yolov8_dual_s1 20261206-192142_yolov8_dual_s2; do
  $PY scripts/rakip_degerlendir.py --rakip yolov8_dual --repo baselines/yolov11rgbt --agirlik $A/$id.pt --bolum-dir cache/analysis/train420 --senaryolar temiz --gecikme-n 5 --cikti cache/analysis/eval/train420_$id
done
# yerel yeniden değerlendirme (Colab metrics.json ile tutarlılık; değerlendirme hatası dışlama)
for id in 20261207-054530_yolov8_dual_md_s1 20261206-170559_yolov8_dual_s1; do
  $PY scripts/rakip_degerlendir.py --rakip yolov8_dual --repo baselines/yolov11rgbt --agirlik $A/$id.pt --bolum-dir data/m3fd/sahne/val --senaryolar temiz,ir_karartma --gecikme-n 5 --cikti cache/analysis/eval/sahneval_yerel_$id
done
echo BITTI
