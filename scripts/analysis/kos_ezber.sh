cd "<WS>"
export PYTHONIOENCODING=utf-8
PY=env/.venv/Scripts/python.exe
A=cache/analysis/agirlik
for r in 20261206-145017_yolov8_dual_s0:yolov8_dual 20261206-133058_yolov8_rgb_s0:yolov8_rgb 20261206-141059_yolov8_ir_s0:yolov8_ir; do
  id=${r%%:*}; rk=${r##*:}
  $PY scripts/rakip_degerlendir.py --rakip $rk --repo baselines/yolov11rgbt --agirlik $A/$id.pt --bolum-dir cache/analysis/train420 --senaryolar temiz --gecikme-n 5 --cikti cache/analysis/eval/train420_$id
done
$PY scripts/rakip_degerlendir.py --rakip yolov8_dual --repo baselines/yolov11rgbt --agirlik $A/20261206-092116_yolov8_dual_kalib_v2_s0.pt --bolum-dir data/m3fd/sahne/val --senaryolar temiz --gecikme-n 5 --cikti cache/analysis/eval/sahneval_kalib_v2
echo BITTI
