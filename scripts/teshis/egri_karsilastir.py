import sys, zipfile, pickle, csv
sys.path.insert(0, sys.argv[0].rsplit("\\", 1)[0].rsplit("/", 1)[0])
exec(open(sys.argv[0].replace("egri_karsilastir.py", "ckpt_incele.py"), encoding="utf-8").read().split("for yol in sys.argv[1:]:")[0])
def yukle(y):
    z = zipfile.ZipFile(y); pk = [n for n in z.namelist() if n.endswith("data.pkl")][0]; return Kisitli(z.open(pk)).load()
w = yukle(sys.argv[1]); ta = w["train_args"]
print("wan device:", ta.get("device"), "| workers", ta.get("workers"), "| time", ta.get("time"), "| half", ta.get("half"))
tr = w["train_results"]
biz = {}
for r in csv.DictReader(open(sys.argv[2], encoding="utf-8")):
    r = {k.strip(): v.strip() for k, v in r.items()}
    biz[int(float(r["epoch"]))] = r
print("epoch | wan mAP50 | biz mAP50 (iç) | wan box/cls/dfl train | biz box/cls/dfl train | wan val box/cls | biz val box/cls")
for e in (1, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 280, 290, 291, 295, 300):
    i = tr["epoch"].index(e)
    b = biz[e]
    print(f"{e:4d} | {tr['metrics/mAP50(B)'][i]*100:6.2f} | {float(b['metrics/mAP50(B)'])*100:6.2f} | "
          f"{tr['train/box_loss'][i]:.3f}/{tr['train/cls_loss'][i]:.3f}/{tr['train/dfl_loss'][i]:.3f} | "
          f"{float(b['train/box_loss']):.3f}/{float(b['train/cls_loss']):.3f}/{float(b['train/dfl_loss']):.3f} | "
          f"{tr['val/box_loss'][i]:.3f}/{tr['val/cls_loss'][i]:.3f} | {float(b['val/box_loss']):.3f}/{float(b['val/cls_loss']):.3f}")
import statistics
print("wan maks mAP50:", max(tr['metrics/mAP50(B)'])*100, "epoch", tr['epoch'][tr['metrics/mAP50(B)'].index(max(tr['metrics/mAP50(B)']))])
print("wan lr pg0 ilk/son:", tr['lr/pg0'][:3], tr['lr/pg0'][-3:])
print("biz lr pg0 ilk/son:", [biz[e]['lr/pg0'] for e in (1,2,3)], [biz[e]['lr/pg0'] for e in (298,299,300)])
