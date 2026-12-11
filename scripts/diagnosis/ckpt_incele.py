# Güvenli inceleme: torch zip içindeki data.pkl'i, hiçbir sınıfı gerçekten içe aktarmadan saplarla açar.
import sys, zipfile, pickle, json
class Sap:
    def __init__(self, *a, **k): self.a = a; self.k = k
    def __setstate__(self, s): self.s = s
    def __call__(self, *a, **k): return Sap(*a, **k)
    def __repr__(self): return f"<Sap>"
class Kisitli(pickle.Unpickler):
    def find_class(self, mod, ad):
        if (mod, ad) in {("collections", "OrderedDict")}:
            import collections; return collections.OrderedDict
        if mod == "builtins" and ad in {"set", "frozenset", "slice", "complex"}:
            import builtins; return getattr(builtins, ad)
        return type(f"S_{mod}.{ad}".replace(".", "_"), (Sap,), {})
    def persistent_load(self, pid): return f"<tensor {pid[1:3] if isinstance(pid, tuple) else pid}>"
for yol in sys.argv[1:]:
    z = zipfile.ZipFile(yol)
    pk = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    d = Kisitli(z.open(pk)).load()
    print("=====", yol, "anahtarlar:", list(d.keys()) if isinstance(d, dict) else type(d))
    for k in ("date", "version", "license", "docs", "epoch", "best_fitness", "train_metrics", "train_results"):
        if k in d:
            v = d[k]
            if k == "train_results" and isinstance(v, dict):
                v = {kk: (vv[-3:] if isinstance(vv, list) else vv) for kk, vv in v.items()}
            print(f"  {k}: {v}")
    ta = d.get("train_args")
    if isinstance(ta, dict):
        sec = ["model", "data", "epochs", "batch", "imgsz", "pretrained", "optimizer", "lr0", "lrf", "seed", "deterministic",
               "amp", "close_mosaic", "cache", "workers", "channels", "use_simotm", "pairs_rgb_ir", "mosaic", "hsv_h", "hsv_s",
               "hsv_v", "brightness", "cos_lr", "warmup_epochs", "patience", "rect", "fraction", "name", "project", "save_dir",
               "resume", "freeze", "nbs", "weight_decay", "momentum", "scale", "translate", "fliplr", "mixup", "copy_paste", "erasing", "multi_scale", "single_cls", "val", "split", "iou", "conf", "max_det", "dropout"]
        for s in sec:
            if s in ta: print(f"  train_args.{s} = {ta[s]!r}")
        print("  diğer train_args anahtarları:", [k for k in ta if k not in sec])
    m = d.get("model") or d.get("ema")
    if isinstance(m, Sap) and hasattr(m, "s") and isinstance(m.s, dict):
        y = m.s.get("yaml")
        print("  model.yaml:", json.dumps(y, default=str)[:1500] if y else None)
