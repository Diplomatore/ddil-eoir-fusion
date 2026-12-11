# Wan (YOLOv11-RGBT) M3FD bölmesi ↔ bizim lituyum8020: örtüşme, yakın-kopya (pHash ≤4) oranı, sınıf dağılımı, kutu eşleşmesi
import sys, json, csv, collections
from pathlib import Path
spl = Path(sys.argv[1]); wan = Path(sys.argv[2]); veri = Path(sys.argv[3])
def oku(p): return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]
L_tr, L_te = oku(spl / "m3fd_lituyum8020_train.txt"), oku(spl / "m3fd_lituyum8020_test.txt")
W = {k: json.load(open(wan / f"M3FD_{k}.json", encoding="utf-8")) for k in ("train", "test")}
W_tr = [Path(i["file_name"]).stem for i in W["train"]["images"]]; W_te = [Path(i["file_name"]).stem for i in W["test"]["images"]]
print("lit train/test", len(L_tr), len(L_te), "| wan train/test", len(W_tr), len(W_te))
print("wan test ∩ lit test:", len(set(W_te) & set(L_te)), "| wan test ∩ lit train:", len(set(W_te) & set(L_tr)))
print("wan tümü:", len(set(W_tr) | set(W_te)), "01300 nerede:", "train" if "01300" in W_tr else ("test" if "01300" in W_te else "yok"))
H = {}
for r in csv.DictReader(open(spl / "m3fd_phash.csv", encoding="utf-8")):
    H[r["id"]] = (int(r["phash_vis"], 16), int(r["phash_ir"], 16))
def ham(a, b): return bin(a ^ b).count("1")
def yakin(test, train, esik=4):
    trv = [H[t][0] for t in train]
    n = 0; mins = []
    for t in test:
        m = min(ham(H[t][0], x) for x in trv); mins.append(m); n += m <= esik
    mins.sort()
    return n / len(test), mins[len(mins) // 2]
for ad, te, tr in (("lit8020", L_te, L_tr), ("wan", W_te, W_tr)):
    o, med = yakin(te, tr)
    idk = sum(1 for t in te if f"{int(t)-1:05d}" in set(tr) or f"{int(t)+1:05d}" in set(tr))
    print(f"{ad}: test karelerinin RGB pHash≤4 yakın-kopya oranı {o:.4f}, medyan NN mesafesi {med}, ID±1 train'de: {idk}/{len(te)}")
# ID dağılımı: wan test ardışık mı rastgele mi?
ids = sorted(int(t) for t in W_te); farklar = collections.Counter(min(b - a, 10) for a, b in zip(ids, ids[1:]))
print("wan test ardışık ID farkları (≥10 kesik):", dict(sorted(farklar.items())))
# kutu düzeyi: wan test kutuları ↔ bizim coco (lit test+train birleşik değil; data/m3fd/lituyum8020/*/coco.json)
biz = {}
for b in ("train", "test"):
    c = json.load(open(veri / "m3fd" / "lituyum8020" / b / "coco.json", encoding="utf-8"))
    im = {i["id"]: Path(i["file_name"]).stem for i in c["images"]}; cat = {x["id"]: x["name"] for x in c["categories"]}
    for a in c["annotations"]:
        biz.setdefault(im[a["image_id"]], []).append((cat[a["category_id"]], tuple(round(v) for v in a["bbox"])))
es = top = 0; fark_ornek = []
for k in ("train", "test"):
    c = W[k]; im = {i["id"]: Path(i["file_name"]).stem for i in c["images"]}; cat = {x["id"]: x["name"] for x in c["categories"]}
    g = collections.defaultdict(list)
    for a in c["annotations"]:
        g[im[a["image_id"]]].append((cat[a["category_id"]], tuple(round(v) for v in a["bbox"])))
    for s, kutular in g.items():
        b = collections.Counter(biz.get(s, [])); w = collections.Counter(kutular)
        es += sum((b & w).values()); top += sum(w.values())
        if b != w and len(fark_ornek) < 4: fark_ornek.append((s, sorted((w - b).elements())[:3], sorted((b - w).elements())[:3]))
print(f"kutu eşleşmesi (sınıf+yuvarlanmış bbox): {es}/{top}")
for f in fark_ornek: print("  fark", f)
