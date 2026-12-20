# Paste this into a new cell of milestone2.ipynb, right after the final model is evaluated
# (it needs final_pipe, label_encoder, numeric_features_fe, binary_features and X_test).
# It saves the trained XGBoost as a compact JSON that the report runs in the browser.
import json, gzip, os
import numpy as np
import pandas as pd

fe, prep, xgb_model = final_pipe[0], final_pipe[1], final_pipe[-1]
booster = xgb_model.get_booster()
n_classes = len(label_encoder.classes_)
scaler = prep.named_transformers_["standardscaler"]
assert len(numeric_features_fe) + len(binary_features) == booster.num_features()

# 1. Flatten every tree into five parallel arrays (feature, threshold/leaf value, yes-child, no-child)
tdf = booster.trees_to_dataframe()
feat, thr, left, right, roots, tclass = [], [], [], [], [], []
for t, g in tdf.groupby("Tree", sort=True):
    g = g.sort_values("Node")
    idx = {rid: i for i, rid in enumerate(g["ID"])}
    base = len(feat)
    roots.append(base)
    tclass.append(int(t) % n_classes)          # multiclass trees are stored round by round
    for r in g.itertuples(index=False):
        if r.Feature == "Leaf":
            feat.append(-1); thr.append(float(f"{r.Gain:.6g}")); left.append(-1); right.append(-1)
        else:
            feat.append(int(r.Feature[1:])); thr.append(float(f"{r.Split:.7g}"))
            left.append(base + idx[r.Yes]); right.append(base + idx[r.No])

# 2. Check the flattened trees against the real model before saving anything
def margins(x):
    m = np.zeros(n_classes)
    for root, c in zip(roots, tclass):
        n = root
        while feat[n] >= 0:
            n = left[n] if x[feat[n]] < thr[n] else right[n]
        m[c] += thr[n]
    return m

def softmax(m):
    e = np.exp(m - m.max())
    return e / e.sum()

check = X_test.sample(100, random_state=1)
Xp = prep.transform(fe.transform(check))
Xp = Xp.toarray() if hasattr(Xp, "toarray") else np.asarray(Xp)
mine = np.array([softmax(margins(row)) for row in Xp])
real = final_pipe.predict_proba(check)
print("max |difference| in probability:", float(np.abs(mine - real).max()))
print("same predicted class:", float((mine.argmax(1) == real.argmax(1)).mean()))
assert np.abs(mine - real).max() < 1e-3 and (mine.argmax(1) == real.argmax(1)).all()

# 3. Save
tests = X_test.sample(40, random_state=2)
payload = {
    "classes": [int(c) for c in label_encoder.classes_],
    "numeric": list(numeric_features_fe),
    "binary": list(binary_features),
    "mean": [float(f"{v:.8g}") for v in scaler.mean_],
    "scale": [float(f"{v:.8g}") for v in scaler.scale_],
    "raw_columns": list(X_test.columns),
    "feat": feat, "thr": thr, "left": left, "right": right,
    "roots": roots, "tclass": tclass,
    "tests": {"x": tests.to_numpy().tolist(),
              "p": final_pipe.predict_proba(tests).round(5).tolist()},
}
path = "../results/xgb_model.json"
with open(path, "w") as f:
    json.dump(payload, f, separators=(",", ":"))
raw_mb = os.path.getsize(path) / 1e6
gz_mb = len(gzip.compress(open(path, "rb").read(), 6)) / 1e6
print(f"{len(roots)} trees, {len(feat):,} nodes | file {raw_mb:.1f} MB, about {gz_mb:.1f} MB when downloaded (gzip)")
