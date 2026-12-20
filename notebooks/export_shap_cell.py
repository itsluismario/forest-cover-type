# Paste this into a new cell of milestone2.ipynb, right after the cell with
# shap.plots.beeswarm(...). It needs: explanation, feature_names, X_train_sample,
# boost_tuned_pipe and label_encoder (all already defined above that cell).
import json, os
import numpy as np
import pandas as pd

n_cls = explanation.values.shape[2]
clean = [n.split("__", 1)[-1] for n in feature_names]          # drop the "standardscaler__" prefix

# Feature values in their original units (not standardized), used only to colour the dots
X_raw = boost_tuned_pipe[0].transform(X_train_sample)
X_raw = pd.DataFrame(np.asarray(X_raw), columns=list(boost_tuned_pipe[0].get_feature_names_out()),
                     index=X_train_sample.index)[clean]

def colour_value(col):
    """0 = low value of the feature, 1 = high value (5th to 95th percentile, like SHAP's plot)."""
    v = X_raw[col].to_numpy(float)
    lo, hi = np.percentile(v, [5, 95])
    if hi - lo == 0:
        lo, hi = v.min(), v.max()
    return np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(v)

out = {"n": int(len(X_train_sample)), "classes": {}}
for k in range(n_cls):
    sv = explanation.values[:, :, k]                              # SHAP values for class k
    order = np.argsort(-np.abs(sv).mean(axis=0))[:15]             # top 15 features for this class
    out["classes"][str(int(label_encoder.classes_[k]))] = {
        "features": [clean[j] for j in order],
        "mean_abs": [float(f"{np.abs(sv[:, j]).mean():.4g}") for j in order],
        "shap": [[float(f"{v:.3g}") for v in sv[:, j]] for j in order],
        "color": [[round(float(v), 2) for v in colour_value(clean[j])] for j in order],
    }

path = "../results/shap_beeswarm.json"
with open(path, "w") as f:
    json.dump(out, f, separators=(",", ":"))
print(f"saved {path}: {os.path.getsize(path) / 1e6:.1f} MB, {len(out['classes'])} classes, "
      f"{out['n']} cells, top feature for class 2: {out['classes']['2']['features'][0]}")
