"""Edge optimisation: prune the PNN pattern layer (k-means prototypes per class)
and quantise to float16. Result runs with NumPy only (see edge_infer.py)."""
import os, joblib, numpy as np
from sklearn.cluster import KMeans
from breathsense.pnn import PNN


def main(protos_per_class=20):
    b = joblib.load("models/best_model.joblib"); z = np.load("models/split.npz")
    pnn: PNN = b["pnn"]; P, lp = [], []
    for c, pats in zip(pnn.classes_, pnn.patterns_):
        k = min(protos_per_class, len(pats))
        P.append(KMeans(k, n_init=3, random_state=0).fit(pats).cluster_centers_); lp += [c] * k
    P, lp = np.vstack(P), np.array(lp)
    np.savez_compressed("models/breathsense_edge.npz", protos=P.astype(np.float16), labels=lp.astype(np.int8),
                        sigma=np.float32(pnn.sigma), mean=b["scaler"].mean_.astype(np.float16),
                        scale=b["scaler"].scale_.astype(np.float16), classes=np.array(b["classes"]))
    from edge_infer import EdgeModel
    m = EdgeModel("models/breathsense_edge.npz")
    raw = z["Xte"] * b["scaler"].scale_ + b["scaler"].mean_
    acc_edge = (np.array([m.predict_vector(v)[0] for v in raw]) == z["yte"]).mean()
    acc_full = (pnn.predict(z["Xte"]) == z["yte"]).mean()
    full_kb = sum(p.nbytes for p in pnn.patterns_) / 1024
    edge_kb = os.path.getsize("models/breathsense_edge.npz") / 1024
    print(f"Full PNN: {full_kb:.0f} KB, acc {acc_full:.3f} | Edge: {edge_kb:.0f} KB, acc {acc_edge:.3f}")


if __name__ == "__main__":
    main()
