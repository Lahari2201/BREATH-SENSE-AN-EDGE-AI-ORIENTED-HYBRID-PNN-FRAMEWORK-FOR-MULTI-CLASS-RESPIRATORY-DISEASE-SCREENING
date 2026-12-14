"""Train + evaluate PNN-hybrid models.
  python train.py                       # synthetic demo data
  python train.py --data path/to/data   # folders: data/<Class>/*.wav
  python train.py --data ... --deep     # use attentive CNN-BiLSTM embeddings (needs PyTorch)"""
import argparse, glob, os, time
import joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from breathsense import CLASSES
from breathsense.audio import load_audio, preprocess, is_valid
from breathsense.features import extract
from breathsense.hybrid import available_classifiers, hybrid_features
from breathsense.pnn import PNN
from breathsense.synthetic import generate_dataset


def build_features(data_dir, cache):
    if os.path.exists(cache):
        z = np.load(cache); return z["X"], z["S"], z["y"]
    X, S, y = [], [], []
    for ci, c in enumerate(CLASSES):
        for f in sorted(glob.glob(os.path.join(data_dir, c, "*.wav"))):
            x = preprocess(load_audio(f))
            if not is_valid(x):
                print("skipping invalid audio:", f); continue
            v, s = extract(x); X.append(v); S.append(s); y.append(ci)
    X, S, y = np.array(X), np.array(S, dtype=np.float32), np.array(y)
    np.savez_compressed(cache, X=X, S=S, y=y)
    return X, S, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--per-class", type=int, default=100, help="synthetic samples per class")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs("models", exist_ok=True); os.makedirs("results", exist_ok=True)

    if a.data == "data/synthetic" and not os.path.isdir(a.data):
        print("Generating synthetic demo dataset (not clinical data)...")
        generate_dataset(a.data, a.per_class)
    t0 = time.time()
    X, S, y = build_features(a.data, os.path.join("models", "features_cache.npz"))
    print(f"Features: {X.shape}, classes: {np.bincount(y)} ({time.time()-t0:.0f}s)")

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=a.seed)
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])

    deep = None
    if a.deep:
        from breathsense import deep as D
        deep = D.train_deep(S[tr], y[tr], len(CLASSES), epochs=a.epochs)
        Xtr = np.hstack([Xtr, D.embed(deep, S[tr])]); Xte = np.hstack([Xte, D.embed(deep, S[te])])
        sc2 = StandardScaler().fit(Xtr); Xtr, Xte = sc2.transform(Xtr), sc2.transform(Xte)

    pnn = PNN().tune_sigma(Xtr, y[tr])
    print(f"PNN sigma = {pnn.sigma:.3f}")
    Ftr, Fte = hybrid_features(pnn, Xtr, loo=True), hybrid_features(pnn, Xte)
    ytr, yte = y[tr], y[te]

    rows, probas, fitted = [], {}, {}
    base = pnn.predict(Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, base, average="weighted", zero_division=0)
    rows.append(("PNN (baseline)", accuracy_score(yte, base), p, r, f)); probas["PNN (baseline)"] = pnn.predict_proba(Xte)
    for name, clf in available_classifiers(a.seed).items():
        clf.fit(Ftr, ytr); pr = clf.predict(Fte)
        p, r, f, _ = precision_recall_fscore_support(yte, pr, average="weighted", zero_division=0)
        rows.append((name, accuracy_score(yte, pr), p, r, f)); probas[name] = clf.predict_proba(Fte); fitted[name] = clf
    df = pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1-Score"]).round(6)
    print("\n" + df.to_string(index=False)); df.to_csv("results/performance.csv", index=False)

    Y = label_binarize(yte, classes=range(len(CLASSES)))
    plt.figure(figsize=(7, 6))
    for name, pb in probas.items():
        fpr, tpr, _ = roc_curve(Y.ravel(), pb.ravel())
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - PNN Hybrid Models (Micro-Average)"); plt.legend(loc="lower right", fontsize=8)
    plt.savefig("results/roc_micro_average.png", dpi=150, bbox_inches="tight")

    best = df[df.Model != "PNN (baseline)"].sort_values("Accuracy", ascending=False).iloc[0].Model
    print(f"\nBest hybrid: {best}")
    joblib.dump(dict(scaler=scaler, pnn=pnn, clf=fitted[best], name=best, classes=CLASSES,
                     uses_deep=False), "models/best_model.joblib")
    np.savez("models/split.npz", Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    if a.deep:
        print("Note: --deep embeddings are used for evaluation; predict.py/edge export use the "
              "classical feature path. See README for ONNX export of the deep model.")
        import torch; torch.save(deep.state_dict(), "models/attentive_crnn.pt")


if __name__ == "__main__":
    main()
