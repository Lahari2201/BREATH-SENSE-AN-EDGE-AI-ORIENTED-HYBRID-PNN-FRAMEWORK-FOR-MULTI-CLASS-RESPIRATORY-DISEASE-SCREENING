"""NumPy/SciPy-only on-device inference using the pruned+quantised PNN."""
import sys, numpy as np
from scipy.special import logsumexp


class EdgeModel:
    def __init__(self, path="models/breathsense_edge.npz"):
        z = np.load(path, allow_pickle=False)
        self.P, self.lab = z["protos"].astype(np.float32), z["labels"]
        self.sigma, self.mean, self.scale = float(z["sigma"]), z["mean"].astype(np.float32), z["scale"].astype(np.float32)
        self.classes = [str(c) for c in z["classes"]]

    def predict_vector(self, v):
        x = (np.asarray(v, np.float32) - self.mean) / self.scale
        k = -((self.P - x) ** 2).sum(1) / (2 * self.sigma ** 2)
        s = np.array([logsumexp(k[self.lab == c]) - np.log((self.lab == c).sum()) for c in range(len(self.classes))])
        p = np.exp(s - logsumexp(s))
        return int(p.argmax()), p

    def predict_file(self, path):
        from breathsense.audio import load_audio, preprocess, is_valid
        from breathsense.features import extract
        x = preprocess(load_audio(path))
        if not is_valid(x): return None
        i, p = self.predict_vector(extract(x)[0])
        return self.classes[i], dict(zip(self.classes, map(float, p)))


if __name__ == "__main__":
    print(EdgeModel().predict_file(sys.argv[1]))
