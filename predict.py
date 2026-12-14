"""python predict.py cough.wav"""
import sys, joblib, numpy as np
from breathsense.audio import load_audio, preprocess, is_valid
from breathsense.features import extract


def predict_file(path, bundle=None):
    bundle = bundle or joblib.load("models/best_model.joblib")
    x = preprocess(load_audio(path))
    if not is_valid(x):
        return {"valid": False, "message": "Audio too short/quiet - please re-record the cough."}
    v, _ = extract(x)
    xs = bundle["scaler"].transform(v[None])
    from breathsense.hybrid import hybrid_features
    pr = bundle["clf"].predict_proba(hybrid_features(bundle["pnn"], xs))[0]
    probs = {c: float(p) for c, p in zip(bundle["classes"], pr)}
    top = max(probs, key=probs.get)
    return {"valid": True, "prediction": top, "confidence": probs[top], "probabilities": probs,
            "disclaimer": "Screening aid only - not a medical diagnosis."}


if __name__ == "__main__":
    import json; print(json.dumps(predict_file(sys.argv[1]), indent=2))
