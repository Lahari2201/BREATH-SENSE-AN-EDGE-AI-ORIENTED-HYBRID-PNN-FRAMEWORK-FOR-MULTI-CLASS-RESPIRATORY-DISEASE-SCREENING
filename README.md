# Breath Sense – Edge-AI Respiratory Disease Screening from Cough Audio

Implementation of the Stage-I report: smartphone cough audio → preprocessing (noise reduction,
normalisation, VAD) → acoustic features (MFCC + Δ + ΔΔ, ZCR, RMS, spectral centroid/bandwidth/rolloff)
→ **PNN hybrid** classifiers (PNN + Decision Tree / Gradient Boosting / Random Forest / CatBoost / XGBoost)
→ multi-class output (TB, Asthma, COPD, Pneumonia, COVID-19) → pruned + quantised edge model.

## Quick start
    pip install -r requirements.txt     # torch/xgboost/catboost are optional
    python train.py                     # synthetic demo data -> results/ + models/
    python export_edge.py               # pruned float16 PNN (NumPy-only inference)
    python predict.py data/synthetic/COPD/COPD_0000.wav
    python edge_infer.py data/synthetic/COPD/COPD_0000.wav
    python app.py                       # web demo at http://localhost:5000

## Using real data
Put 16-bit WAV cough recordings in `data/<Class>/*.wav` with the folder names
`Tuberculosis, Asthma, COPD, Pneumonia, COVID-19`, delete `models/features_cache.npz`, then
`python train.py --data data`. (Public sources to look at: Coswara, COUGHVID, COVID-19 Sounds,
TB cough datasets such as CODA – check each licence.) Add `--deep` (needs PyTorch) to also train the
attentive CNN → self-attention → BiLSTM model in `breathsense/deep.py` and feed its embeddings to the PNN hybrids.

## Layout
| File | Role |
|---|---|
| `breathsense/audio.py` | load, spectral-gate denoise, normalise, energy VAD, validity check |
| `breathsense/features.py` | framing (Hamming), MFCC/Δ/ΔΔ, ZCR, spectral features, summary vector |
| `breathsense/pnn.py` | true Probabilistic Neural Network, leave-one-out σ tuning |
| `breathsense/hybrid.py` | PNN log-posteriors + features → tree ensembles |
| `breathsense/deep.py` | attentive CNN-BiLSTM, int8 quantisation, ONNX export (PyTorch) |
| `breathsense/synthetic.py` | synthetic cough generator for testing the pipeline |
| `train.py` / `predict.py` / `export_edge.py` / `edge_infer.py` / `app.py` | train+evaluate, CLI, edge export, device inference, demo |

## Important caveats
* The bundled data is **synthetic** and only proves the software works; numbers from it are not
  clinical and will not match the report's ~0.90 accuracy / AUC 0.991, which depend on real datasets.
* `deep.py` and the CatBoost/XGBoost hybrids were written for the report's design but not executed
  in the authoring sandbox (no PyTorch/CatBoost/XGBoost available); everything else was run end-to-end.
* Outputs are a screening aid, not a medical diagnosis.
