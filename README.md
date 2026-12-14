# Breath Sense – Edge-AI Respiratory Disease Screening from Cough Audio

Implementation of an Edge-AI respiratory disease screening framework using smartphone cough audio, acoustic feature extraction, and hybrid Probabilistic Neural Network (PNN) classifiers.

## Quick Start

```bash
pip install -r requirements.txt
python train.py
python export_edge.py
python predict.py data/synthetic/COPD/COPD_0000.wav
python edge_infer.py data/synthetic/COPD/COPD_0000.wav
python app.py
```

The web application runs at `http://localhost:5000`.

## Project Workflow

1. **Audio Input:** Collect cough audio recordings.
2. **Preprocessing:** Noise reduction, normalization, and Voice Activity Detection (VAD).
3. **Feature Extraction:** MFCC, Delta MFCC, Delta-Delta MFCC, Zero-Crossing Rate, RMS, Spectral Centroid, Bandwidth, and Rolloff.
4. **Classification:** Hybrid PNN models combined with Decision Tree, Gradient Boosting, Random Forest, CatBoost, and XGBoost.
5. **Edge Deployment:** Model pruning, quantization, and lightweight inference.

## Technologies Used

- Python
- NumPy and Scikit-learn
- Probabilistic Neural Network (PNN)
- Decision Tree
- Random Forest
- Gradient Boosting
- CatBoost and XGBoost
- Streamlit / Flask (as implemented in the application)
- Audio Processing
- Edge AI

## Project Structure

- `app.py` – Web application
- `train.py` – Model training and evaluation
- `predict.py` – Disease prediction
- `export_edge.py` – Edge model export
- `edge_infer.py` – Edge inference
- `breathsense/` – Audio processing, feature extraction, and PNN implementation
- `models/` – Trained model files
- `data/` – Dataset and sample audio
- `results/` – Evaluation results and visualizations

## Important Notes

- The bundled synthetic data is intended for software demonstration and testing, not clinical validation.
- Performance on synthetic data should not be interpreted as real-world diagnostic accuracy.
- This project is designed as a respiratory disease screening aid, not a medical diagnosis system.
