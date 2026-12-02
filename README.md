<p align="center">
  <img src="assets/readme/hero.svg" alt="Exoplanet-AI — Kepler &amp; TESS Light-Curve Transit Detection" width="100%" />
</p>

<p align="center">
  <strong>Multi-model machine learning system and Flask simulation dashboard for detecting exoplanet transits in Kepler and TESS light curves.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white" alt="Python 3.8+" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white" alt="Flask" />
  <img src="https://img.shields.io/github/last-commit/aswinkj2006/Exoplanet-AI" alt="Last Commit" />
</p>

---

## Overview

**Exoplanet-AI** combines deep learning and classical ML models (`ExoplanetModelEnsemble` in `models.py`) with a Flask + Plotly web interface for simulating and classifying stellar light curves. It supports data acquisition (`data_acquisition.py`), preprocessing (`data_preprocessing.py`), model training (`train_models.py`), and interactive transit simulation (`templates/simulation.html`, `discovery.html`, `metrics.html`).

## Screenshots / Preview

<!-- TODO: add screenshots of the live light-curve simulator and model metrics dashboard -->

## Features

- **Multi-Model Ensemble (`models.py`)**: Combines a lightweight `SeparableConv1D` CNN, LSTM, Hybrid CNN-Features, Random Forest / Gradient Boosting / SVM, and weighted ensemble scoring.
- **Light-Curve Acquisition & Preprocessing**: `data_acquisition.py` and `data_preprocessing.py` prepare standardized light-curve inputs for training and inference.
- **Interactive Flask Web App (`app.py`, `run.py`)**: Generate synthetic transit or non-transit light curves, adjust noise levels, and inspect model predictions and ROC/confusion-matrix analytics.
- **Quick Demos & Smoke Tests**: Includes `simple_demo.py`, `demo.py`, and `test_system.py`.

## Tech Stack

| Layer | Technology |
|---|---|
| ML & Deep Learning | TensorFlow / Keras, PyTorch, `scikit-learn`, `joblib` |
| Astronomy & Math | `astropy`, `scipy`, `numpy`, `pandas` |
| Web & Visualization | Flask, Flask-CORS, Gunicorn, Plotly, Matplotlib |

## Getting Started

```bash
git clone https://github.com/aswinkj2006/Exoplanet-AI.git
cd Exoplanet-AI
pip install -r requirements.txt

# Train models
python3 train_models.py

# Start web interface (http://localhost:5000)
python3 app.py
```

Or run the standalone demo / system check:

```bash
python3 simple_demo.py
python3 test_system.py
```

## Project Structure

```text
├── assets/readme/          # README hero SVG
├── templates/              # Flask HTML views (index, simulation, discovery, metrics)
├── app.py                  # Flask server & prediction routes
├── run.py                  # App launcher
├── models.py               # ExoplanetModelEnsemble (CNN, LSTM, RF, Ensemble)
├── data_acquisition.py     # Kepler/TESS & synthetic data loader
├── data_preprocessing.py   # Light-curve normalization & feature extraction
├── train_models.py         # Training & evaluation pipeline
├── requirements.txt        # CPU-friendly Python dependencies
└── render.yaml             # Render deployment configuration
```

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Aswin K J** — [@aswinkj2006](https://github.com/aswinkj2006)
