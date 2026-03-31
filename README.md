# HEPSIM – ML4SCI GSoC 2026 Evaluation

A comprehensive machine learning analysis and classifier for distinguishing Quark and Gluon jets using **ParticleNet**, a state-of-the-art Dynamic Graph CNN architecture.

## Overview

This project implements an end-to-end pipeline for high-energy physics jet classification:

- **Dataset**: Pythia 8 Quark and Gluon Jets from [Zenodo (3164691)](https://zenodo.org/records/3164691)
- **Volume**: 500,000 jets (5 files × 100,000 each)
- **Model**: ParticleNet (Wang et al. 2019, Qu & Gouskos 2020)
- **Performance**: **AUC = 0.8710** on test set, **~79% accuracy** (vs. single-feature baselines ~0.65-0.75 AUC)
- **Framework**: TensorFlow/Keras

## Key Features

### Data Processing
- Automatic dataset download from Zenodo
- Explorations of constituent multiplicity and kinematic distributions
- Jet observable computation (mass, width, pT dispersion)
- Lorentz boost to jet rest frame

### Model Architecture
- **Dynamic Graph CNN** using k-nearest-neighbor graphs in (η, φ) space
- **EdgeConv blocks** for local jet substructure capture
- GPU-optimized TensorFlow implementation
- Seamless CPU/GPU fallback

### Analysis & Evaluation
- ROC curves and AUC metrics
- Confusion matrices
- Feature importance visualization
- Comprehensive performance benchmarking

## Installation

### Requirements
- Python 3.7+
- Jupyter Notebook
- TensorFlow 2.x
- scikit-learn
- NumPy, Matplotlib

### Setup

1. **Clone or download the repository:**
   ```bash
   git clone https://github.com/yourusername/hepsim.git
   cd hepsim
   ```

2. **Install dependencies:**
   ```bash
   pip install tensorflow scikit-learn numpy matplotlib
   ```

3. **Run the notebook:**
   ```bash
   jupyter notebook gsoc-hepsim.ipynb
   ```

The notebook will automatically download the dataset on first execution (~2 GB total).

## Usage

The main workflow in `gsoc-hepsim.ipynb` includes:

1. **Setup & Imports** – Installs TensorFlow and configures GPU
2. **Data Loading** – Downloads and loads Pythia 8 jet data from Zenodo
3. **(a) Data Exploration** – Analyzes constituent multiplicity and kinematic distributions
4. **(b) Jet Observables** – Computes mass, width, pT dispersion
5. **(c) Lorentz Boost** – Transforms to jet rest frame
6. **(d) ParticleNet Training** – Builds and trains the classifier
7. **(e) Evaluation** – ROC curves, confusion matrices, and performance metrics

## Dataset

### Source
- **Quark and Gluon Jets (Pythia 8)** – Zenodo Record 3164691
- **Citation**: Chakraborty et al. (2019)

### Structure
Each `.npz` file contains:
- **X**: `(100,000, max_mult, 4)` – Jet constituents as (pT, rapidity, φ, pdgid)
- **y**: `(100,000,)` – Labels (0 = gluon, 1 = quark)

### Files
- `QG_jets.npz` – Main dataset file
- `QG_jets_1.npz` to `QG_jets_4.npz` – Additional data shards

## Model Details

### ParticleNet Architecture
- **Graph Construction**: k-NN in (η, φ) space with k=16
- **EdgeConv Blocks**: Learnable edge features via MLPs
- **Aggregation**: Mean pooling of edges per node
- **Output**: Binary classification (quark vs. gluon)

### Training Configuration
- **Optimizer**: Adam
- **Loss**: Binary cross-entropy
- **Batch Size**: 512
- **Epochs**: 25
- **Validation Split**: 20%

## Results

### Performance Metrics
- **AUC (Test Set)**: 0.8710
- **Accuracy**: ~79%
- **Confusion Matrix**: High true positive rate for Quark (77%), high true negative rate for Gluon (83%)
- **Comparison**: Significantly outperforms single jet observables (multiplicity, jet width, pTD, mass all ≤ 0.75 AUC)

### Visualizations
- Constituent multiplicity distributions
- Kinematic plots (pT, η, φ)
- ROC curves and confusion matrices
- Training/validation loss curves

## Requirements

### Software Stack
```
TensorFlow       >= 2.10
scikit-learn     >= 1.0
NumPy            >= 1.20
Matplotlib       >= 3.3
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -am 'Add feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request


## References

- **ParticleNet**: Qu & Gouskos (2020) – "Jet Tagging in the Lund Plane with Deep Learning" – [arXiv:2002.08970](https://arxiv.org/abs/2002.08970)
- **Graph Neural Networks**: Wang et al. (2019) – "Dynamic Graph CNN for Learning on Point Clouds" – [arXiv:1801.07829](https://arxiv.org/abs/1801.07829)
- **Jet Physics**: Pythia 8 Documentation – [pythia.org](http://pythia.org)

## License

This project is licensed under the MIT License – see [LICENSE](LICENSE) file for details.


## Acknowledgments

- ML4SCI Collaboration
- Zenodo for dataset hosting
- TensorFlow and Keras teams
- CMS and ATLAS collaboration jet tagging papers

---