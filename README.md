# Face Recognition Model Evaluation on IMSFD

Evaluation framework for benchmarking state-of-the-art face recognition models on the **IMSFD (Indonesian Muslim Student Face Dataset)**. This codebase supports closed-set identification, face verification, per-subset analysis, inference speed benchmarking, and t-SNE embedding visualization.

## Models

| Model | Backbone | Training Data | Embedding Dim | Input Size |
|---|---|---|---|---|
| FaceNet | InceptionResNetV1 | VGGFace2 / CASIA-WebFace | 512 | 160x160 |
| AdaFace | IResNet-50 / IResNet-100 | MS1MV2 / WebFace4M | 512 | 112x112 |
| MagFace | IResNet-100 | MS1MV2 | 512 | 112x112 |
| ElasticFace-Arc | IResNet-100 | MS1MV2 | 512 | 112x112 |

## Dataset Structure

The IMSFD dataset contains three subsets (A1, A2, B1), each with separate training/testing splits:

```
IMSFD/
├── A1/
│   ├── training/{identity_id}/tr_{identity_id} (N).{jpg,png}
│   └── testing/{identity_id}/te_{identity_id} (N).{jpg,png}
├── A2/
│   └── ...
└── B1/
    └── ...
```

## Setup

```bash
pip install -r requirements.txt
```

### Download Pretrained Weights

FaceNet weights are downloaded automatically. For other models:

```bash
python download_weights.py              # download all
python download_weights.py adaface      # download specific model
```

ArcFace weights require manual download from the InsightFace model zoo (see instructions printed by the script).

## Usage

### Run Evaluation

```bash
python evaluate.py                                    # all available models
python evaluate.py --models facenet_vgg2 adaface_r100 # specific models
python evaluate.py --no-tsne --no-speed               # faster run
python evaluate.py --bootstrap-n 2000                 # set bootstrap iterations
```

**Evaluation protocol:**

1. **Closed-set identification** -- Gallery centroids from training set, probed against testing set. Reports CMC Rank-1 through Rank-20 with 95% bootstrap CI.
2. **Face verification** -- 10k positive + 10k negative pairs. Reports AUC, EER, d-prime, TAR@FAR at multiple thresholds, and full ROC/DET curves.
3. **Per-subset analysis** -- Separate Rank-1 through Rank-20 for each subset (A1, A2, B1).
4. **Inference speed benchmark** -- Images/sec and ms/image on GPU.
5. **Compute profiling** -- Parameter count, FLOPs, and GPU peak memory.
6. **t-SNE visualization** -- 2D embedding projections per model.

Results are saved to `results/results.json` and `results/raw_data.pkl`.

### Generate Publication Figures

```bash
python paper_figures.py                 # all figures + LaTeX tables
python paper_figures.py --no-latex      # skip LaTeX tables
python paper_figures.py --fmt png       # PNG only (no PDF)
```

Generates figures (CMC curves, DET curves, ROC curves, score distributions, per-subset heatmap, speed-accuracy scatter, embedding norm plots, per-identity accuracy, dataset stats) and LaTeX tables in `results/paper_figures/`.

## Project Structure

```
evaluate.py          # Main evaluation script
models.py            # Unified model wrappers (FaceModel interface)
dataset.py           # IMSFD dataset loader
download_weights.py  # Pretrained weight downloader
paper_figures.py     # Publication-quality figure/table generator
backbones/           # IResNet and AdaFace backbone architectures
requirements.txt     # Python dependencies
results/             # Evaluation outputs, figures, and tables
```

## Requirements

- Python 3.10+
- PyTorch >= 2.0
- CUDA-capable GPU (recommended)
