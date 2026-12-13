# Natural Scene Classification

Deep Learning project: CNNs trained from scratch vs. Transfer Learning vs. Vision Transformers
on the six classes of the Intel Image Classification dataset (buildings, forest, glacier, mountain, sea, street).

Author: Nita Mario

## Main results

Test set, mean ± standard deviation over three seeds:

| Model | Parameters | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| `cnn_medium` (CNN from scratch) | 0.39 M | 0.897 ± 0.007 | 0.898 ± 0.007 |
| `efficientnet_b0_finetune` (Transfer Learning) | 4.0 M | 0.943 ± 0.005 | 0.944 ± 0.005 |
| `vit_scratch` (ViT from scratch) | 0.43 M | 0.863 ± 0.009 | 0.864 ± 0.009 |
| `vit_tiny_pretrained` (pre-trained ViT-Tiny) | 5.5 M | 0.939 ± 0.007 | 0.940 ± 0.007 |

The full analysis is in the report (`report/`) and in the notebook.

## Repository structure

```
app/            Streamlit application
configs/        one YAML file per experiment (model and hyperparameters)
notebooks/      main.ipynb: the whole pipeline, with the outputs of the final run
report/         project report (PDF)
presentation/   presentation slides
results/        metrics (CSV) and figures used in the report
splits/         fixed train / validation / test split (splits.csv)
src/            Python package: data, models, training, evaluation, figures
SOURCES.md      origin of each component
requirements.txt  Python packages needed to run the code locally (e.g. the Streamlit app)
```

## Running the notebook

The notebook runs in Google Colab with a GPU (Runtime → Change runtime type → T4 GPU).
All models are already trained, so a full run only loads the saved checkpoints and takes about 15 minutes.

1. **Dataset.** Download the zip of the
   [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification)
   dataset from Kaggle (a free account is required), rename it to `intel-image-classification.zip`
   and upload it to Google Drive at `MyDrive/datasets/intel-image-classification.zip`.
2. **Trained runs.** Download `nsc_runs_all.zip` from the
   [Release](https://github.com/MarioNita07/natural-scene-classification-nita-mario/releases/tag/v1.0---results)
   and unzip it in Google Drive, so that the folder is `MyDrive/nsc_runs/`.
   It contains all 18 runs (10 experiments + 8 extra seeds) with checkpoints, training histories and metrics.
   Without this folder, the notebook trains every model from scratch (several hours on a T4 GPU).
3. **Run.** Open the notebook in Colab:
   [main.ipynb](https://colab.research.google.com/github/MarioNita07/natural-scene-classification-nita-mario/blob/main/notebooks/main.ipynb)
   and choose Runtime → Run all. The notebook mounts Drive, extracts the data, clones this repository
   and imports the code from `src/`.

## Running the Streamlit app

The app classifies an uploaded photo with one of the four final models. It runs on a CPU.

1. Clone the repository and create a virtual environment in its root folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # Linux / macOS
   pip install -r requirements.txt
   ```
2. Download the four model files (`cnn_medium.pt`, `efficientnet_b0_finetune.pt`, `vit_scratch.pt`,
   `vit_tiny_pretrained.pt`) from the
   [Release](https://github.com/MarioNita07/natural-scene-classification-nita-mario/releases/tag/v1.0---results)
   and put them in a `checkpoints/` folder in the repository root.
3. Start the app from the repository root:
   ```
   streamlit run app/streamlit_app.py
   ```
   It opens in the browser at `http://localhost:8501`.

## Reproducibility

The split is fixed and saved in `splits/splits.csv`, and all random seeds are set in the code.
The tag `v1.0---results` marks the code and results used in the report.

## Sources

See `SOURCES.md` for the origin of each component and the References section of the report.