# Personality Prediction

Explore your social rhythm with a simple, interactive personality prediction app. Rate 26 everyday tendencies on a 0–10 scale and see which broad profile the saved logistic-regression model matches most closely.

> **A reflection tool, not a diagnosis.** The classifier was trained on synthetic data. Its scores should not be treated as a definitive or scientifically validated description of a person.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-7CBA72.svg)

## Go live (preview)

[Open the Personality Prediction app](https://personality-prediction-bqf5vcujgrjjymwfp77ybt.streamlit.app/)

## What it does

- Presents 26 self-reflection sliders, grouped into clear sections.
- Scales answers with the saved `StandardScaler` and predicts one of three profiles: **Introvert**, **Ambivert**, or **Extrovert**.
- Shows the model's score for each profile alongside a short, non-clinical description.
- Keeps the assessment in the app session; answers are not written to a file.

## How it works

### Prediction flow

```mermaid
flowchart LR
    A[Your 26 ratings<br/>0–10] --> B[Build ordered<br/>feature row]
    B --> C[Scale with saved parameters]
    C --> D[Logistic regression scores]
    D --> E[Profile prediction]
    D --> F[Scores for all 3 profiles]
    E --> G[Streamlit result]
    F --> G
```

### Model preparation

```mermaid
flowchart TD
    A[20,000-row synthetic CSV] --> B[Encode personality_type]
    A --> C[Select 26 model features]
    C --> D[Fit and apply StandardScaler]
    B --> E[80/20 train-test split<br/>random_state=42]
    D --> E
    E --> F[Train Logistic Regression]
    F --> G[Evaluate on test split]
    F --> H[Export model and scaler parameters]
    H --> I[personality_model.json]
```

The training notebook excludes `creativity`, `emotional_stability`, and `stress_handling` from the model inputs. It exports the scaler and classifier parameters to `personality_model.json`; the app uses those values directly, without installing the machine-learning or plotting libraries used during training.

## Quick start

### 1. Get the project

```bash
git clone https://github.com/Ayush-Raghuwanshi-Dev/Personality-prediction.git
cd Personality-prediction
```

### 2. Create an environment and install app dependencies

Python 3.10 or newer is recommended. The Streamlit app only needs the dependencies in `requirements.txt`.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To run the training notebook, install its separate dependencies instead:

```bash
python -m pip install -r requirements-training.txt
```

**Git Bash**

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Launch the app

Run this from the project directory:

```bash
python -m streamlit run app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>) to open in your browser. Using `python -m streamlit` ensures Streamlit runs from the same Python environment where you installed the dependencies.

## Deploy on Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and select **Create app**.
3. Choose this repository, the `main` branch, and `app.py` as the app file.
4. In **Advanced settings**, choose Python 3.10 to match the documented local setup.
5. Select **Deploy** and check the app logs if the build reports an error.

Community Cloud installs the packages from `requirements.txt`. Later pushes to the selected branch update the deployed app automatically. If a deployment stalls, review the logs and reboot the app from its management menu.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI and prediction flow |
| `personality_model.json` | Compact classifier and scaler parameters used by the app |
| `personality_predictor.py` | Standard-library scaling and logistic-regression inference |
| `requirements.txt` | Minimal Streamlit app dependencies |
| `requirements-training.txt` | Optional notebook and model-training dependencies |
| `personality_synthetic_dataset.csv` | Synthetic sample data used by the notebook |
| `logistic_solutions.ipynb` | Data exploration, model training, and evaluation |

## Model and data notes

- The dataset contains 20,000 synthetic profiles and three target labels.
- The notebook records **99.75% accuracy** on its held-out split. This is a result on synthetic data, not evidence of equivalent accuracy for real people.
- The notebook fits the scaler before creating the train/test split. This means the reported score should be treated as a demonstration result rather than an independent real-world benchmark.
- Model scores are the classifier's output distribution; they are not calibrated measures of certainty.
- The app does not save assessment answers to disk.

## License

This project is distributed under the [MIT License](LICENSE).
