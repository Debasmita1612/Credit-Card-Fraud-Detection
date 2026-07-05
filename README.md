# Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-red)
![License](https://img.shields.io/badge/License-MIT-purple)

A machine learning project for detecting fraudulent credit card transactions using the Kaggle Credit Card Fraud Detection dataset. The project includes model training in Jupyter Notebook, feature engineering, threshold-based prediction, a saved model artifact, and a FastAPI app for real-time inference.

## Project Highlights

- Credit card fraud detection using machine learning
- Handles highly imbalanced data
- Uses feature engineering on `Amount` and `Time`
- Trained model saved as `fraud_model.joblib`
- FastAPI endpoint for fraud prediction
- Docker support for deployment
- GitHub-friendly sample dataset included

## Repository Contents

This is a flat upload-friendly version with no subfolders, so it is easier to upload through the GitHub website.

```text
credit-card-fraud-detection/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── Dockerfile
├── fraud_detection.ipynb
├── app.py
├── fraud_model.joblib
└── sample_creditcard.csv
```

## Dataset

The original dataset is the **Credit Card Fraud Detection** dataset from Kaggle. It contains anonymized PCA-transformed transaction features `V1` to `V28`, along with `Time`, `Amount`, and the target class.

The full dataset is not included in this repository because it is large. A small sample file, `sample_creditcard.csv`, is included only for demonstration.

Target variable:

- `0` = legitimate transaction
- `1` = fraudulent transaction

## Machine Learning Workflow

The notebook includes the main ML workflow:

1. Load dataset
2. Explore class imbalance
3. Preprocess features
4. Engineer additional features
5. Train machine learning model
6. Tune prediction threshold
7. Evaluate performance
8. Save trained model artifact
9. Use model in FastAPI app

## Tech Stack

- Python
- Jupyter Notebook
- Pandas
- NumPy
- scikit-learn
- XGBoost
- imbalanced-learn / SMOTE
- FastAPI
- Uvicorn
- Joblib
- Docker

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

Open:

```text
fraud_detection.ipynb
```

Run the notebook cells to train/evaluate the model.

## Run the FastAPI App

```bash
uvicorn app:app --reload
```

Then open:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check and threshold |
| POST | `/predict` | Predict fraud probability |

## Example API Request

Send a POST request to `/predict` with transaction features:

```json
{
  "features": {
    "Time": 0,
    "Amount": 149.62,
    "V1": -1.359807,
    "V2": -0.072781,
    "V3": 2.536347,
    "V4": 1.378155,
    "V5": -0.338321,
    "V6": 0.462388,
    "V7": 0.239599,
    "V8": 0.098698,
    "V9": 0.363787,
    "V10": 0.090794,
    "V11": -0.551600,
    "V12": -0.617801,
    "V13": -0.991390,
    "V14": -0.311169,
    "V15": 1.468177,
    "V16": -0.470401,
    "V17": 0.207971,
    "V18": 0.025791,
    "V19": 0.403993,
    "V20": 0.251412,
    "V21": -0.018307,
    "V22": 0.277838,
    "V23": -0.110474,
    "V24": 0.066928,
    "V25": 0.128539,
    "V26": -0.189115,
    "V27": 0.133558,
    "V28": -0.021053
  }
}
```

## Example API Response

```json
{
  "fraud_probability": 0.9876,
  "is_fraud": true,
  "threshold": 0.5
}
```

## Run with Docker

Build the image:

```bash
docker build -t fraud-detection-api .
```

Run the container:

```bash
docker run -p 8000:8000 fraud-detection-api
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Future Improvements

- Add model monitoring
- Add MLflow experiment tracking
- Add SHAP explainability
- Add Streamlit dashboard
- Deploy API on Render, Railway, or AWS
- Add CI/CD using GitHub Actions

## License

This project is licensed under the MIT License.
