# ML Prediction API

A production-ready REST API built with **FastAPI** that serves machine learning predictions using a trained **scikit-learn** model. The project implements an end-to-end machine learning workflow, from model training and evaluation to deployment, providing a simple interface for real-time inference.

The model is trained on the Breast Cancer Wisconsin Diagnostic dataset and automatically selects the best-performing classifier based on the **F1 Score** before exposing prediction endpoints.

---

## Live Deployment

**Production API**

> https://ml-prediction-api-anic.onrender.com

**Interactive Documentation**

* Swagger UI: https://ml-prediction-api-anic.onrender.com/docs
* ReDoc: https://ml-prediction-api-anic.onrender.com/redoc

---

## Features

* RESTful API built with FastAPI
* Real-time machine learning inference
* Automatic model selection during training
* Single and batch prediction endpoints
* Prediction confidence scores
* Class probability estimates
* Model metadata endpoint
* Health monitoring endpoint
* Docker containerization
* Automatic OpenAPI documentation
* Production deployment on Render

---

## Technology Stack

| Category            | Technologies |
| ------------------- | ------------ |
| Language            | Python 3.12  |
| API Framework       | FastAPI      |
| ML Framework        | Scikit-learn |
| Validation          | Pydantic     |
| Model Serialization | Joblib       |
| ASGI Server         | Uvicorn      |
| Containerization    | Docker       |
| Hosting             | Render       |

---

## Project Structure

```text
ml-prediction-api/
├── app.py                    # FastAPI application
├── train.py                  # Model training pipeline
├── requirements.txt
├── Dockerfile
├── model.joblib              # Trained model
├── feature_names.joblib      # Feature metadata
├── metadata.json             # Model metrics
└── README.md
```

---

## Getting Started

### Clone the Repository

```bash
git clone https://github.com/AshMeoww/ml-prediction-api.git
cd ml-prediction-api
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

### Activate the Environment

**Windows**

```bash
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Training the Model

Run the training pipeline:

```bash
python train.py
```

The training script performs the following tasks:

* Loads the Breast Cancer Wisconsin dataset
* Splits the dataset into training and testing sets
* Trains multiple classification models
* Evaluates model performance
* Selects the best-performing model using the F1 Score
* Saves the trained model and metadata for inference

Generated artifacts:

```
model.joblib
feature_names.joblib
metadata.json
```

---

## Running the API

Start the development server:

```bash
uvicorn app:app --reload
```

The application will be available at:

| Service    | URL                         |
| ---------- | --------------------------- |
| API        | http://localhost:8000       |
| Swagger UI | http://localhost:8000/docs  |
| ReDoc      | http://localhost:8000/redoc |

---

## API Endpoints

| Method | Endpoint         | Description                           |
| ------ | ---------------- | ------------------------------------- |
| GET    | `/`              | API information                       |
| GET    | `/health`        | Health check                          |
| GET    | `/model/info`    | Model metadata and evaluation metrics |
| POST   | `/predict`       | Predict a single sample               |
| POST   | `/predict/batch` | Predict multiple samples              |

---

## Example Request

```http
POST /predict
Content-Type: application/json
```

```json
{
    "features": [
        17.99,
        10.38,
        122.8,
        1001,
        0.1184,
        0.2776,
        0.3001,
        0.1471,
        0.2419,
        0.07871,
        1.095,
        0.9053,
        8.589,
        153.4,
        0.006399,
        0.04904,
        0.05373,
        0.01587,
        0.03003,
        0.006193,
        25.38,
        17.33,
        184.6,
        2019,
        0.1622,
        0.6656,
        0.7119,
        0.2654,
        0.4601,
        0.1189
    ]
}
```

Example response:

```json
{
    "prediction": "malignant",
    "confidence": 0.99,
    "probabilities": {
        "malignant": 0.99,
        "benign": 0.01
    }
}
```

---

## Docker

Build the Docker image:

```bash
docker build -t ml-prediction-api .
```

Run the container:

```bash
docker run -p 8000:8000 ml-prediction-api
```

---

## Deployment

The application is deployed on **Render** and is publicly accessible at:

**https://ml-prediction-api-anic.onrender.com**

The deployment includes:

* Automatic model loading
* Interactive API documentation
* Docker-based deployment
* Production-ready FastAPI server

---

## Future Improvements

* Authentication and authorization
* API rate limiting
* Model versioning
* Automated retraining pipeline
* Continuous Integration / Continuous Deployment (CI/CD)
* Request logging and monitoring
* Unit and integration testing
* Support for multiple ML models

---

## License

This project is licensed under the **MIT License**.

---

## Author

**AshMeoww**

GitHub: https://github.com/AshMeoww

---

## Acknowledgements

* FastAPI
* Scikit-learn
* Uvicorn
* Render
* Breast Cancer Wisconsin Diagnostic Dataset
