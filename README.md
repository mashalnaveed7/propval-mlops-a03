# PropVal MLOps — End-to-End ML Pipeline

## 1. Project Overview

PropVal is an end-to-end Machine Learning Operations project based on the California Housing dataset. It demonstrates ML model training, orchestration, evaluation, batch prediction, monitoring, API development, Docker containerization, and AWS integration.

## 2. Project Milestones

### Milestone 1 — Airflow Orchestration
- Automated model training and evaluation.
- Champion and challenger model comparison.
- Batch prediction and monitoring.
- Failure and retry testing.

### Milestone 2 — FastAPI and Docker
- FastAPI model-serving application.
- Streamlit frontend.
- Dockerized API deployment.
- Single and batch prediction endpoints.
- Health checks and model information.
- Prediction statistics and model reload.

### Milestone 3 — AWS Integration
- SageMaker-compatible training and inference code.
- Lambda proxy function.
- FastAPI support for local and SageMaker inference.
- Live AWS deployment is pending verification.

## 3. Project Structure

```text
propval-mlops-a03/
├── dags/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── aws/
│   ├── lambda_function.py
│   └── sagemaker_train.py
├── client/
│   └── test_client.py
├── frontend/
│   └── app.py
├── artifacts/
│   └── champion/
├── Dockerfile
├── Dockerfile.api
├── requirements.txt
└── README.md
```

## 4. Technologies Used

- Python
- Apache Airflow
- FastAPI
- Streamlit
- Scikit-learn
- Docker
- AWS SageMaker
- AWS Lambda
- Boto3
- Git and GitHub

## 5. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/mashalnaveed7/propval-mlops-a03.git
cd propval-mlops-a03
```

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Run Airflow

Start the Airflow environment:

```bash
astro dev start
```

Open Airflow UI:

http://localhost:8080

Run the project DAGs from the Airflow interface.

## 7. Run FastAPI

Start the API:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Swagger documentation:

http://127.0.0.1:8000/docs

### API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| /health | GET | Health check |
| /predict | POST | Single prediction |
| /predict/batch | POST | Batch predictions |
| /model/info | GET | Model information |
| /stats | GET | Prediction statistics |
| /model/reload | POST | Reload model |

## 8. Docker Deployment

Build the Docker image:

```bash
docker build -f Dockerfile.api -t propval-api:1.2 .
```

Run the container:

```bash
docker run -d --name propval-api -p 8002:8000 propval-api:1.2
```

Check API health:

```bash
curl http://127.0.0.1:8002/health
```

Swagger documentation:

http://127.0.0.1:8002/docs

## 9. Run Streamlit Frontend

```bash
streamlit run frontend/app.py
```

## 10. Client Testing

Run:

```bash
python client/test_client.py
```

## 11. SageMaker Training

The SageMaker-compatible training script is located at:

`aws/sagemaker_train.py`

Local testing command:

```bash
python aws/sagemaker_train.py --train data/baseline_train.csv --model-dir artifacts/sagemaker_test
```

The script saves the trained model as `model.joblib`.

## 12. Lambda Proxy

The Lambda handler is located at:

`aws/lambda_function.py`

Configure the API URL for local testing:

```powershell
$env:EC2_API_URL = "http://127.0.0.1:8002"
```

The Lambda function validates the eight required features and forwards valid requests to the prediction API.

## 13. Model Features

The model uses the following eight input features:

1. MedInc
2. HouseAge
3. AveRooms
4. AveBedrms
5. Population
6. AveOccup
7. Latitude
8. Longitude

Target variable: `MedHouseVal`

## 14. Testing Results

The following local tests