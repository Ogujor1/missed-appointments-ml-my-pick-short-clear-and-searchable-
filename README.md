# Predicting Missed Hospital Appointments

**From Notebook to Live API: A scikit-learn project with FastAPI, Docker and drift monitoring.**

## Project Overview

Missed appointments waste clinic time and can delay patient care. A clinic has limited time and resources to contact patients, so an important question is:

**Who should the clinic call first?**

This project develops a machine-learning model that predicts the probability of a patient missing an appointment and ranks patients by risk.

The project takes the model beyond a Jupyter Notebook by making it accessible through a REST API built with FastAPI, testing the API with pytest, packaging it with Docker, and adding a basic data-drift monitoring script.

> **Important:** The dataset is synthetic. It was created for this project and contains no real patient records. The results demonstrate the technical approach, not real-world clinical performance.

## Project Workflow

The project follows this workflow:

1. **Data analysis and preparation:** Explore the dataset, understand the features and prepare the data.
2. **Model development:** Compare machine-learning models using appropriate evaluation metrics.
3. **Pipeline development:** Build preprocessing and modelling into a single scikit-learn pipeline.
4. **Model evaluation:** Use stratified train/test splitting and cross-validation to evaluate performance.
5. **Model persistence:** Save the trained model so it can be reused without retraining every time.
6. **API development:** Build a FastAPI application that accepts patient information and returns a missed-appointment risk prediction.
7. **API testing:** Use pytest to test the API endpoints and expected behaviour.
8. **Containerisation:** Package the API and its dependencies into a Docker image.
9. **Drift monitoring:** Compare incoming data with training-data statistics to identify changes in numerical feature distributions.

## Machine Learning Approach

The original notebook covers:

- An 80/20 stratified train/test split.
- A baseline model that predicts every patient will attend.
- Repeated train/test splits to examine variation in model performance.
- Five-fold stratified cross-validation.
- A preprocessing pipeline using median imputation, most-frequent categorical imputation, scaling and one-hot encoding.
- Comparison of K-Nearest Neighbours (KNN), Logistic Regression and a depth-limited Decision Tree.
- Evaluation using accuracy, recall and ROC-AUC.
- A prioritised patient call list based on predicted risk.

Keeping preprocessing inside the pipeline helps prevent data leakage during cross-validation.

## Model Results

The final trained model achieved the following performance on the held-out test set:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.872 |
| Recall | 0.556 |
| Training records | 576 |

**Selected model performance:** The model achieved a test-set ROC-AUC of **0.872** and recall of **0.556**.

The ROC-AUC indicates good discrimination between patients who miss appointments and those who attend. The recall indicates that the model identifies approximately 55.6% of actual missed appointments at the selected classification threshold.

These results are based on synthetic data and should not be interpreted as evidence of real-world clinical performance.

## FastAPI Application

The trained model is exposed through a REST API built with FastAPI.

The API loads the saved model when the application starts and accepts patient information in JSON format.

### Available Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Checks API status and returns model metrics. |
| `/predict` | POST | Predicts missed-appointment risk for one patient. |
| `/predict-batch` | POST | Predicts risk for multiple patients in one request. |
| `/docs` | GET | Opens the interactive Swagger API documentation. |

### Example Prediction Request

```json
{
  "age": 40,
  "sex": "F",
  "ward": "Outpatients",
  "transport": "Walk",
  "distance_km": 8.5,
  "monthly_income": 200,
  "days_waited": 30,
  "prev_missed": 2,
  "has_phone": "Yes",
  "sms_reminder": "No"
}
```

### Example Response

```json
{
  "probability_missed": 0.885,
  "risk": "high"
}
```

The API returns a probability and a risk category:

- **Low:** Probability below 0.35.
- **Medium:** Probability from 0.35 to below 0.60.
- **High:** Probability of 0.60 or above.

These thresholds are illustrative application rules, not clinically validated decision thresholds.

## Automated API Testing

The API is tested with pytest.

The tests cover API functionality and expected responses, helping verify that the application behaves as intended.

Run the tests with:

```bash
python -m pytest -q
```

## Docker Containerisation

The application is packaged into a Docker image so it can run in a consistent environment without relying on the local development setup.

### Build the Docker Image

```bash
docker build -t missed-api .
```

### Run the Container

```bash
docker run -p 8000:8000 missed-api
```

Once the container is running, open:

http://127.0.0.1:8000/docs

The interactive API documentation allows users to test the endpoints.

## Data Drift Monitoring

The project includes a basic drift-checking script that compares incoming numerical feature distributions against statistics calculated from the training data.

Run it with:

```bash
python drift_check.py visits.csv
```

The script checks:

- Age
- Distance travelled
- Monthly income
- Days waited
- Previous missed appointments

It calculates the difference between the new-data mean and the training-data mean, relative to the training-data standard deviation.

A feature is flagged as `DRIFT` when its calculated shift exceeds the configured threshold of 0.5.

> **Note:** This is a simple feature-distribution monitoring check. It does not establish that model accuracy has declined or that predictions are no longer reliable.

## Repository Structure

```text
Fisher Analysis/
│
├── analysis.ipynb          # Original machine-learning analysis
├── visits.csv              # Synthetic appointment dataset
├── train.py                # Model training and evaluation
├── model.joblib            # Saved trained model
├── metrics.json            # Model evaluation metrics
├── train_stats.json        # Training-data statistics for drift checks
├── main.py                 # FastAPI application
├── test_api.py             # Automated API tests
├── drift_check.py          # Data drift monitoring
├── requirements.txt        # Notebook and modelling dependencies
├── requirements-api.txt    # API dependencies
├── Dockerfile              # Docker image instructions
├── .dockerignore           # Files excluded from Docker build
└── README.md
```

The `.venv` virtual environment and Python cache files are not included in the repository.

## Run the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Ogujor1/missed-appointments-ml-my-pick-short-clear-and-searchable-.git
cd missed-appointments-ml
```

### 2. Install the API Dependencies

```bash
pip install -r requirements-api.txt
```

### 3. Train the Model

```bash
python train.py
```

This generates the saved model, evaluation metrics and training statistics.

### 4. Start the API

```bash
uvicorn main:app --port 8000
```

### 5. Open the API Documentation

Visit:

http://127.0.0.1:8000/docs

### 6. Run the Tests

```bash
python -m pytest -q
```

### 7. Run the Drift Check

```bash
python drift_check.py visits.csv
```

## Limitations and Ethics

- The dataset is synthetic and does not represent actual hospital records.
- The model has not been validated using real-world clinical data.
- Features such as age, ward and income should be assessed for potential bias before any real-world application.
- Predictions should support staff in prioritising patient contact, not replace professional judgement.
- No patient should be denied care based on a model prediction.
- The API is an educational prototype and has not been deployed or validated for clinical use.

## Key Takeaways

- Accuracy can be misleading when most patients attend their appointments. Recall and ROC-AUC provide additional insight into how well a model identifies missed appointments.
- Keeping preprocessing inside a pipeline helps prevent data leakage during cross-validation.
- Scaling numerical features is important for distance-based models such as KNN.
- A trained machine-learning model can be saved and reused in an application.
- FastAPI makes a model accessible through HTTP endpoints.
- Pytest helps verify API behaviour.
- Docker packages an application and its dependencies into a portable container.
- Basic drift monitoring can help identify changes in incoming data distributions.

## Future Improvements

- Hyperparameter tuning with `GridSearchCV`.
- Decision-threshold optimisation based on daily call capacity.
- Model explainability and feature importance.
- Monitoring actual model performance when labelled new data becomes available.
- Deployment to a cloud hosting platform.
- Integration with a hospital appointment-management system, subject to appropriate validation and safeguards.

## Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Jupyter Notebook · FastAPI · Pydantic · pytest · Docker

## Author

**Michael Ogujor**

LinkedIn:(https://www.linkedin.com/in/michael-ogujor/)

GitHub: https://github.com/Ogujor1