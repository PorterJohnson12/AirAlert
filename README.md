# AirAlert — Air Quality Forecasting Pipeline

AirAlert is a two-person academic machine learning and data engineering project that explores predicting PM2.5 threshold exceedances from hourly air-quality and weather observations. It brings ingestion, feature engineering, model training, drift monitoring, and inference into a single locally orchestrated system for Salt Lake City, Ogden, and Provo, Utah.

> **Project status:** Educational prototype, not an operational air-quality warning service. Historical and synthetic data may be used, and the predictions have not been validated for live public-health decisions.

## Architecture

The daily Apache Airflow DAG uses the TaskFlow API to run five dependent tasks:

```text
OpenAQ + Open-Meteo
        │
        ▼
fetch_air_quality → validate_schema → engineer_features
                                            │
                                            ▼
                                       drift_check
                                            │
                                            ▼
                                      retrain_model
                                            │
                                            ▼
 Model artifacts + feature files → FastAPI → Streamlit dashboard
```

![Completed AirAlert pipeline run in Apache Airflow](DOCS/airflow_green.png)

## Technical highlights

- **Data ingestion:** Retrieves hourly PM2.5 observations from OpenAQ and historical weather from Open-Meteo; aligns timestamps in UTC, handles gaps, and uses deterministic synthetic fallback data when a source is unavailable.
- **Feature engineering:** Builds 48 hours of lagged PM2.5 and temperature features, cyclical time encodings, and binary threshold labels.
- **Machine learning:** Trains a separate class-weighted logistic regression model for each city. Uses a chronological 80/20 training/holdout split, rather than randomly shuffling time-series observations. Records positive-class F1, precision, recall, accuracy, and an always-negative baseline.
- **Pipeline reliability:** Uses schema checks, date-keyed artifacts, idempotent task checkpoints, and a PM2.5 distribution-drift check against a saved reference.
- **Model tracking and inference:** Supports best-effort MLflow logging and persists models locally with joblib as a fallback. FastAPI serves inference requests; Streamlit displays model outputs and recent PM2.5 trends.

## My contributions

This was a collaborative course project by **Porter Johnson and Ted Roper**. Our responsibilities were divided as follows:

| Contributor | Primary responsibilities |
| --- | --- |
| Porter Johnson | Data ingestion, per-city model training, and experiment-logging integration |
| Ted Roper | Schema validation, feature engineering, distribution-drift checks, and model-serving API |
| Both | Airflow DAG integration and Streamlit dashboard |

See [INTERFACE.md](INTERFACE.md) for the complete module ownership table and shared data contracts.

## Repository structure

```text
dags/airalert_dag.py      # Airflow TaskFlow DAG
include/src/ingest.py    # Data retrieval and preprocessing
include/src/transform.py # Feature engineering
include/src/train.py     # Per-city model training and evaluation
include/src/drift.py     # Distribution-drift checks
include/src/serve.py     # FastAPI inference service
app/dashboard.py        # Streamlit dashboard
DOCS/                   # Development documentation and pipeline screenshot
INTERFACE.md            # Shared interfaces and module ownership
RUN_INSTRUCTIONS.md     # Detailed local run and troubleshooting guide
```

## Run locally

**Prerequisites:** Docker Desktop, the Astronomer (Astro) CLI, Python 3.13 for the host-side API and dashboard, and Git.

Clone the repository and install its host-side Python dependencies in an activated virtual environment:

```bash
git clone https://github.com/PorterJohnson12/AirAlert.git
cd AirAlert
python -m venv .venv
# Activate .venv using the command for your operating system.
python -m pip install -r requirements.txt
```

To retrieve actual OpenAQ observations, create an untracked `.env` file in the repository root and set:

```dotenv
OPENAQ_API_KEY=your_key_here
```

This is optional for demonstrating the pipeline. Without a key, or if the API fails, ingestion can generate synthetic data. Weather requests may also fall back to synthetic data.

Start the Airflow development environment:

```bash
astro dev start
```

Open [Airflow](http://localhost:8080), trigger `airalert_pipeline` for a historical date, and wait for its tasks to finish. The pipeline produces feature CSVs, model artifacts, per-city metrics, and a drift report under `include/`.

After a successful training run, open two additional terminals with the Python environment activated. Start the API in one:

```bash
python -m uvicorn include.src.serve:app --host 127.0.0.1 --port 8000
```

Start the dashboard in the other:

```bash
streamlit run app/dashboard.py
```

| Service | Local URL |
| --- | --- |
| Airflow | http://localhost:8080 |
| FastAPI interactive documentation | http://localhost:8000/docs |
| Streamlit | http://localhost:8501 |

Optional MLflow tracking can be configured separately. Its tracking server must be reachable from the training process, including from inside the Airflow container. If unavailable, the model pipeline falls back to local artifacts.

See [RUN_INSTRUCTIONS.md](RUN_INSTRUCTIONS.md) for the original detailed startup and troubleshooting instructions. Stop the local Airflow environment with `astro dev stop` when finished.

## Limitations and next steps

- The binary PM2.5 label uses a project-defined cutoff of 35.4 µg/m³. It is not an official hourly AQI classification or a substitute for a 24-hour exposure assessment.
- Synthetic fallback observations and historical dashboard inputs demonstrate the system; they do not establish real-world predictive quality.
- The drift task records distribution changes, but training runs as part of the scheduled DAG rather than being conditionally triggered only by drift.
- Validating forecasts on larger, independent real-world datasets, separating live and synthetic observations in the UI, and improving prediction-timestamp alignment are priorities before any operational use.

**Tech stack:** Python · Apache Airflow · Docker · pandas · scikit-learn · MLflow · joblib · FastAPI · Streamlit · REST APIs
