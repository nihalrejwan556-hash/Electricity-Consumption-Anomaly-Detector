# Electricity Consumption Anomaly Detector

**Artificial Intelligence — Individual Semester Project**

- **Student:** Nihal Rejwan Islam
- **Group:** UET-5
- **Institution:** Lietuvos inžinerijos kolegija (LIK)
- **Topic:** 26 — Electricity Consumption Anomaly Detector

## Project Overview

This project develops a prototype that analyses household electricity-consumption data and identifies unusual consumption patterns.

## Methods

- Z-score statistical baseline
- Random Forest classification
- Feature engineering and evaluation
- Accuracy, precision, recall and F1-score comparison

## Dataset

The project uses a reproducibly generated synthetic hourly electricity-consumption dataset. Artificial anomalies are injected for controlled testing. The results are not validated against real household meter data.

## Project Contents

- `data/` — Dataset
- `src/` — Python implementation
- `outputs/` — Evaluation results and graphs
- `report/` — Semester project report
- `Electricity_Consumption_Anomaly_Detector.ipynb` — Google Colab notebook
- `requirements.txt` — Python dependencies

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python src/run_project.py
```

## Limitations

This is an academic prototype using synthetic data. Its results should not be interpreted as proof of real-world appliance faults or validated smart-meter performance.
