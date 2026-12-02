# Electricity Consumption Anomaly Detector
**AI Semester Project — Individual — Topic 26**

## Purpose
Detect unusual household electricity-consumption observations and compare a simple statistical baseline with a machine-learning model.

## Dataset and important disclosure
`data/household_electricity_hourly_synthetic.csv` is a reproducible **synthetic** hourly household electricity dataset covering 2023–2024. It was generated to demonstrate the complete workflow because a verified, labelled real-world anomaly dataset was not available during project preparation. It is not measured data from a real household and must not be presented as such.

The test period receives reproducible synthetic high-consumption spikes. These injected labels allow controlled evaluation. Metrics therefore measure detection of these artificial events, not verified faults in real homes.

## Models
1. **Baseline:** upper three-standard-deviation threshold, calculated using training data only.
2. **Proposed:** Random Forest classifier trained on normal training observations plus simulated high- and low-consumption anomalies generated from the training period.

## Run
Python 3.10+ recommended.

```bash
pip install -r requirements.txt
python src/run_project.py
```

The script writes model metrics, predictions, and figures into `outputs/`.

## Google Colab
Upload the notebook `Electricity_Consumption_Anomaly_Detector.ipynb` to https://colab.research.google.com and run all cells. The notebook uses the bundled CSV uploaded with the project, or you can upload the CSV when prompted.

## Project structure
- `data/` — synthetic dataset
- `src/run_project.py` — complete reproducible pipeline
- `outputs/` — metrics, predictions, charts from the recorded run
- `report/` — final technical report
- `requirements.txt` — Python dependencies

## Limitations
- Synthetic data does not represent the diversity of real households.
- Artificial anomaly labels are not independently verified faults.
- The model is advisory only; it does not control electrical equipment.
- Real deployment requires real metering data, validated labels, threshold calibration, and testing across multiple households.

## Ethics and safety
No personal data is used. The tool should flag observations for human review, not accuse a user of electricity theft or automatically disconnect power.
