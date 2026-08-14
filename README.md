# Inventory Demand Predictor

A Python Full Stack + AI/ML project that predicts product demand using a Random Forest regression model and a Flask web application.

## Technologies
Python, Flask, Pandas, Scikit-learn, Joblib, HTML, CSS, Random Forest Regression.

## Features
- Demand prediction
- Flask web interface
- Random Forest ML model
- Input validation
- Low/Medium/High demand indication
- Training and evaluation script

## Setup

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

macOS/Linux:
```bash
source venv/bin/activate
```

Install:
```bash
pip install -r requirements.txt
```

Train model:
```bash
python model/train_model.py
```

Run:
```bash
python app.py
```

Open `http://127.0.0.1:5000`.

## Project Structure

```text
Inventory-Demand-Predictor/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── inventory_data.csv
├── model/
│   ├── train_model.py
│   └── demand_model.pkl
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## GitHub
Create a repository named `Inventory-Demand-Predictor`, then upload the project files. Do not upload `venv/` or `__pycache__/`.
