# CLV FastAPI Version

A FastAPI service that predicts customer lifetime value from customer and behavioral inputs.

## Overview

A FastAPI service that predicts customer lifetime value from customer and behavioral inputs.

## Features

- REST prediction endpoints
- serialized scikit-learn model
- SQLite request logging
- FastAPI documentation

## Tech Stack

- **Language:** Python
- **Machine learning:** scikit-learn, TensorFlow, or pandas as configured
- **Interface:** Streamlit, Flask, or FastAPI

## Prerequisites

- Python 3.9 or newer
- pip
- A virtual environment is recommended

## Installation

```bash
git clone https://github.com/HusnainAhmed77/CLV-FastAPI-Version.git
cd CLV-FastAPI-Version
python -m venv .venv

# macOS/Linux
. .venv/bin/activate
# Windows
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Usage

```bash
uvicorn main:app --reload
```
Open `http://localhost:8000/docs` for interactive API documentation.

## Repository Structure

```text
.gitattributes
LinearRegression_CLV_model.pkl
Profile
clv_logs.db
main.py
requirements.txt
scaler.pkl
```

## Data and Model Notes

- Verify the repository dataset or model artifacts before deploying or using predictions for real-world decisions.
- Notebook outputs and pre-trained artifacts may reflect the environment and data available at the time of training.
- This project is for educational and demonstration purposes unless explicitly stated otherwise.

## Contributing

Contributions are welcome. Please open an issue describing a bug or enhancement before submitting a pull request.

## License

A license is not specified in the repository. Ask the repository owner before reuse or redistribution.
