# Deploying a Scalable ML Pipeline with FastAPI

## Project Overview

This project develops and deploys a machine learning classification model using publicly available U.S. Census Bureau data. The model predicts whether an individual's annual income is greater than $50,000 or less than or equal to $50,000 based on demographic and employment-related features.

The project demonstrates an end-to-end machine learning workflow, including data preprocessing, model training, evaluation, performance monitoring across categorical data slices, unit testing, continuous integration, and deployment through a RESTful API using FastAPI.

## Project Objectives

- Explore and preprocess the Census Income dataset.
- Develop a Logistic Regression classification model.
- Build a reusable machine learning pipeline.
- Evaluate model performance using precision, recall, and F1 score.
- Monitor model performance across categorical data slices.
- Write unit tests for machine learning functions.
- Create a RESTful API using FastAPI.
- Automate code quality checks and testing with GitHub Actions.

## Technologies Used

- Python 3.10
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Uvicorn
- Pydantic
- Pytest
- Flake8
- Git and GitHub
- GitHub Actions
- DVC

## Project Structure

```text
Deploying-a-Scalable-ML-Pipeline-with-FastAPI/
│
├── .dvc/
│   ├── .gitignore
│   └── config
│
├── .dvcignore
│
├── .github/
│   └── workflows/
│       └── manual.yml
│
├── data/
│   ├── .gitignore
|   ├── census.csv
│   └── census.csv.dvc
│
├── ml/
│   ├── __init__.py
│   ├── data.py
│   └── model.py
│
├── model/
│   ├── encoder.pkl
│   └── model.pkl
│
├── screenshots/
│   ├── continuous_integration.png
│   ├── local_api.png
│   └── unit_test.png
│
├── main.py
├── local_api.py
├── train_model.py
├── test_ml.py
├── slice_output.txt
├── model_card_template.md
├── environment.yml
├── requirements.txt
└── README.md
```

## Dataset Availability and Reproducibility

The U.S. Census Income dataset (`census.csv`) is included directly in the repository under the `data/` directory.

The dataset is available when cloning the repository. A separate DVC remote or external download is not required to access the training data.

DVC is also configured to track the dataset through `data/census.csv.dvc`.

### Reproducing Model Training

After cloning the repository and installing the required dependencies, run:

```bash
python train_model.py