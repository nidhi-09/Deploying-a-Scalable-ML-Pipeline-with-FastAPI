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

## Project Structure

```text
Deploying-a-Scalable-ML-Pipeline-with-FastAPI/
│
├── .github/
│   └── workflows/
│       └── manual.yml
│
├── data/
│   └── census.csv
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