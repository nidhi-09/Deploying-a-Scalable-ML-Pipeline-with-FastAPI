# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This project uses a Logistic Regression classification model to predict an individual's income category based on demographic and employment-related information from the U.S. Census Income dataset.

The model was developed using Python and Scikit-learn. The machine learning pipeline includes:
- StandardScaler for feature scaling.
- Logistic Regression for classification.
- OneHotEncoder for categorical feature transformation.

The model predicts one of two income categories:
- `>50K`: Income greater than $50,000.
- `<=50K`: Income less than or equal to $50,000.

The trained model and preprocessing encoder are saved as pickle files for reuse during inference.

## Intended Use

The intended use of this model is to demonstrate a complete machine learning workflow, including data preprocessing, model training, evaluation, automated testing, and deployment through a RESTful API using FastAPI.

The model is intended for educational purposes and experimentation with binary classification and model performance monitoring.

It should not be used to make employment, lending, insurance, housing, or other decisions that affect individuals.

## Training Data

The model was trained using the publicly available U.S. Census Income dataset located in the project's `data/census.csv` file.

The dataset contains 32,561 records and 15 columns, including 14 input features and one income classification label.

The input features include demographic, educational, and employment-related information, such as age, education, occupation, workclass, marital status, hours worked per week, and native country.

Categorical features were encoded using OneHotEncoder, while the income label was transformed into binary values for classification.

The dataset was divided into training and testing subsets using an 80/20 split. A random state of 42 and stratification by the income label were used to support reproducibility and maintain the class distribution.

## Evaluation Data

The model was evaluated using the held-out 20% testing portion of the Census dataset.

The testing data was processed using the same preprocessing encoder fitted on the training data. This ensured that the evaluation used consistent feature transformations without fitting the encoder again on the testing data.

The model was also evaluated across individual values of categorical features to monitor performance on different data slices. The slice-level results were saved in `slice_output.txt`.

## Metrics

The model was evaluated using precision, recall, and F1 score.

The following results were obtained on the held-out testing dataset:

| Metric | Result |
|---|---:|
| Precision | 0.7365 |
| Recall | 0.6186 |
| F1 Score | 0.6724 |

Precision measures how many predicted positive classifications were correct. Recall measures how many actual positive classifications were identified correctly. The F1 score represents the harmonic mean of precision and recall.

These results provide an overall assessment of the model's classification performance on the testing dataset.

## Ethical Considerations

The Census dataset contains demographic attributes, including race, sex, age, and native country. Using these attributes in a classification model may introduce or reinforce existing societal biases.

Income predictions can be influenced by historical socioeconomic inequalities represented in the training data. Consequently, model predictions may not be equally accurate across different demographic groups.

This model should not be used to make decisions that could negatively affect individuals. Additional fairness assessments, bias testing, and monitoring would be necessary before considering any real-world application.

## Caveats and Recommendations

The model's performance depends on the quality and representativeness of the training data. Changes in population characteristics, employment patterns, or economic conditions may reduce prediction accuracy over time.

Although categorical data slices are evaluated, the reported overall metrics do not establish that the model performs equally well across all demographic groups. Further fairness and subgroup performance evaluations are recommended.

The model is intended for educational and demonstration purposes rather than production decision-making.

The project includes automated unit tests, a FastAPI application for serving predictions, and a GitHub Actions workflow for continuous integration. These components support testing, deployment, and ongoing maintenance of the machine learning pipeline.