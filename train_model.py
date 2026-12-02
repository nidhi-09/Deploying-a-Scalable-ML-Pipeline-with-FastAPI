
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)


# Load Census dataset
project_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(project_path, "data", "census.csv")

print(f"Loading data from: {data_path}")
data = pd.read_csv(data_path)

# Split data into training and testing sets
train, test = train_test_split(
    data,
    test_size=0.20,
    random_state=42,
    stratify=data["salary"],
)

# Categorical features
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]

# Process training data
X_train, y_train, encoder, lb = process_data(
    train,
    categorical_features=cat_features,
    label="salary",
    training=True,
)

# Process testing data using training encoders
X_test, y_test, _, _ = process_data(
    test,
    categorical_features=cat_features,
    label="salary",
    training=False,
    encoder=encoder,
    lb=lb,
)

# Train model
model = train_model(X_train, y_train)

# Save model and encoder
model_dir = os.path.join(project_path, "model")
os.makedirs(model_dir, exist_ok=True)

model_path = os.path.join(model_dir, "model.pkl")
encoder_path = os.path.join(model_dir, "encoder.pkl")

save_model(model, model_path)
save_model(encoder, encoder_path)

print(f"Model saved to {model_path}")
print(f"Encoder saved to {encoder_path}")

# Load saved model
model = load_model(model_path)

# Run inference on test data
preds = inference(model, X_test)

# Calculate overall model metrics
p, r, fb = compute_model_metrics(y_test, preds)

print("\nOverall Model Performance")
print(f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}")

# Calculate performance on categorical slices
slice_output_path = os.path.join(project_path, "slice_output.txt")

with open(slice_output_path, "w") as f:
    f.write("Model Performance on Categorical Slices\n\n")

    for col in cat_features:
        for slicevalue in sorted(test[col].unique()):
            count = test[test[col] == slicevalue].shape[0]

            p, r, fb = performance_on_categorical_slice(
                data=test,
                column_name=col,
                slice_value=slicevalue,
                categorical_features=cat_features,
                label="salary",
                encoder=encoder,
                lb=lb,
                model=model,
            )

            f.write(
                f"{col}: {slicevalue}, Count: {count:,}\n"
            )
            f.write(
                f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {fb:.4f}\n\n"
            )

print(f"\nSlice performance saved to {slice_output_path}")
