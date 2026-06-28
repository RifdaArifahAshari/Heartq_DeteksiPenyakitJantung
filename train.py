import os
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_csv("c:/Vertix/heart_cleveland_upload.csv")

X = df.drop(columns=["condition"])
y = df["condition"]

numeric_features = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
categorical_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42, n_estimators=100))
])

pipeline.fit(X, y)

# Save model
os.makedirs("c:/Vertix/app/static/models", exist_ok=True)
joblib.dump(pipeline, "c:/Vertix/app/static/models/salary_prediction_model.pkl")

# Save metadata
metadata = {
    "problem_type": "classification",
    "feature_columns": list(X.columns),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target_column": "condition"
}
joblib.dump(metadata, "c:/Vertix/app/static/models/model_metadata.pkl")

print("Model trained and saved!")
