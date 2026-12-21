
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Always use the current project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "dataset", "estate.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "house_price_model.pkl")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove unnecessary columns
df = df.drop(
    columns=["PRT_ID", "DATE_SALE"],
    errors="ignore"
)

# Separate features and target
X = df.drop(columns=["SALES_PRICE"])
y = df["SALES_PRICE"]

print("\nDATASET FEATURES:")
print(X.columns.tolist())

print("\nTOTAL FEATURES:", len(X.columns))

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_cols = [
    col for col in X.columns
    if col not in categorical_cols
]

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Random Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nMODEL TRAINING COMPLETED!")
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Save model
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nMODEL SAVED AT:")
print(MODEL_PATH)

# Verify saved model
saved_model = joblib.load(MODEL_PATH)

print("\nSAVED MODEL FEATURES:")
print(saved_model.feature_names_in_.tolist())

print("\nMODEL VERIFICATION SUCCESSFUL!")
