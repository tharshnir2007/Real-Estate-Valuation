
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR,  "estate.csv")
MODEL_PATH = os.path.join(BASE_DIR,  "house_price_model.pkl.gz")

# Load dataset and trained model
df = pd.read_csv(DATA_PATH)

import gzip

with gzip.open(MODEL_PATH, "rb") as f:
    model = joblib.load(f)

# Remove target and unnecessary columns
X = df.drop(
    columns=["SALES_PRICE", "PRT_ID", "DATE_SALE"],
    errors="ignore"
)

# Get actual model features
feature_columns = list(model.feature_names_in_)

# Calculate realistic dataset defaults
defaults = {}

for column in feature_columns:

    if column in X.select_dtypes(include="number").columns:
        defaults[column] = X[column].median()

    else:
        defaults[column] = X[column].mode().iloc[0]


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:
        area = request.form['area'].strip()

        area_sqft = float(request.form['area_sqft'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        rooms = int(request.form['rooms'])

        if area_sqft <= 0 or bedrooms <= 0 or bathrooms <= 0 or rooms <= 0:
            return "Please enter valid positive property details."

        # Match location against actual dataset categories
        area_values = X['AREA'].dropna().unique()

        matched_area = next(
            (value for value in area_values
             if str(value).strip().lower() == area.lower()),
            None
        )

        if matched_area is None:
            return (
                "Location not found in dataset: " + area +
                "<br>Available locations: " +
                ", ".join(map(str, area_values)) +
                '<br><a href="/">Go Back</a>'
            )

        # Start with dataset-based defaults
        data = defaults.copy()

        # Override with actual user inputs
        data['AREA'] = matched_area
        data['INT_SQFT'] = area_sqft
        data['N_BEDROOM'] = bedrooms
        data['N_BATHROOM'] = bathrooms
        data['N_ROOM'] = rooms

        # Create model input
        input_data = pd.DataFrame(
            [data],
            columns=feature_columns
        )

        print("\n========== PROPERTY INPUT ==========")
        print(input_data.to_string(index=False))

        # Predict
        prediction = model.predict(input_data)[0]

        print("\nPREDICTED PRICE:", prediction)
        print("====================================\n")

        return render_template(
            'result.html',
            prediction=float(prediction)
        )

    except Exception as e:
        return f"""
        <h2>Prediction Error</h2>
        <p>{str(e)}</p>
        <a href="/">Go Back</a>
        """


if __name__ == '__main__':
    app.run(debug=True)
