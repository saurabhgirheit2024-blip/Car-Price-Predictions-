import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle
import json

print("Downloading dataset...")
# Load dataset
url = "https://raw.githubusercontent.com/YBIFoundation/Dataset/main/Car%20Price.csv"
df = pd.read_csv(url)

print("Preparing data...")
X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

categorical_features = ['Brand', 'Model', 'Fuel', 'Seller_Type', 'Transmission', 'Owner']
numeric_features = ['Year', 'KM_Driven']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Create a pipeline
pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                           ('model', RandomForestRegressor(random_state=42))])

# Define the parameter grid for RandomizedSearchCV
param_distributions = {
    'model__n_estimators': [100, 200, 300],
    'model__max_depth': [None, 10, 20, 30],
    'model__min_samples_split': [2, 5, 10],
    'model__min_samples_leaf': [1, 2, 4]
}

print("Performing Hyperparameter Tuning with RandomizedSearchCV (this may take a minute)...")
# Setup RandomizedSearchCV
random_search = RandomizedSearchCV(
    pipeline, 
    param_distributions=param_distributions, 
    n_iter=10, 
    cv=3, 
    verbose=1, 
    random_state=42, 
    n_jobs=-1
)

# Train and tune the model
random_search.fit(X_train, y_train)

# Get the best pipeline
best_pipeline = random_search.best_estimator_

print(f"Best parameters found: {random_search.best_params_}")

print("Evaluating best model...")
score = best_pipeline.score(X_test, y_test)
print(f"R^2 Score on Test Set: {score:.4f}")

# Save the model
print("Saving model to car_price_model.pkl...")
with open('car_price_model.pkl', 'wb') as f:
    pickle.dump(best_pipeline, f)

# Extract and save metadata for frontend
print("Extracting metadata for frontend...")
brands = sorted(df['Brand'].unique().tolist())
brand_models = df.groupby('Brand')['Model'].unique().apply(lambda x: sorted(list(x))).to_dict()
fuels = sorted(df['Fuel'].unique().tolist())
seller_types = sorted(df['Seller_Type'].unique().tolist())
transmissions = sorted(df['Transmission'].unique().tolist())
owners = sorted(df['Owner'].unique().tolist())

metadata = {
    "brands": brands,
    "brand_models": brand_models,
    "fuels": fuels,
    "seller_types": seller_types,
    "transmissions": transmissions,
    "owners": owners
}

with open('metadata.json', 'w') as f:
    json.dump(metadata, f)
print("Metadata saved to metadata.json!")

print("Model trained and saved successfully!")
