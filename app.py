from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import os
import json

app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'car_price_model.pkl')
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Load metadata for the frontend dropdowns
try:
    METADATA_PATH = os.path.join(os.path.dirname(__file__), 'metadata.json')
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    
    brands = metadata.get("brands", [])
    brand_models = metadata.get("brand_models", {})
    fuels = metadata.get("fuels", [])
    seller_types = metadata.get("seller_types", [])
    transmissions = metadata.get("transmissions", [])
    owners = metadata.get("owners", [])
except Exception as e:
    print(f"Error loading metadata: {e}")
    brands, brand_models, fuels, seller_types, transmissions, owners = [], {}, [], [], [], []

@app.route('/')
def home():
    return render_template('index.html', 
                           brands=brands, 
                           brand_models=brand_models, 
                           fuels=fuels, 
                           seller_types=seller_types, 
                           transmissions=transmissions, 
                           owners=owners)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded properly.'}), 500
        
    try:
        # Get data from request
        data = request.json
        
        # Validate data
        required_fields = ['Brand', 'Model', 'Year', 'KM_Driven', 'Fuel', 'Seller_Type', 'Transmission', 'Owner']
        for field in required_fields:
            if field not in data or not str(data[field]).strip():
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Create a DataFrame for the pipeline
        input_data = pd.DataFrame([{
            'Brand': data['Brand'],
            'Model': data['Model'],
            'Year': int(data['Year']),
            'KM_Driven': int(data['KM_Driven']),
            'Fuel': data['Fuel'],
            'Seller_Type': data['Seller_Type'],
            'Transmission': data['Transmission'],
            'Owner': data['Owner']
        }])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Ensure prediction is positive
        prediction = max(0, prediction)
        
        # Calculate depreciation (predict for next 5 years)
        depreciation = []
        current_year = int(data['Year'])
        current_km = int(data['KM_Driven'])
        
        for i in range(1, 6):
            future_data = input_data.copy()
            future_data['Year'] = current_year - i  # Decreasing manufacturing year to simulate aging
            future_data['KM_Driven'] = current_km + (i * 15000)  # Assume 15k km driven per year
            
            future_pred = model.predict(future_data)[0]
            future_pred = max(0, future_pred)
            depreciation.append(round(future_pred, 2))
            
        return jsonify({
            'prediction': round(prediction, 2),
            'depreciation': depreciation
        })
    except ValueError as ve:
        return jsonify({'error': f'Invalid input data type: {str(ve)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
