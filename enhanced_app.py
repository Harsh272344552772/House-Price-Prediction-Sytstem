import os
import logging
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, render_template
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Initialize Flask app
app = Flask(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Load environment configurations
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'default-secret-key')

# Global variables for models and preprocessing
models = {}
scalers = {}
label_encoders = {}
model_scores = {}
feature_importance = {}

def load_all_models():
    """Load all trained models and preprocessing objects."""
    try:
        logger.info("Loading all models and preprocessing objects...")
        
        # Load models
        model_names = [
            'linear_regression', 'ridge_regression', 'lasso_regression',
            'random_forest', 'gradient_boosting', 'extra_trees',
            'svr', 'knn', 'decision_tree'
        ]
        
        for model_name in model_names:
            model_path = f'./src/{model_name}_model.pkl'
            if os.path.exists(model_path):
                models[model_name] = joblib.load(model_path)
                logger.info(f"Loaded {model_name} model")
        
        # Load scalers
        scaler_names = ['svr', 'knn']
        for scaler_name in scaler_names:
            scaler_path = f'./src/{scaler_name}_scaler.pkl'
            if os.path.exists(scaler_path):
                scalers[scaler_name] = joblib.load(scaler_path)
                logger.info(f"Loaded {scaler_name} scaler")
        
        # Load label encoders
        if os.path.exists('./src/label_encoders.pkl'):
            label_encoders.update(joblib.load('./src/label_encoders.pkl'))
            logger.info("Loaded label encoders")
        
        # Load model scores
        if os.path.exists('./src/model_scores.pkl'):
            model_scores.update(joblib.load('./src/model_scores.pkl'))
            logger.info("Loaded model scores")
        
        # Load feature importance
        if os.path.exists('./src/feature_importance.pkl'):
            feature_importance.update(joblib.load('./src/feature_importance.pkl'))
            logger.info("Loaded feature importance")
        
        logger.info("All models and objects loaded successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        return False

def prepare_input_features(data):
    """Prepare input features for prediction."""
    try:
        # Extract basic features
        total_area = float(data.get('Total_Area', 0))
        price_per_sqft = float(data.get('Price_per_SQFT', 0))
        baths = float(data.get('Baths', 0))
        bhk = float(data.get('BHK', 0))
        
        # Calculate derived features
        area_per_bhk = total_area / bhk if bhk > 0 else 0
        price_per_bhk = (total_area * price_per_sqft) / bhk if bhk > 0 else 0
        
        # Luxury indicator (assuming > 8000 per sqft is luxury)
        luxury_indicator = 1 if price_per_sqft > 8000 else 0
        
        # Prepare categorical features
        property_type = data.get('Property_Type', 'Flat')
        city = data.get('City', 'Chennai')
        size_category = data.get('Size_Category', 'Medium')
        price_category = data.get('Price_Category', 'Mid-Range')
        
        # Encode categorical features
        property_type_encoded = 0
        city_encoded = 0
        size_category_encoded = 0
        price_category_encoded = 0
        
        if 'Property_Type' in label_encoders:
            try:
                property_type_encoded = label_encoders['Property_Type'].transform([property_type])[0]
            except:
                property_type_encoded = 0
        
        if 'City' in label_encoders:
            try:
                city_encoded = label_encoders['City'].transform([city])[0]
            except:
                city_encoded = 0
        
        if 'Size_Category' in label_encoders:
            try:
                size_category_encoded = label_encoders['Size_Category'].transform([size_category])[0]
            except:
                size_category_encoded = 0
        
        if 'Price_Category' in label_encoders:
            try:
                price_category_encoded = label_encoders['Price_Category'].transform([price_category])[0]
            except:
                price_category_encoded = 0
        
        # Create feature array
        features = np.array([[
            total_area, price_per_sqft, baths, bhk, area_per_bhk,
            price_per_bhk, luxury_indicator, property_type_encoded,
            city_encoded, size_category_encoded, price_category_encoded
        ]])
        
        return features
        
    except Exception as e:
        logger.error(f"Error preparing features: {e}")
        raise e

def predict_with_all_models(features):
    """Make predictions using all available models."""
    predictions = {}
    
    for model_name, model in models.items():
        try:
            # Scale features if needed
            if model_name in ['svr', 'knn'] and model_name in scalers:
                features_scaled = scalers[model_name].transform(features)
                prediction = model.predict(features_scaled)[0]
            else:
                prediction = model.predict(features)[0]
            
            predictions[model_name] = float(prediction)
            
        except Exception as e:
            logger.error(f"Error predicting with {model_name}: {e}")
            predictions[model_name] = None
    
    return predictions

def format_price(price):
    """Format price in Indian currency style."""
    if price is None:
        return "N/A"
    
    if price >= 10000000:  # 1 Crore
        return f"₹{price/10000000:.2f} Cr"
    elif price >= 100000:  # 1 Lakh
        return f"₹{price/100000:.2f} L"
    else:
        return f"₹{price:,.0f}"

# Load models on startup
load_all_models()

@app.route('/')
def home():
    """Home page with enhanced input form."""
    logger.info("Home route accessed.")
    return render_template('enhanced_index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Enhanced prediction endpoint with multiple models."""
    try:
        # Get data from POST request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate required fields
        required_fields = ['Total_Area', 'Price_per_SQFT', 'Baths', 'BHK']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Prepare features
        features = prepare_input_features(data)
        
        # Make predictions with all models
        predictions = predict_with_all_models(features)
        
        # Calculate ensemble prediction (average of all models)
        valid_predictions = [p for p in predictions.values() if p is not None]
        ensemble_prediction = np.mean(valid_predictions) if valid_predictions else None
        
        # Format predictions
        formatted_predictions = {}
        for model_name, pred in predictions.items():
            formatted_predictions[model_name] = {
                'raw': pred,
                'formatted': format_price(pred)
            }
        
        # Add ensemble prediction
        if ensemble_prediction:
            formatted_predictions['ensemble'] = {
                'raw': ensemble_prediction,
                'formatted': format_price(ensemble_prediction)
            }
        
        # Prepare response
        response = {
            'predictions': formatted_predictions,
            'input_features': {
                'Total_Area': data.get('Total_Area'),
                'Price_per_SQFT': data.get('Price_per_SQFT'),
                'Baths': data.get('Baths'),
                'BHK': data.get('BHK'),
                'Property_Type': data.get('Property_Type', 'Flat'),
                'City': data.get('City', 'Chennai'),
                'Size_Category': data.get('Size_Category', 'Medium'),
                'Price_Category': data.get('Price_Category', 'Mid-Range')
            },
            'model_info': {
                'total_models': len(models),
                'available_models': list(models.keys())
            }
        }
        
        return jsonify(response)
        
    except ValueError as ve:
        logger.error(f"Validation Error: {ve}")
        return jsonify({'error': str(ve)}), 400
    
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        return jsonify({
            'error': 'An error occurred during prediction. Please check your input and try again.'
        }), 500

@app.route('/api/models/info')
def get_models_info():
    """Get information about available models."""
    try:
        info = {
            'available_models': list(models.keys()),
            'model_scores': model_scores,
            'feature_importance': feature_importance
        }
        return jsonify(info)
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        return jsonify({'error': 'Error retrieving model information'}), 500

@app.route('/api/models/compare')
def compare_models():
    """Compare model performance."""
    try:
        if not model_scores:
            return jsonify({'error': 'No model scores available'}), 404
        
        # Create comparison data
        comparison_data = []
        for model_name, scores in model_scores.items():
            comparison_data.append({
                'model': model_name,
                'r2_score': scores.get('R2', 0),
                'rmse': scores.get('RMSE', 0),
                'mae': scores.get('MAE', 0)
            })
        
        # Sort by R2 score
        comparison_data.sort(key=lambda x: x['r2_score'], reverse=True)
        
        return jsonify({
            'comparison': comparison_data,
            'best_model': comparison_data[0] if comparison_data else None
        })
        
    except Exception as e:
        logger.error(f"Error comparing models: {e}")
        return jsonify({'error': 'Error comparing models'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'models_loaded': len(models),
        'scalers_loaded': len(scalers)
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5005, debug=True) 