#!/usr/bin/env python3
"""
Test script to verify the house price prediction functionality
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

def test_model_loading():
    """Test if model and scaler can be loaded successfully"""
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'src', 'house_price_predictor_model.pkl')
        scaler_path = os.path.join(current_dir, 'src', 'scaler.pkl')
        
        print(f"Loading model from: {model_path}")
        print(f"Loading scaler from: {scaler_path}")
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        print("✅ Model and scaler loaded successfully!")
        return model, scaler
    except Exception as e:
        print(f"❌ Error loading model/scaler: {e}")
        return None, None

def test_prediction(model, scaler):
    """Test prediction functionality"""
    try:
        # Test with sample data
        total_area = 1500.0
        price_per_sqft = 150.0
        baths = 2
        
        input_data = np.array([[total_area, price_per_sqft, baths]])
        scaled_data = scaler.transform(input_data)
        prediction = model.predict(scaled_data)
        
        print(f"✅ Prediction successful!")
        print(f"   Input: Area={total_area}, Price/sqft=${price_per_sqft}, Baths={baths}")
        print(f"   Predicted Price: ${prediction[0]:,.2f}")
        return True
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return False

def test_data_loading():
    """Test if data file can be loaded"""
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(current_dir, 'data', 'house_prices.csv')
        
        print(f"Loading data from: {data_path}")
        
        if os.path.exists(data_path):
            df = pd.read_csv(data_path, encoding='utf-8')
            print(f"✅ Data loaded successfully!")
            print(f"   Shape: {df.shape}")
            print(f"   Columns: {list(df.columns)}")
            return True
        else:
            print(f"❌ Data file not found: {data_path}")
            return False
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False

def main():
    """Run all tests"""
    print("🏠 House Price Prediction System - Test Suite")
    print("=" * 50)
    
    # Test 1: Model loading
    print("\n1. Testing model loading...")
    model, scaler = test_model_loading()
    
    if model is None or scaler is None:
        print("❌ Cannot proceed with tests - model loading failed")
        return False
    
    # Test 2: Prediction
    print("\n2. Testing prediction...")
    prediction_success = test_prediction(model, scaler)
    
    # Test 3: Data loading
    print("\n3. Testing data loading...")
    data_success = test_data_loading()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary:")
    print(f"   Model Loading: {'✅ PASS' if model is not None else '❌ FAIL'}")
    print(f"   Prediction: {'✅ PASS' if prediction_success else '❌ FAIL'}")
    print(f"   Data Loading: {'✅ PASS' if data_success else '❌ FAIL'}")
    
    all_tests_passed = (model is not None) and prediction_success and data_success
    
    if all_tests_passed:
        print("\n🎉 All tests passed! The app should work correctly.")
        print("\nTo run the Streamlit app:")
        print("streamlit run streamlit_app.py")
    else:
        print("\n⚠️  Some tests failed. Please check the issues above.")
    
    return all_tests_passed

if __name__ == "__main__":
    main()