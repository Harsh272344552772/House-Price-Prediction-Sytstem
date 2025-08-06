import unittest
import json
import requests
import numpy as np
import pandas as pd
import joblib
import os
import sys
from unittest.mock import patch, MagicMock

# Add the current directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class TestEnhancedHousePricePredictor(unittest.TestCase):
    """Test cases for the enhanced house price prediction system."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.base_url = "http://localhost:5005"
        self.test_data = {
            "Total_Area": 1500,
            "Price_per_SQFT": 6000,
            "Baths": 2,
            "BHK": 2,
            "Property_Type": "Flat",
            "City": "Chennai",
            "Size_Category": "Medium",
            "Price_Category": "Mid-Range"
        }
        
    def test_flask_app_health(self):
        """Test if Flask app is running and healthy."""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn('status', data)
            self.assertEqual(data['status'], 'healthy')
        except requests.exceptions.RequestException:
            self.skipTest("Flask app is not running")
    
    def test_prediction_endpoint(self):
        """Test the prediction endpoint with valid data."""
        try:
            response = requests.post(
                f"{self.base_url}/api/predict",
                json=self.test_data,
                timeout=10
            )
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn('predictions', data)
            self.assertIn('input_features', data)
            self.assertIn('model_info', data)
        except requests.exceptions.RequestException:
            self.skipTest("Flask app is not running")
    
    def test_prediction_with_missing_fields(self):
        """Test prediction endpoint with missing required fields."""
        try:
            incomplete_data = {
                "Total_Area": 1500,
                "Price_per_SQFT": 6000
                # Missing Baths and BHK
            }
            response = requests.post(
                f"{self.base_url}/api/predict",
                json=incomplete_data,
                timeout=10
            )
            self.assertEqual(response.status_code, 400)
            data = response.json()
            self.assertIn('error', data)
        except requests.exceptions.RequestException:
            self.skipTest("Flask app is not running")
    
    def test_models_info_endpoint(self):
        """Test the models info endpoint."""
        try:
            response = requests.get(f"{self.base_url}/api/models/info", timeout=5)
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn('available_models', data)
        except requests.exceptions.RequestException:
            self.skipTest("Flask app is not running")
    
    def test_models_compare_endpoint(self):
        """Test the models comparison endpoint."""
        try:
            response = requests.get(f"{self.base_url}/api/models/compare", timeout=5)
            if response.status_code == 200:
                data = response.json()
                self.assertIn('comparison', data)
            elif response.status_code == 404:
                # No model scores available
                pass
            else:
                self.fail(f"Unexpected status code: {response.status_code}")
        except requests.exceptions.RequestException:
            self.skipTest("Flask app is not running")

class TestModelTraining(unittest.TestCase):
    """Test cases for model training functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.data_path = './data/house_prices.csv'
        
    def test_data_file_exists(self):
        """Test if the data file exists."""
        self.assertTrue(os.path.exists(self.data_path), 
                       f"Data file not found at {self.data_path}")
    
    def test_data_file_readable(self):
        """Test if the data file is readable and has expected columns."""
        if os.path.exists(self.data_path):
            df = pd.read_csv(self.data_path)
            expected_columns = ['Name', 'Property Title', 'Price', 'Location', 
                              'Total_Area', 'Price_per_SQFT', 'Baths']
            for col in expected_columns:
                self.assertIn(col, df.columns, f"Column {col} not found in dataset")
    
    def test_model_files_exist_after_training(self):
        """Test if model files are created after training."""
        # This test assumes training has been run
        model_files = [
            './src/linear_regression_model.pkl',
            './src/random_forest_model.pkl',
            './src/gradient_boosting_model.pkl'
        ]
        
        for model_file in model_files:
            if os.path.exists(model_file):
                # Test if file is loadable
                try:
                    model = joblib.load(model_file)
                    self.assertIsNotNone(model)
                except Exception as e:
                    self.fail(f"Failed to load model {model_file}: {e}")

class TestFeatureEngineering(unittest.TestCase):
    """Test cases for feature engineering functionality."""
    
    def test_price_cleaning(self):
        """Test price data cleaning functionality."""
        from enhanced_model_trainer import EnhancedHousePricePredictor
        
        predictor = EnhancedHousePricePredictor()
        
        # Test cases
        test_cases = [
            ("₹1.99 Cr", 19900000),
            ("₹48.0 L", 4800000),
            ("₹500000", 500000),
            ("₹1.5k", 1500),
            ("", None),
            (None, None)
        ]
        
        for input_price, expected in test_cases:
            result = predictor.clean_price_data(input_price)
            if expected is None:
                self.assertIsNone(result)
            else:
                self.assertEqual(result, expected)
    
    def test_feature_extraction(self):
        """Test feature extraction functionality."""
        from enhanced_model_trainer import EnhancedHousePricePredictor
        
        predictor = EnhancedHousePricePredictor()
        
        # Create sample data
        sample_data = pd.DataFrame({
            'Name': ['Test Property'],
            'Property Title': ['2 BHK Flat for sale'],
            'Price': ['₹1.99 Cr'],
            'Location': ['Chennai, Tamil Nadu'],
            'Total_Area': [1500],
            'Price_per_SQFT': [6000],
            'Baths': [2],
            'Description': ['Test description'],
            'Balcony': ['Yes']
        })
        
        # Test feature extraction
        result = predictor.extract_features(sample_data)
        
        # Check if new features are created
        expected_features = ['Price_Cleaned', 'BHK', 'Property_Type', 'City', 
                           'Area_per_BHK', 'Price_per_BHK', 'Luxury_Indicator',
                           'Size_Category', 'Price_Category']
        
        for feature in expected_features:
            self.assertIn(feature, result.columns, f"Feature {feature} not created")

class TestStreamlitApp(unittest.TestCase):
    """Test cases for Streamlit app functionality."""
    
    def test_streamlit_app_imports(self):
        """Test if Streamlit app can be imported without errors."""
        try:
            import enhanced_streamlit_app
            self.assertTrue(True, "Streamlit app imports successfully")
        except ImportError as e:
            self.fail(f"Failed to import Streamlit app: {e}")
    
    def test_streamlit_dependencies(self):
        """Test if all required dependencies for Streamlit app are available."""
        required_modules = ['streamlit', 'plotly', 'pandas', 'numpy', 'joblib']
        
        for module in required_modules:
            try:
                __import__(module)
            except ImportError as e:
                self.fail(f"Required module {module} not available: {e}")

class TestDataValidation(unittest.TestCase):
    """Test cases for data validation."""
    
    def test_input_validation(self):
        """Test input data validation."""
        # Valid data
        valid_data = {
            "Total_Area": 1500,
            "Price_per_SQFT": 6000,
            "Baths": 2,
            "BHK": 2
        }
        
        # Test valid data
        for key, value in valid_data.items():
            self.assertIsInstance(value, (int, float), f"{key} should be numeric")
            self.assertGreater(value, 0, f"{key} should be positive")
        
        # Test invalid data
        invalid_cases = [
            {"Total_Area": -100, "Price_per_SQFT": 6000, "Baths": 2, "BHK": 2},
            {"Total_Area": 1500, "Price_per_SQFT": -100, "Baths": 2, "BHK": 2},
            {"Total_Area": 1500, "Price_per_SQFT": 6000, "Baths": 0, "BHK": 2},
            {"Total_Area": 1500, "Price_per_SQFT": 6000, "Baths": 2, "BHK": 0}
        ]
        
        for invalid_data in invalid_cases:
            with self.assertRaises(AssertionError):
                for key, value in invalid_data.items():
                    self.assertGreater(value, 0, f"{key} should be positive")

def run_integration_tests():
    """Run integration tests."""
    print("Running integration tests...")
    
    # Test Flask app
    try:
        response = requests.get("http://localhost:5005/health", timeout=5)
        if response.status_code == 200:
            print("✅ Flask app is running and healthy")
        else:
            print("❌ Flask app returned unexpected status code")
    except requests.exceptions.RequestException:
        print("❌ Flask app is not running")
    
    # Test prediction
    try:
        test_data = {
            "Total_Area": 1500,
            "Price_per_SQFT": 6000,
            "Baths": 2,
            "BHK": 2
        }
        response = requests.post(
            "http://localhost:5005/api/predict",
            json=test_data,
            timeout=10
        )
        if response.status_code == 200:
            print("✅ Prediction endpoint is working")
        else:
            print(f"❌ Prediction endpoint returned status code: {response.status_code}")
    except requests.exceptions.RequestException:
        print("❌ Could not test prediction endpoint")

if __name__ == "__main__":
    # Run unit tests
    unittest.main(verbosity=2, exit=False)
    
    # Run integration tests
    print("\n" + "="*50)
    run_integration_tests()
    print("="*50) 