# 🏠 Enhanced House Price Prediction System

A comprehensive machine learning system for predicting house prices using multiple advanced algorithms and feature engineering techniques.

## 🌟 Features

### 🤖 Multiple Machine Learning Models
- **Linear Regression** - Basic linear model for baseline predictions
- **Ridge Regression** - Regularized linear regression with L2 penalty
- **Lasso Regression** - Regularized linear regression with L1 penalty
- **Random Forest** - Ensemble tree-based model with feature importance
- **Gradient Boosting** - Advanced ensemble model with sequential learning
- **Extra Trees** - Extremely randomized trees ensemble
- **Support Vector Regression (SVR)** - Kernel-based regression
- **K-Nearest Neighbors (KNN)** - Distance-based prediction
- **Decision Tree** - Single tree model for interpretability

### 🔧 Advanced Features
- **Feature Engineering** - Automatic extraction of derived features
- **Hyperparameter Tuning** - Grid search optimization for each model
- **Ensemble Prediction** - Average predictions from all models
- **Model Comparison** - Performance metrics and visualization
- **Feature Importance Analysis** - Understanding model decisions
- **Data Visualization** - Interactive charts and insights

### 📊 Enhanced Input Parameters
- **Basic Features**: Total Area, Price per Square Foot, Bathrooms, BHK
- **Advanced Features**: Property Type, City, Size Category, Price Category
- **Derived Features**: Area per BHK, Price per BHK, Luxury Indicator

### 🎨 User Interfaces
- **Flask Web Application** - Modern responsive web interface
- **Streamlit Dashboard** - Interactive data science dashboard
- **REST API** - Programmatic access to predictions

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd house-price-prediction-main

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Models

```bash
# Run the enhanced model trainer
python enhanced_model_trainer.py
```

This will:
- Load and preprocess the house price dataset
- Extract and engineer features
- Train 9 different machine learning models
- Perform hyperparameter tuning
- Save all models and preprocessing objects
- Generate performance comparison reports

### 3. Run Applications

#### Flask Web Application
```bash
# Run the enhanced Flask app
python enhanced_app.py
```
Access the web interface at: http://localhost:5005

#### Streamlit Dashboard
```bash
# Run the enhanced Streamlit app
streamlit run enhanced_streamlit_app.py
```
Access the dashboard at: http://localhost:8501

## 📁 Project Structure

```
house-price-prediction-main/
├── data/
│   └── house_prices.csv          # House price dataset
├── src/
│   ├── *.pkl                     # Trained models and objects
│   └── model_comparison_report.csv
├── templates/
│   └── enhanced_index.html       # Flask web interface
├── enhanced_model_trainer.py     # Model training pipeline
├── enhanced_app.py              # Flask web application
├── enhanced_streamlit_app.py    # Streamlit dashboard
├── enhanced_test_app.py         # Comprehensive tests
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## 🔧 Model Training Details

### Feature Engineering
The system automatically creates several derived features:

1. **BHK Extraction** - Extracted from property title using regex
2. **Property Type** - Categorized as Flat, House, Villa, or Other
3. **City Extraction** - Extracted from location data
4. **Area per BHK** - Total area divided by number of BHK
5. **Price per BHK** - Total price divided by number of BHK
6. **Luxury Indicator** - Binary flag for high-end properties
7. **Size Categories** - Small, Medium, Large, XL, Mansion
8. **Price Categories** - Budget, Mid-Range, Premium, Luxury

### Model Training Process
1. **Data Loading** - Load house price dataset
2. **Data Cleaning** - Handle missing values and outliers
3. **Feature Engineering** - Create derived features
4. **Data Preprocessing** - Scale features and encode categorical variables
5. **Model Training** - Train multiple models with hyperparameter tuning
6. **Model Evaluation** - Calculate performance metrics
7. **Model Saving** - Save all models and preprocessing objects

### Performance Metrics
- **R² Score** - Coefficient of determination
- **RMSE** - Root Mean Square Error
- **MAE** - Mean Absolute Error
- **MSE** - Mean Square Error

## 🌐 API Endpoints

### Flask Application Endpoints

#### 1. Health Check
```http
GET /health
```
Returns the health status of the application.

#### 2. Prediction
```http
POST /api/predict
Content-Type: application/json

{
    "Total_Area": 1500,
    "Price_per_SQFT": 6000,
    "Baths": 2,
    "BHK": 2,
    "Property_Type": "Flat",
    "City": "Chennai",
    "Size_Category": "Medium",
    "Price_Category": "Mid-Range"
}
```

#### 3. Model Information
```http
GET /api/models/info
```
Returns information about available models and their performance.

#### 4. Model Comparison
```http
GET /api/models/compare
```
Returns detailed comparison of all models.

## 🧪 Testing

Run comprehensive tests:

```bash
# Run all tests
python enhanced_test_app.py

# Run specific test categories
python -m unittest test_enhanced_app.TestEnhancedHousePricePredictor
python -m unittest test_enhanced_app.TestModelTraining
python -m unittest test_enhanced_app.TestFeatureEngineering
```

## 📊 Model Performance

The system automatically compares all models and provides:

- **Performance Rankings** - Models ranked by R² score
- **Feature Importance** - Which features most influence predictions
- **Visualization** - Interactive charts showing model comparisons
- **Ensemble Predictions** - Average predictions from all models

## 🎯 Usage Examples

### Python API Usage
```python
import requests

# Make a prediction
data = {
    "Total_Area": 1500,
    "Price_per_SQFT": 6000,
    "Baths": 2,
    "BHK": 2,
    "Property_Type": "Flat",
    "City": "Chennai"
}

response = requests.post("http://localhost:5005/api/predict", json=data)
result = response.json()

print(f"Ensemble Prediction: {result['predictions']['ensemble']['formatted']}")
print(f"Random Forest Prediction: {result['predictions']['random_forest']['formatted']}")
```

### Web Interface Usage
1. Open http://localhost:5005 in your browser
2. Fill in the property details in the form
3. Click "Predict Price with All Models"
4. View predictions from all models and the ensemble result
5. Explore model performance comparisons and feature importance

## 🔍 Data Insights

The system provides comprehensive data analysis:

- **Distribution Analysis** - Histograms of key features
- **Correlation Matrix** - Feature relationships
- **Price Trends** - Market analysis
- **Geographic Analysis** - Location-based insights
- **Property Type Analysis** - Market segmentation

## 🛠️ Customization

### Adding New Models
1. Add the model to the `model_configs` dictionary in `enhanced_model_trainer.py`
2. Define hyperparameter search space
3. The system will automatically train and evaluate the new model

### Adding New Features
1. Modify the `extract_features` method in `EnhancedHousePricePredictor`
2. Add feature engineering logic
3. Update the `prepare_data` method to include new features

### Customizing the Web Interface
1. Modify `templates/enhanced_index.html` for Flask app
2. Modify `enhanced_streamlit_app.py` for Streamlit dashboard
3. Add new visualizations and interactive elements

## 📈 Performance Optimization

- **Model Caching** - Models are cached for faster predictions
- **Parallel Processing** - Hyperparameter tuning uses multiple cores
- **Memory Optimization** - Efficient data handling for large datasets
- **Response Time** - Optimized prediction pipeline

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset: House price data from Indian real estate market
- Libraries: scikit-learn, pandas, numpy, streamlit, flask, plotly
- Community: Open source contributors and data science community

## 📞 Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Contact the development team
- Check the documentation and examples

---

**Happy House Price Predicting! 🏠✨**
