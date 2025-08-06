import streamlit as st
import os
import joblib
import numpy as np
import logging
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Enhanced House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .metric-container {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .model-card {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load all trained models and preprocessing objects with caching."""
    try:
        logger.info("Loading all models and preprocessing objects...")
        
        models = {}
        scalers = {}
        label_encoders = {}
        model_scores = {}
        feature_importance = {}
        
        # Load models
        model_names = [
            'linear_regression', 'ridge_regression', 'lasso_regression',
            'random_forest', 'gradient_boosting', 'extra_trees',
            'svr', 'knn', 'decision_tree'
        ]
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        for model_name in model_names:
            model_path = os.path.join(current_dir, 'src', f'{model_name}_model.pkl')
            if os.path.exists(model_path):
                models[model_name] = joblib.load(model_path)
                logger.info(f"Loaded {model_name} model")
        
        # Load scalers
        scaler_names = ['svr', 'knn']
        for scaler_name in scaler_names:
            scaler_path = os.path.join(current_dir, 'src', f'{scaler_name}_scaler.pkl')
            if os.path.exists(scaler_path):
                scalers[scaler_name] = joblib.load(scaler_path)
                logger.info(f"Loaded {scaler_name} scaler")
        
        # Load label encoders
        encoders_path = os.path.join(current_dir, 'src', 'label_encoders.pkl')
        if os.path.exists(encoders_path):
            label_encoders.update(joblib.load(encoders_path))
            logger.info("Loaded label encoders")
        
        # Load model scores
        scores_path = os.path.join(current_dir, 'src', 'model_scores.pkl')
        if os.path.exists(scores_path):
            model_scores.update(joblib.load(scores_path))
            logger.info("Loaded model scores")
        
        # Load feature importance
        importance_path = os.path.join(current_dir, 'src', 'feature_importance.pkl')
        if os.path.exists(importance_path):
            feature_importance.update(joblib.load(importance_path))
            logger.info("Loaded feature importance")
        
        logger.info("All models and objects loaded successfully!")
        return models, scalers, label_encoders, model_scores, feature_importance
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        st.error(f"Error loading models: {e}")
        return {}, {}, {}, {}, {}


def prepare_input_features(data, label_encoders):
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
            except Exception:
                property_type_encoded = 0
        
        if 'City' in label_encoders:
            try:
                city_encoded = label_encoders['City'].transform([city])[0]
            except Exception:
                city_encoded = 0
        
        if 'Size_Category' in label_encoders:
            try:
                size_category_encoded = label_encoders['Size_Category'].transform([size_category])[0]
            except Exception:
                size_category_encoded = 0
        
        if 'Price_Category' in label_encoders:
            try:
                price_category_encoded = label_encoders['Price_Category'].transform([price_category])[0]
            except Exception:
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
        return None


def predict_with_all_models(features, models, scalers):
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


def create_model_comparison_chart(model_scores):
    """Create a comparison chart for model performance."""
    if not model_scores:
        return None
    
    # Prepare data for plotting
    models = list(model_scores.keys())
    r2_scores = [model_scores[model].get('R2', 0) for model in models]
    rmse_scores = [model_scores[model].get('RMSE', 0) for model in models]
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('R² Score Comparison', 'RMSE Comparison'),
        specs=[[{"type": "bar"}, {"type": "bar"}]]
    )
    
    # R² Score chart
    fig.add_trace(
        go.Bar(x=models, y=r2_scores, name='R² Score', marker_color='lightblue'),
        row=1, col=1
    )
    
    # RMSE chart
    fig.add_trace(
        go.Bar(x=models, y=rmse_scores, name='RMSE', marker_color='lightcoral'),
        row=1, col=2
    )
    
    fig.update_layout(height=400, showlegend=False)
    return fig


def create_feature_importance_chart(feature_importance, model_name):
    """Create feature importance chart for a specific model."""
    if model_name not in feature_importance:
        return None
    
    importance_data = feature_importance[model_name]
    features = list(importance_data.keys())
    importance_values = list(importance_data.values())
    
    # Sort by importance
    sorted_data = sorted(zip(features, importance_values), key=lambda x: x[1], reverse=True)
    features, importance_values = zip(*sorted_data)
    
    fig = px.bar(
        x=features, y=importance_values,
        title=f'Feature Importance - {model_name.replace("_", " ").title()}',
        labels={'x': 'Features', 'y': 'Importance'},
        color=importance_values,
        color_continuous_scale='viridis'
    )
    
    fig.update_layout(height=400)
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 Enhanced House Price Predictor</h1>',
                unsafe_allow_html=True)

    # Load models
    models, scalers, label_encoders, model_scores, feature_importance = load_models()

    if not models:
        st.error("Failed to load the prediction models. Please check if the model files exist.")
        return

    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Prediction", "📊 Model Comparison", "🔍 Feature Analysis", "📈 Data Insights"])

    with tab1:
        # Sidebar for input parameters
        st.sidebar.header("📊 Input Parameters")
        st.sidebar.markdown("Enter the house details to predict the price:")

        # Basic features
        st.sidebar.subheader("Basic Features")
        total_area = st.sidebar.number_input(
            "Total Area (sq ft)",
            min_value=300.0,
            max_value=8000.0,
            value=1500.0,
            step=50.0,
            help="Total area of the house in square feet"
        )

        price_per_sqft = st.sidebar.number_input(
            "Price per Square Foot (₹)",
            min_value=2000.0,
            max_value=20000.0,
            value=6000.0,
            step=100.0,
            help="Price per square foot in Indian Rupees"
        )

        baths = st.sidebar.number_input(
            "Number of Bathrooms",
            min_value=1,
            max_value=10,
            value=2,
            step=1,
            help="Number of bathrooms in the house"
        )

        bhk = st.sidebar.number_input(
            "Number of BHK",
            min_value=1,
            max_value=10,
            value=2,
            step=1,
            help="Number of Bedroom, Hall, Kitchen units"
        )

        # Advanced features
        st.sidebar.subheader("Advanced Features")
        property_type = st.sidebar.selectbox(
            "Property Type",
            ["Flat", "House", "Villa", "Other"],
            help="Type of property"
        )

        city = st.sidebar.selectbox(
            "City",
            ["Chennai", "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Kolkata"],
            help="City where the property is located"
        )

        size_category = st.sidebar.selectbox(
            "Size Category",
            ["Small", "Medium", "Large", "XL", "Mansion"],
            help="Size category based on area"
        )

        price_category = st.sidebar.selectbox(
            "Price Category",
            ["Budget", "Mid-Range", "Premium", "Luxury"],
            help="Price category"
        )

        # Prediction button
        if st.sidebar.button("🚀 Predict Price", type="primary"):
            with st.spinner("Making predictions with all models..."):
                # Prepare input data
                input_data = {
                    'Total_Area': total_area,
                    'Price_per_SQFT': price_per_sqft,
                    'Baths': baths,
                    'BHK': bhk,
                    'Property_Type': property_type,
                    'City': city,
                    'Size_Category': size_category,
                    'Price_Category': price_category
                }

                # Prepare features
                features = prepare_input_features(input_data, label_encoders)

                if features is not None:
                    # Make predictions
                    predictions = predict_with_all_models(features, models, scalers)

                    # Calculate ensemble prediction
                    valid_predictions = [p for p in predictions.values() if p is not None]
                    ensemble_prediction = np.mean(valid_predictions) if valid_predictions else None

                    if ensemble_prediction:
                        predictions['ensemble'] = ensemble_prediction

                    # Display results
                    st.markdown('<div class="prediction-box">',
                                unsafe_allow_html=True)
                    st.markdown("### 📈 Prediction Results")

                    # Show ensemble prediction prominently
                    if 'ensemble' in predictions:
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric(
                                label="🎯 Ensemble Prediction",
                                value=format_price(predictions['ensemble']),
                                delta=None
                            )
                        with col2:
                            st.metric(
                                label="Total Area",
                                value=f"{total_area:,.0f} sq ft"
                            )
                        with col3:
                            st.metric(
                                label="Price per Sq Ft",
                                value=f"₹{price_per_sqft:,.0f}"
                            )

                    st.markdown('</div>', unsafe_allow_html=True)

                    # Individual model predictions
                    st.markdown("### 🤖 Individual Model Predictions")
                    
                    # Create columns for model predictions
                    cols = st.columns(3)
                    for i, (model_name, prediction) in enumerate(predictions.items()):
                        if model_name != 'ensemble':
                            col_idx = i % 3
                            with cols[col_idx]:
                                st.markdown(f'<div class="model-card">', unsafe_allow_html=True)
                                st.metric(
                                    label=f"{model_name.replace('_', ' ').title()}",
                                    value=format_price(prediction)
                                )
                                st.markdown('</div>', unsafe_allow_html=True)

                    # Model comparison chart
                    if model_scores:
                        st.markdown("### 📊 Model Performance Comparison")
                        comparison_chart = create_model_comparison_chart(model_scores)
                        if comparison_chart:
                            st.plotly_chart(comparison_chart, use_container_width=True, key="comparison_chart_tab1")

                else:
                    st.error("Failed to prepare features. Please check your input values.")

    with tab2:
        st.markdown("### 📊 Model Performance Comparison")
        
        if model_scores:
            # Create comparison DataFrame
            comparison_data = []
            for model_name, scores in model_scores.items():
                comparison_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'R² Score': scores.get('R2', 0),
                    'RMSE': scores.get('RMSE', 0),
                    'MAE': scores.get('MAE', 0)
                })
            
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df = comparison_df.sort_values('R² Score', ascending=False)
            
            # Display comparison table
            st.dataframe(comparison_df, use_container_width=True)
            
            # Show best model
            best_model = comparison_df.iloc[0]
            st.success(f"🏆 Best performing model: **{best_model['Model']}** with R² Score: **{best_model['R² Score']:.4f}**")
            
            # Performance chart
            comparison_chart = create_model_comparison_chart(model_scores)
            if comparison_chart:
                st.plotly_chart(comparison_chart, use_container_width=True, key="comparison_chart_tab2")
        else:
            st.warning("No model performance data available.")

    with tab3:
        st.markdown("### 🔍 Feature Importance Analysis")
        
        if feature_importance:
            # Select model for feature importance
            model_names = list(feature_importance.keys())
            selected_model = st.selectbox(
                "Select Model for Feature Importance:",
                model_names,
                format_func=lambda x: x.replace('_', ' ').title()
            )
            
            # Display feature importance chart
            importance_chart = create_feature_importance_chart(feature_importance, selected_model)
            if importance_chart:
                st.plotly_chart(importance_chart, use_container_width=True, key=f"importance_chart_{selected_model}")
            
            # Display feature importance table
            if selected_model in feature_importance:
                importance_data = feature_importance[selected_model]
                importance_df = pd.DataFrame([
                    {'Feature': feature, 'Importance': importance}
                    for feature, importance in importance_data.items()
                ]).sort_values('Importance', ascending=False)
                
                st.markdown("**Feature Importance Table:**")
                st.dataframe(importance_df, use_container_width=True)
        else:
            st.warning("No feature importance data available.")

    with tab4:
        st.markdown("### 📈 Data Insights")
        
        # Sample data visualization
        try:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            data_path = os.path.join(current_dir, 'data', 'house_prices.csv')
            if os.path.exists(data_path):
                df = pd.read_csv(data_path, encoding='utf-8')
                
                # Basic statistics
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Dataset Overview:**")
                    st.write(f"Total Properties: {len(df)}")
                    st.write(f"Features: {len(df.columns)}")
                    
                    # Area statistics
                    if 'Total_Area' in df.columns:
                        st.markdown("**Area Statistics:**")
                        st.write(f"Average Area: {df['Total_Area'].mean():.0f} sq ft")
                        st.write(f"Min Area: {df['Total_Area'].min():.0f} sq ft")
                        st.write(f"Max Area: {df['Total_Area'].max():.0f} sq ft")
                
                with col2:
                    # Price per sqft statistics
                    if 'Price_per_SQFT' in df.columns:
                        st.markdown("**Price per Sq Ft Statistics:**")
                        st.write(f"Average: ₹{df['Price_per_SQFT'].mean():.0f}")
                        st.write(f"Min: ₹{df['Price_per_SQFT'].min():.0f}")
                        st.write(f"Max: ₹{df['Price_per_SQFT'].max():.0f}")
                
                # Distribution charts
                if 'Total_Area' in df.columns and 'Price_per_SQFT' in df.columns:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig_area = px.histogram(df, x='Total_Area', nbins=50,
                                              title='Distribution of Total Area')
                        st.plotly_chart(fig_area, use_container_width=True, key="area_hist")
                    
                    with col2:
                        fig_price = px.histogram(df, x='Price_per_SQFT', nbins=50,
                                               title='Distribution of Price per Sq Ft')
                        st.plotly_chart(fig_price, use_container_width=True, key="price_hist")
                
                # Correlation heatmap
                numeric_cols = ['Total_Area', 'Price_per_SQFT', 'Baths']
                available_numeric = [col for col in numeric_cols if col in df.columns]
                if len(available_numeric) > 1:
                    correlation_matrix = df[available_numeric].corr()
                    fig_corr = px.imshow(correlation_matrix, 
                                       title='Feature Correlation Matrix',
                                       color_continuous_scale='RdBu')
                    st.plotly_chart(fig_corr, use_container_width=True, key="corr_heatmap")
                    
        except Exception as e:
            logger.warning(f"Could not load sample data: {e}")
            st.warning("Could not load sample data for visualization.")


if __name__ == "__main__":
    main() 