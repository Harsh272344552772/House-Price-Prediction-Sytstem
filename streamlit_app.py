import streamlit as st
import os
import joblib  # type: ignore
import numpy as np
import logging
import pandas as pd  # type: ignore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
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
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and scaler with caching."""
    try:
        logger.info("Loading model and scaler...")
        # Get the directory of the current script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'src', 'house_price_predictor_model.pkl')
        scaler_path = os.path.join(current_dir, 'src', 'scaler.pkl')
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        logger.info("Model and scaler loaded successfully.")
        return model, scaler
    except Exception as e:
        logger.error(f"Error loading model/scaler: {e}")
        st.error(f"Error loading model: {e}")
        return None, None


def clean_price_data(price_str):
    """Clean price data from Indian currency format to numerical value."""
    try:
        if pd.isna(price_str) or price_str == '':
            return None
            
        # Remove currency symbol and spaces
        price_clean = str(price_str).replace('₹', '').strip()
        
        # Handle Crores (Cr) - 1 Crore = 10,000,000
        if 'Cr' in price_clean:
            value = float(price_clean.replace('Cr', '').strip())
            return value * 10000000
        
        # Handle Lakhs (L) - 1 Lakh = 100,000  
        elif 'L' in price_clean:
            value = float(price_clean.replace('L', '').strip())
            return value * 100000
            
        # Handle thousands (k)
        elif 'k' in price_clean.lower():
            value = float(price_clean.lower().replace('k', '').strip())
            return value * 1000
            
        # Handle direct numerical values
        else:
            return float(price_clean)
            
    except Exception as e:
        logger.warning(f"Could not clean price data: {price_str}, error: {e}")
        return None


def predict_price(model, scaler, total_area, price_per_sqft, baths):
    """Make price prediction using the loaded model."""
    try:
        # Create input data with proper feature names to avoid sklearn warning
        input_data = pd.DataFrame({
            'Total_Area': [total_area],
            'Price_per_SQFT': [price_per_sqft], 
            'Baths': [baths]
        })
        
        # Scale the data
        scaled_data = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(scaled_data)
        
        return float(prediction[0])
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        return None


def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 House Price Predictor</h1>',
                unsafe_allow_html=True)

    # Load model
    model, scaler = load_model()

    if model is None or scaler is None:
        st.error("Failed to load the prediction model. "
                 "Please check if the model files exist.")
        return

    # Sidebar for input parameters
    st.sidebar.header("📊 Input Parameters")
    st.sidebar.markdown("Enter the house details to predict the price:")

    # Input fields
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

    # Prediction button
    if st.sidebar.button("🚀 Predict Price", type="primary"):
        with st.spinner("Making prediction..."):
            predicted_price = predict_price(model, scaler, total_area,
                                            price_per_sqft, baths)

            if predicted_price is not None:
                # Display results
                st.markdown('<div class="prediction-box">',
                            unsafe_allow_html=True)
                st.markdown("### 📈 Prediction Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    # Format price in Indian currency style
                    if predicted_price >= 10000000:  # 1 Crore
                        price_display = f"₹{predicted_price/10000000:.2f} Cr"
                    elif predicted_price >= 100000:  # 1 Lakh
                        price_display = f"₹{predicted_price/100000:.2f} L"
                    else:
                        price_display = f"₹{predicted_price:,.0f}"
                    
                    st.metric(
                        label="Predicted Price",
                        value=price_display,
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

                # Additional insights
                st.markdown("### 💡 Insights")
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown('<div class="metric-container">',
                                unsafe_allow_html=True)
                    st.markdown("**Price Analysis:**")
                    if predicted_price > total_area * price_per_sqft:
                        st.success("The predicted price is higher than the "
                                   "base calculation, indicating premium "
                                   "features or location.")
                    else:
                        st.info("The predicted price aligns with the base "
                                "calculation.")
                    st.markdown('</div>', unsafe_allow_html=True)

                with col2:
                    st.markdown('<div class="metric-container">',
                                unsafe_allow_html=True)
                    st.markdown("**Market Position:**")
                    avg_price_per_sqft = predicted_price / total_area
                    if avg_price_per_sqft > price_per_sqft:
                        st.warning("Above market average price per sq ft")
                    else:
                        st.success("At or below market average "
                                   "price per sq ft")
                    st.markdown('</div>', unsafe_allow_html=True)

            else:
                st.error("Failed to make prediction. Please check your "
                         "input values.")

    # Main content area
    st.markdown("---")

    # Information about the model
    with st.expander("ℹ️ About This Model"):
        st.markdown("""
        **Model Information:**
        - This model predicts house prices based on three key features:
          1. **Total Area**: The total square footage of the house
          2. **Price per Square Foot**: The market rate per square foot
          3. **Number of Bathrooms**: The total number of bathrooms

        **How to use:**
        1. Adjust the input parameters in the sidebar
        2. Click the "Predict Price" button
        3. View the predicted price and insights

        **Note:** This is a machine learning model and predictions should be
        used as estimates only.
        """)

    # Sample data visualization (if data file exists)
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(current_dir, 'data', 'house_prices.csv')
        if os.path.exists(data_path):
            with st.expander("📊 Sample Data Analysis"):
                df = pd.read_csv(data_path, encoding='utf-8')
                
                # Clean the price data for display
                df_display = df.copy()
                if 'Price' in df_display.columns:
                    df_display['Price_Cleaned'] = df_display['Price'].apply(clean_price_data)
                    df_display['Price_Cleaned'] = df_display['Price_Cleaned'].apply(
                        lambda x: f"₹{x:,.0f}" if pd.notna(x) else "N/A"
                    )
                
                # Show sample data
                st.markdown("**Sample Data (First 10 rows):**")
                display_cols = ['Name', 'Price', 'Price_Cleaned', 'Total_Area', 'Price_per_SQFT', 'Baths']
                available_cols = [col for col in display_cols if col in df_display.columns]
                st.dataframe(df_display[available_cols].head(10))

                # Basic statistics
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Data Statistics:**")
                    numeric_cols = ['Total_Area', 'Price_per_SQFT', 'Baths']
                    available_numeric = [col for col in numeric_cols if col in df.columns]
                    if available_numeric:
                        st.write(df[available_numeric].describe())

                with col2:
                    st.markdown("**Data Shape:**")
                    st.write(f"Rows: {df.shape[0]}, "
                             f"Columns: {df.shape[1]}")
                    
                    if 'Price' in df.columns:
                        # Show price range after cleaning
                        cleaned_prices = df['Price'].apply(clean_price_data).dropna()
                        if len(cleaned_prices) > 0:
                            st.markdown("**Price Range:**")
                            st.write(f"Min: ₹{cleaned_prices.min():,.0f}")
                            st.write(f"Max: ₹{cleaned_prices.max():,.0f}")
                            st.write(f"Avg: ₹{cleaned_prices.mean():,.0f}")
    except Exception as e:
        logger.warning(f"Could not load sample data: {e}")


if __name__ == "__main__":
    main()
