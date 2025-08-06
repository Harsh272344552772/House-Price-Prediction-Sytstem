import pandas as pd
import numpy as np
import joblib
import logging
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnhancedHousePricePredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_importance = {}
        self.model_scores = {}
        
    def clean_price_data(self, price_str):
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
    
    def extract_features(self, df):
        """Extract and engineer features from the dataset."""
        logger.info("Extracting and engineering features...")
        
        # Clean price data
        df['Price_Cleaned'] = df['Price'].apply(self.clean_price_data)
        
        # Remove rows with invalid prices
        df = df.dropna(subset=['Price_Cleaned'])
        
        # Extract BHK from Property Title
        df['BHK'] = df['Property Title'].str.extract(r'(\d+)\s*BHK').astype(float)
        df['BHK'] = df['BHK'].fillna(df['BHK'].median())
        
        # Extract property type
        df['Property_Type'] = df['Property Title'].apply(
            lambda x: 'Flat' if 'Flat' in x else 'House' if 'House' in x else 'Villa' if 'Villa' in x else 'Other'
        )
        
        # Extract location features
        df['City'] = df['Location'].str.split(',').str[-1].str.strip()
        df['City'] = df['City'].fillna('Chennai')  # Default to Chennai
        
        # Create area-based features
        df['Area_per_BHK'] = df['Total_Area'] / df['BHK']
        df['Price_per_BHK'] = df['Price_Cleaned'] / df['BHK']
        
        # Create luxury indicator
        df['Luxury_Indicator'] = (df['Price_per_SQFT'] > df['Price_per_SQFT'].quantile(0.8)).astype(int)
        
        # Create size category
        df['Size_Category'] = pd.cut(df['Total_Area'], 
                                   bins=[0, 1000, 2000, 3000, 5000, float('inf')],
                                   labels=['Small', 'Medium', 'Large', 'XL', 'Mansion'])
        
        # Create price category
        df['Price_Category'] = pd.cut(df['Price_Cleaned'], 
                                    bins=[0, 5000000, 10000000, 20000000, float('inf')],
                                    labels=['Budget', 'Mid-Range', 'Premium', 'Luxury'])
        
        return df
    
    def prepare_data(self, df):
        """Prepare data for modeling."""
        logger.info("Preparing data for modeling...")
        
        # Select features for modeling
        feature_columns = [
            'Total_Area', 'Price_per_SQFT', 'Baths', 'BHK', 'Area_per_BHK',
            'Price_per_BHK', 'Luxury_Indicator'
        ]
        
        # Add categorical features
        categorical_features = ['Property_Type', 'City', 'Size_Category', 'Price_Category']
        
        # Encode categorical variables
        for col in categorical_features:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_Encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                feature_columns.append(f'{col}_Encoded')
        
        # Create final feature set
        X = df[feature_columns].copy()
        y = df['Price_Cleaned']
        
        # Handle missing values
        X = X.fillna(X.median())
        
        return X, y, feature_columns
    
    def train_models(self, X, y):
        """Train multiple machine learning models."""
        logger.info("Training multiple machine learning models...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Define models
        model_configs = {
            'Linear_Regression': {
                'model': LinearRegression(),
                'params': {}
            },
            'Ridge_Regression': {
                'model': Ridge(),
                'params': {
                    'alpha': [0.1, 1.0, 10.0, 100.0]
                }
            },
            'Lasso_Regression': {
                'model': Lasso(),
                'params': {
                    'alpha': [0.1, 1.0, 10.0, 100.0]
                }
            },
            'Random_Forest': {
                'model': RandomForestRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10]
                }
            },
            'Gradient_Boosting': {
                'model': GradientBoostingRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 5, 7]
                }
            },
            'Extra_Trees': {
                'model': ExtraTreesRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [10, 20, None]
                }
            },
            'SVR': {
                'model': SVR(),
                'params': {
                    'C': [0.1, 1, 10],
                    'gamma': ['scale', 'auto']
                }
            },
            'KNN': {
                'model': KNeighborsRegressor(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9],
                    'weights': ['uniform', 'distance']
                }
            },
            'Decision_Tree': {
                'model': DecisionTreeRegressor(random_state=42),
                'params': {
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10]
                }
            }
        }
        
        # Train each model
        for name, config in model_configs.items():
            logger.info(f"Training {name}...")
            
            # Scale features for models that need it
            if name in ['SVR', 'KNN']:
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                self.scalers[name] = scaler
                X_train_use, X_test_use = X_train_scaled, X_test_scaled
            else:
                X_train_use, X_test_use = X_train, X_test
            
            # Hyperparameter tuning
            if config['params']:
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'], 
                    cv=5, 
                    scoring='neg_mean_squared_error',
                    n_jobs=-1
                )
                grid_search.fit(X_train_use, y_train)
                best_model = grid_search.best_estimator_
                logger.info(f"Best parameters for {name}: {grid_search.best_params_}")
            else:
                best_model = config['model']
                best_model.fit(X_train_use, y_train)
            
            # Make predictions
            y_pred = best_model.predict(X_test_use)
            
            # Calculate metrics
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # Store model and scores
            self.models[name] = best_model
            self.model_scores[name] = {
                'MSE': mse,
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2
            }
            
            # Feature importance for tree-based models
            if hasattr(best_model, 'feature_importances_'):
                self.feature_importance[name] = dict(zip(X.columns, best_model.feature_importances_))
            
            logger.info(f"{name} - R2: {r2:.4f}, RMSE: {rmse:.2f}")
        
        return X_train, X_test, y_train, y_test
    
    def save_models(self):
        """Save all trained models and preprocessing objects."""
        logger.info("Saving models and preprocessing objects...")
        
        # Save models
        for name, model in self.models.items():
            joblib.dump(model, f'./src/{name.lower().replace("_", "_")}_model.pkl')
        
        # Save scalers
        for name, scaler in self.scalers.items():
            joblib.dump(scaler, f'./src/{name.lower()}_scaler.pkl')
        
        # Save label encoders
        joblib.dump(self.label_encoders, './src/label_encoders.pkl')
        
        # Save feature importance
        joblib.dump(self.feature_importance, './src/feature_importance.pkl')
        
        # Save model scores
        joblib.dump(self.model_scores, './src/model_scores.pkl')
        
        logger.info("All models and objects saved successfully!")
    
    def generate_report(self):
        """Generate a comprehensive model comparison report."""
        logger.info("Generating model comparison report...")
        
        # Create comparison DataFrame
        comparison_data = []
        for name, scores in self.model_scores.items():
            comparison_data.append({
                'Model': name,
                'R2_Score': scores['R2'],
                'RMSE': scores['RMSE'],
                'MAE': scores['MAE'],
                'MSE': scores['MSE']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('R2_Score', ascending=False)
        
        # Save comparison report
        comparison_df.to_csv('./src/model_comparison_report.csv', index=False)
        
        # Print best model
        best_model = comparison_df.iloc[0]
        logger.info(f"Best performing model: {best_model['Model']} with R2: {best_model['R2_Score']:.4f}")
        
        return comparison_df
    
    def run_training_pipeline(self, data_path):
        """Run the complete training pipeline."""
        logger.info("Starting enhanced house price prediction training pipeline...")
        
        # Load data
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        
        # Extract features
        df = self.extract_features(df)
        
        # Prepare data
        X, y, feature_columns = self.prepare_data(df)
        
        # Train models
        X_train, X_test, y_train, y_test = self.train_models(X, y)
        
        # Save models
        self.save_models()
        
        # Generate report
        comparison_df = self.generate_report()
        
        logger.info("Training pipeline completed successfully!")
        return comparison_df

if __name__ == "__main__":
    # Initialize the predictor
    predictor = EnhancedHousePricePredictor()
    
    # Run training pipeline
    data_path = './data/house_prices.csv'
    results = predictor.run_training_pipeline(data_path)
    
    print("\n" + "="*50)
    print("TRAINING COMPLETED!")
    print("="*50)
    print("\nModel Performance Summary:")
    print(results.to_string(index=False)) 