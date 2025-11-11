import pandas as pd
import numpy as np
import joblib
import pickle
import os

class MovieRatingPredictor:
    """
    Movie Rating Prediction System - Inference Class
    Loads optimized models and preprocessing objects for prediction.
    """

    def __init__(self, model_path='models/'):
        # Correct the path for deployment in a standard directory structure
        self.model_path = model_path
        self.regressor = None
        self.classifier = None
        self.scaler = None
        self.feature_names = None
        self.load_models()

    def load_models(self):
        """Load trained models (XGBoost, Stacking) and preprocessing (Scaler, Features)"""
        
        # Define expected file names
        regressor_file = os.path.join(self.model_path, 'best_xgb_regressor.pkl')
        classifier_file = os.path.join(self.model_path, 'best_stacking_classifier.pkl')
        scaler_file = os.path.join(self.model_path, 'scaler.pkl')
        features_file = os.path.join(self.model_path, 'feature_names.pkl')

        try:
            # Load all required components
            self.regressor = joblib.load(regressor_file)
            self.classifier = joblib.load(classifier_file)
            self.scaler = joblib.load(scaler_file)
            with open(features_file, 'rb') as f:
                self.feature_names = pickle.load(f)

        except FileNotFoundError as e:
            # Reroute error to Streamlit app
            raise FileNotFoundError(f"One or more required model files not found. Check path: {e}")
        except Exception as e:
            raise Exception(f"Error loading models or preprocessing objects: {e}")

    def preprocess_input(self, input_data):
        """
        Preprocess input data to match training format:
        1. Create DataFrame with all expected feature columns.
        2. Fill missing features (e.g., unselected genres) with 0.
        3. Scale features using the fitted StandardScaler.
        """
        
        # 1. Create a DataFrame with all expected feature names
        input_df = pd.DataFrame([input_data])
        
        # 2. Reindex to ensure all features are present and in the correct order
        # Missing columns (unselected genres) will be NaN, which we fill with 0
        input_df = input_df.reindex(columns=self.feature_names, fill_value=0)

        # 3. Scale features
        # Note: We pass the DataFrame directly to the scaler
        input_scaled = self.scaler.transform(input_df)
        
        # Return as a DataFrame for consistent prediction interface
        return pd.DataFrame(input_scaled, columns=self.feature_names)

    def predict(self, input_data):
        """Make predictions for both regression and classification"""
        
        if not all([self.regressor, self.classifier, self.scaler, self.feature_names]):
            return {'error': "Models not fully loaded. Check the deployment path."}

        try:
            # Preprocess input
            processed_data = self.preprocess_input(input_data)

            # Make predictions
            rating_pred = self.regressor.predict(processed_data)[0]
            
            # Predict class and probability
            class_pred = self.classifier.predict(processed_data)[0]
            class_proba = self.classifier.predict_proba(processed_data)[0]

            high_proba = class_proba[1]

            # Determine confidence level
            if high_proba > 0.85 or high_proba < 0.15:
                confidence = 'HIGH'
            elif high_proba > 0.7 or high_proba < 0.3:
                confidence = 'MEDIUM'
            else:
                confidence = 'LOW'

            return {
                'predicted_rating': round(np.clip(rating_pred, 1, 10), 2), # Clip for safety
                'is_high_rated': bool(class_pred),
                'high_rating_probability': round(high_proba, 3),
                'confidence': confidence
            }

        except Exception as e:
            return {'error': f"Prediction execution failed: {e}"}

# Example usage (for local testing/TASK 4)
if __name__ == "__main__":
    # Assuming models are saved in the project root's 'models' folder for local script execution
    # For the Streamlit app, the path will be 'movie_rating_project/models/'
    predictor = MovieRatingPredictor(model_path='../models/') 

    # Test data mimicking a potential high-rated movie
    test_data = {
        'log_budget': 17.5,
        'log_revenue': 19.0,
        'log_num_reviews': 7.0,
        'duration': 135,
        'Action': 1,
        'Drama': 1,
        'Sci-Fi': 1
    }

    result = predictor.predict(test_data)
    print("🎬 Movie Rating Prediction (Inference Script Test):")
    for key, value in result.items():
        print(f"  {key}: {value}")
