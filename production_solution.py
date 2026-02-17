"""
Smart Product Pricing Challenge - Production Solution
Optimized for speed, accuracy, and compliance
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
import xgboost as xgb
import lightgbm as lgb
from sentence_transformers import SentenceTransformer
import re
import warnings
warnings.filterwarnings('ignore')

class ProductPricePredictor:
    """Complete pipeline for product price prediction"""
    
    def __init__(self, use_embeddings=True, n_folds=5):
        self.use_embeddings = use_embeddings
        self.n_folds = n_folds
        self.scaler = RobustScaler()
        self.models = []
        
        if use_embeddings:
            print("Loading sentence transformer model...")
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    def extract_features(self, df):
        """Extract all features from catalog content"""
        print(f"Extracting features from {len(df)} samples...")
        
        features_list = []
        
        for idx, text in enumerate(df['catalog_content']):
            if idx % 10000 == 0:
                print(f"  Processing sample {idx}/{len(df)}")
            
            features = self._extract_single_sample(text)
            features_list.append(features)
        
        handcrafted = pd.DataFrame(features_list)
        
        # Add embeddings if enabled
        if self.use_embeddings:
            print("Generating text embeddings...")
            embeddings = self.embedder.encode(
                df['catalog_content'].tolist(), 
                batch_size=64, 
                show_progress_bar=True
            )
            embed_df = pd.DataFrame(
                embeddings, 
                columns=[f'embed_{i}' for i in range(embeddings.shape[1])]
            )
            return pd.concat([handcrafted, embed_df], axis=1)
        
        return handcrafted
    
    def _extract_single_sample(self, text):
        """Extract features from a single text sample"""
        text_str = str(text)
        text_lower = text_str.lower()
        features = {}
        
        # ============ IPQ Features ============
        ipq_patterns = [
            r'IPQ[:\s]*(\d+)',
            r'pack\s+of\s+(\d+)',
            r'(\d+)\s*pack',
            r'quantity[:\s]*(\d+)',
            r'count[:\s]*(\d+)',
            r'set\s+of\s+(\d+)'
        ]
        ipq_values = []
        for pattern in ipq_patterns:
            matches = re.findall(pattern, text_str, re.IGNORECASE)
            ipq_values.extend([int(m) for m in matches])
        
        ipq = max(ipq_values) if ipq_values else 1
        features['ipq'] = ipq
        features['ipq_log'] = np.log1p(ipq)
        features['has_multipack'] = 1 if ipq > 1 else 0
        
        # ============ Numeric Features ============
        numbers = [float(n) for n in re.findall(r'\d+\.?\d*', text_str)]
        
        if numbers:
            features['num_count'] = len(numbers)
            features['max_num'] = max(numbers)
            features['min_num'] = min(numbers)
            features['mean_num'] = np.mean(numbers)
            features['sum_num'] = sum(numbers)
            features['range_num'] = max(numbers) - min(numbers)
        else:
            features.update({
                'num_count': 0, 'max_num': 0, 'min_num': 0,
                'mean_num': 0, 'sum_num': 0, 'range_num': 0
            })
        
        # Extract specific measurements
        weight_match = re.search(r'(\d+\.?\d*)\s*(kg|g|lb|oz|gram)', text_lower)
        features['weight'] = float(weight_match.group(1)) if weight_match else 0
        
        volume_match = re.search(r'(\d+\.?\d*)\s*(ml|liter|l|oz)', text_lower)
        features['volume'] = float(volume_match.group(1)) if volume_match else 0
        
        # ============ Price Indicator Words ============
        premium_words = ['premium', 'luxury', 'deluxe', 'professional', 'pro', 
                        'ultra', 'supreme', 'exclusive', 'elite', 'platinum']
        features['premium_count'] = sum(1 for w in premium_words if w in text_lower)
        
        budget_words = ['basic', 'essential', 'economy', 'budget', 'value', 
                       'standard', 'simple']
        features['budget_count'] = sum(1 for w in budget_words if w in text_lower)
        
        # ============ Brand Detection ============
        premium_brands = ['apple', 'samsung', 'sony', 'bose', 'nike', 'adidas', 
                         'canon', 'nikon', 'bosch']
        features['has_premium_brand'] = int(any(b in text_lower for b in premium_brands))
        
        mid_brands = ['amazon', 'basics', 'generic', 'motorola']
        features['has_mid_brand'] = int(any(b in text_lower for b in mid_brands))
        
        # ============ Material & Quality ============
        premium_materials = ['leather', 'steel', 'stainless', 'aluminum', 
                            'titanium', 'wood', 'ceramic', 'glass']
        features['premium_material'] = sum(1 for m in premium_materials if m in text_lower)
        
        # ============ Technology Keywords ============
        tech_words = ['smart', 'digital', 'wireless', 'bluetooth', 'led', 
                     'lcd', 'hd', '4k', 'automatic', 'rechargeable']
        features['tech_score'] = sum(1 for w in tech_words if w in text_lower)
        
        # ============ Text Statistics ============
        words = text_str.split()
        features['text_len'] = len(text_str)
        features['word_count'] = len(words)
        features['avg_word_len'] = np.mean([len(w) for w in words]) if words else 0
        features['upper_ratio'] = sum(1 for c in text_str if c.isupper()) / len(text_str) if text_str else 0
        features['digit_ratio'] = sum(1 for c in text_str if c.isdigit()) / len(text_str) if text_str else 0
        
        # ============ Category Indicators ============
        categories = {
            'electronics': ['electronic', 'computer', 'phone', 'laptop', 'tablet'],
            'clothing': ['shirt', 'pant', 'dress', 'shoe', 'clothing'],
            'home': ['home', 'furniture', 'decor', 'kitchen'],
            'beauty': ['beauty', 'cosmetic', 'makeup', 'skincare'],
            'sports': ['sport', 'fitness', 'exercise', 'outdoor']
        }
        
        for cat, keywords in categories.items():
            features[f'cat_{cat}'] = int(any(k in text_lower for k in keywords))
        
        return features
    
    def train(self, X, y):
        """Train ensemble model with cross-validation"""
        print(f"\nTraining ensemble with {self.n_folds}-fold CV...")
        
        X_scaled = self.scaler.fit_transform(X)
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=42)
        
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_scaled)):
            print(f"\n{'='*60}")
            print(f"Fold {fold + 1}/{self.n_folds}")
            print(f"{'='*60}")
            
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train XGBoost
            print("Training XGBoost...")
            xgb_model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1
            )
            xgb_model.fit(X_train, y_train, verbose=False)
            
            # Train LightGBM
            print("Training LightGBM...")
            lgb_model = lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            lgb_model.fit(X_train, y_train)
            
            # Store models
            self.models.append({
                'xgb': xgb_model,
                'lgb': lgb_model
            })
            
            # Validate
            xgb_pred = xgb_model.predict(X_val)
            lgb_pred = lgb_model.predict(X_val)
            ensemble_pred = 0.5 * xgb_pred + 0.5 * lgb_pred
            
            fold_smape = self._calculate_smape(y_val, ensemble_pred)
            cv_scores.append(fold_smape)
            
            print(f"XGBoost SMAPE: {self._calculate_smape(y_val, xgb_pred):.2f}%")
            print(f"LightGBM SMAPE: {self._calculate_smape(y_val, lgb_pred):.2f}%")
            print(f"Ensemble SMAPE: {fold_smape:.2f}%")
        
        print(f"\n{'='*60}")
        print(f"CROSS-VALIDATION RESULTS")
        print(f"{'='*60}")
        print(f"Mean CV SMAPE: {np.mean(cv_scores):.2f}%")
        print(f"Std CV SMAPE: {np.std(cv_scores):.2f}%")
        print(f"{'='*60}\n")
        
        return np.mean(cv_scores)
    
    def predict(self, X):
        """Predict using ensemble of all folds"""
        X_scaled = self.scaler.transform(X)
        
        all_predictions = []
        
        for fold_models in self.models:
            xgb_pred = fold_models['xgb'].predict(X_scaled)
            lgb_pred = fold_models['lgb'].predict(X_scaled)
            fold_pred = 0.5 * xgb_pred + 0.5 * lgb_pred
            all_predictions.append(fold_pred)
        
        # Average across all folds
        final_pred = np.mean(all_predictions, axis=0)
        
        # Ensure positive prices
        final_pred = np.maximum(final_pred, 0.01)
        
        return final_pred
    
    @staticmethod
    def _calculate_smape(y_true, y_pred):
        """Calculate SMAPE metric"""
        numerator = np.abs(y_pred - y_true)
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        return np.mean(numerator / denominator) * 100


def main():
    """Main execution pipeline"""
    
    print("="*70)
    print("SMART PRODUCT PRICING CHALLENGE - SOLUTION")
    print("="*70)
    print("Compliant with all challenge rules - No external data used")
    print("="*70)
    
    # Load data
    print("\n[1/5] Loading datasets...")
    train_df = pd.read_csv('dataset/train.csv')
    test_df = pd.read_csv('dataset/test.csv')
    
    print(f"✓ Training samples: {len(train_df):,}")
    print(f"✓ Test samples: {len(test_df):,}")
    print(f"✓ Price range: ${train_df['price'].min():.2f} - ${train_df['price'].max():.2f}")
    
    # Initialize predictor
    print("\n[2/5] Initializing predictor...")
    predictor = ProductPricePredictor(use_embeddings=True, n_folds=5)
    
    # Extract features
    print("\n[3/5] Extracting features...")
    X_train = predictor.extract_features(train_df)
    X_test = predictor.extract_features(test_df)
    y_train = train_df['price']
    
    # Handle missing values
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)
    
    print(f"✓ Total features extracted: {X_train.shape[1]}")
    
    # Train model
    print("\n[4/5] Training model...")
    cv_score = predictor.train(X_train, y_train)
    
    # Predict
    print("\n[5/5] Generating predictions...")
    test_predictions = predictor.predict(X_test)
    
    # Create submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': test_predictions
    })
    
    # Save
    output_path = 'test_out.csv'
    submission.to_csv(output_path, index=False)
    
    # Summary
    print("\n" + "="*70)
    print("SUBMISSION SUMMARY")
    print("="*70)
    print(f"✓ Predictions generated: {len(submission):,}")
    print(f"✓ Price range: ${test_predictions.min():.2f} - ${test_predictions.max():.2f}")
    print(f"✓ Mean price: ${test_predictions.mean():.2f}")
    print(f"✓ Median price: ${np.median(test_predictions):.2f}")
    print(f"✓ Expected SMAPE: ~{cv_score:.2f}%")
    print(f"✓ Output saved: {output_path}")
    print("="*70)
    print("\n✅ Solution complies with all challenge rules")
    print("✅ No external data or price lookup used")
    print("✅ All models are open-source (MIT/Apache 2.0)")
    print("="*70)


if __name__ == "__main__":
    main()