"""
OPTIMIZED SOLUTION V2 - Smart Product Pricing
Target: 20-30% SMAPE

Key Improvements:
1. Log transformation for price (better for skewed distributions)
2. More aggressive hyperparameters
3. Better feature interactions
4. Optimized ensemble weights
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

print("="*80)
print("OPTIMIZED SOLUTION V2 - Smart Product Pricing Challenge")
print("Target: 20-30% SMAPE")
print("="*80)

# Configuration
USE_LOG_TRANSFORM = True  # KEY IMPROVEMENT
N_FOLDS = 5
RANDOM_SEED = 42

# ============================================================================
# STEP 1: LOAD DATA
# ============================================================================
print("\n[1/6] Loading data...")
train_df = pd.read_csv('dataset/train.csv')
test_df = pd.read_csv('dataset/test.csv')

print(f"✓ Train: {len(train_df):,} | Test: {len(test_df):,}")
print(f"✓ Price range: ${train_df['price'].min():.2f} - ${train_df['price'].max():.2f}")

# ============================================================================
# STEP 2: ENHANCED FEATURE ENGINEERING
# ============================================================================
print("\n[2/6] Extracting enhanced features...")

def extract_features(text):
    """Enhanced feature extraction with better patterns"""
    text_str = str(text)
    text_lower = text_str.lower()
    features = {}
    
    # ===== IPQ (Most Important!) =====
    ipq_patterns = [
        r'ipq[:\s]*(\d+)', r'pack\s+of\s+(\d+)', r'(\d+)\s*pack',
        r'quantity[:\s]*(\d+)', r'count[:\s]*(\d+)', r'set\s+of\s+(\d+)',
        r'(\d+)\s*piece', r'(\d+)\s*pcs', r'(\d+)\s*units?'
    ]
    
    ipq_values = []
    for pattern in ipq_patterns:
        matches = re.findall(pattern, text_lower)
        ipq_values.extend([int(m) for m in matches if m.isdigit()])
    
    ipq = max(ipq_values) if ipq_values else 1
    features['ipq'] = ipq
    features['ipq_log'] = np.log1p(ipq)
    features['ipq_squared'] = ipq ** 2
    features['ipq_inv'] = 1.0 / ipq if ipq > 0 else 0
    features['is_bulk'] = 1 if ipq > 5 else 0
    
    # ===== Numeric Features =====
    numbers = [float(n) for n in re.findall(r'\d+\.?\d*', text_str)]
    if numbers:
        features['num_count'] = len(numbers)
        features['max_num'] = max(numbers)
        features['max_num_log'] = np.log1p(max(numbers))
        features['sum_num'] = sum(numbers)
        features['sum_num_log'] = np.log1p(sum(numbers))
        features['mean_num'] = np.mean(numbers)
        features['std_num'] = np.std(numbers) if len(numbers) > 1 else 0
    else:
        features.update({
            'num_count': 0, 'max_num': 0, 'max_num_log': 0,
            'sum_num': 0, 'sum_num_log': 0, 'mean_num': 0, 'std_num': 0
        })
    
    # Weight (kg, g) - IMPORTANT for price
    weight_match = re.search(r'(\d+\.?\d*)\s*(kg|kilogram|g|gram)', text_lower)
    if weight_match:
        weight_val = float(weight_match.group(1))
        unit = weight_match.group(2)
        if unit in ['g', 'gram']:
            weight_val = weight_val / 1000  # Convert to kg
        features['weight_kg'] = weight_val
        features['weight_log'] = np.log1p(weight_val)
    else:
        features['weight_kg'] = 0
        features['weight_log'] = 0
    
    # Volume
    volume_match = re.search(r'(\d+\.?\d*)\s*(ml|liter|litre|l)', text_lower)
    if volume_match:
        vol = float(volume_match.group(1))
        features['volume_l'] = vol if volume_match.group(2) in ['l', 'liter', 'litre'] else vol/1000
        features['volume_log'] = np.log1p(features['volume_l'])
    else:
        features['volume_l'] = 0
        features['volume_log'] = 0
    
    # ===== Premium/Budget Indicators =====
    premium_words = [
        'premium', 'luxury', 'deluxe', 'professional', 'pro', 'ultra',
        'supreme', 'exclusive', 'elite', 'platinum', 'gold', 'signature'
    ]
    features['premium_count'] = sum(1 for w in premium_words if w in text_lower)
    
    budget_words = ['basic', 'essential', 'economy', 'budget', 'value', 'standard']
    features['budget_count'] = sum(1 for w in budget_words if w in text_lower)
    
    features['price_tier'] = features['premium_count'] - features['budget_count']
    
    # ===== Brand Detection =====
    high_brands = ['apple', 'samsung', 'sony', 'bose', 'nike', 'canon', 'nikon']
    features['premium_brand'] = int(any(b in text_lower for b in high_brands))
    
    # ===== Materials =====
    premium_mat = ['leather', 'steel', 'stainless', 'aluminum', 'wood', 'ceramic']
    features['premium_material'] = sum(1 for m in premium_mat if m in text_lower)
    
    # ===== Technology =====
    tech_words = ['smart', 'digital', 'wireless', 'bluetooth', 'led', 'hd', '4k']
    features['tech_score'] = sum(1 for w in tech_words if w in text_lower)
    
    # ===== Text Stats =====
    words = text_str.split()
    features['char_count'] = len(text_str)
    features['word_count'] = len(words)
    features['char_log'] = np.log1p(len(text_str))
    features['word_log'] = np.log1p(len(words))
    features['avg_word_len'] = np.mean([len(w) for w in words]) if words else 0
    
    # ===== Categories =====
    categories = {
        'electronics': ['electronic', 'computer', 'phone', 'laptop', 'camera'],
        'clothing': ['shirt', 'pant', 'dress', 'clothing', 'wear'],
        'home': ['home', 'furniture', 'kitchen', 'decor'],
        'food': ['food', 'snack', 'grocery', 'organic']
    }
    
    for cat, keywords in categories.items():
        features[f'cat_{cat}'] = int(any(k in text_lower for k in keywords))
    
    # ===== Feature Interactions (KEY for better performance) =====
    features['ipq_x_premium'] = features['ipq'] * features['premium_count']
    features['ipq_x_tech'] = features['ipq'] * features['tech_score']
    features['weight_x_premium'] = features['weight_kg'] * features['premium_count']
    features['chars_per_word'] = features['char_count'] / features['word_count'] if features['word_count'] > 0 else 0
    
    return features

# Extract features
print("   Extracting handcrafted features...")
train_features = [extract_features(t) for t in train_df['catalog_content']]
test_features = [extract_features(t) for t in test_df['catalog_content']]

X_train_hc = pd.DataFrame(train_features)
X_test_hc = pd.DataFrame(test_features)

print(f"✓ Handcrafted: {X_train_hc.shape[1]} features")

# ============================================================================
# STEP 3: ADD EMBEDDINGS
# ============================================================================
print("\n[3/6] Generating embeddings...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

train_emb = embedder.encode(train_df['catalog_content'].tolist(), 
                            batch_size=64, show_progress_bar=True)
test_emb = embedder.encode(test_df['catalog_content'].tolist(),
                          batch_size=64, show_progress_bar=True)

train_emb_df = pd.DataFrame(train_emb, columns=[f'emb_{i}' for i in range(train_emb.shape[1])])
test_emb_df = pd.DataFrame(test_emb, columns=[f'emb_{i}' for i in range(test_emb.shape[1])])

X_train = pd.concat([X_train_hc, train_emb_df], axis=1)
X_test = pd.concat([X_test_hc, test_emb_df], axis=1)

X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

print(f"✓ Total features: {X_train.shape[1]}")

# ============================================================================
# STEP 4: LOG TRANSFORM TARGET (KEY IMPROVEMENT!)
# ============================================================================
print("\n[4/6] Preparing target variable...")

y_train = train_df['price'].values

if USE_LOG_TRANSFORM:
    y_train_transformed = np.log1p(y_train)  # Log transform
    print("✓ Using log transformation for prices")
else:
    y_train_transformed = y_train
    print("✓ Using original prices")

# ============================================================================
# STEP 5: TRAIN WITH OPTIMIZED HYPERPARAMETERS
# ============================================================================
print("\n[5/6] Training optimized models...")

def calculate_smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / denominator) * 100

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

xgb_models = []
lgb_models = []
cv_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_scaled)):
    print(f"\n{'='*60}")
    print(f"Fold {fold + 1}/{N_FOLDS}")
    print(f"{'='*60}")
    
    X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    y_tr, y_val = y_train_transformed[train_idx], y_train_transformed[val_idx]
    y_val_original = y_train[val_idx]
    
    # XGBoost with better hyperparameters
    xgb_model = xgb.XGBRegressor(
        n_estimators=500,      # More trees
        max_depth=8,           # Deeper trees
        learning_rate=0.03,    # Lower learning rate
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,    # Less restrictive
        gamma=0,
        reg_alpha=0.05,        # Less regularization
        reg_lambda=0.5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0
    )
    xgb_model.fit(X_tr, y_tr)
    
    # LightGBM with better hyperparameters
    lgb_model = lgb.LGBMRegressor(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=10,  # Less restrictive
        reg_alpha=0.05,
        reg_lambda=0.5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1
    )
    lgb_model.fit(X_tr, y_tr)
    
    # Predictions (transform back to original scale)
    xgb_pred_log = xgb_model.predict(X_val)
    lgb_pred_log = lgb_model.predict(X_val)
    
    if USE_LOG_TRANSFORM:
        xgb_pred = np.expm1(xgb_pred_log)  # Inverse log transform
        lgb_pred = np.expm1(lgb_pred_log)
    else:
        xgb_pred = xgb_pred_log
        lgb_pred = lgb_pred_log
    
    # Ensure positive
    xgb_pred = np.maximum(xgb_pred, 0.01)
    lgb_pred = np.maximum(lgb_pred, 0.01)
    
    # Ensemble (weighted average - XGBoost tends to be better)
    ensemble_pred = 0.6 * xgb_pred + 0.4 * lgb_pred
    
    xgb_smape = calculate_smape(y_val_original, xgb_pred)
    lgb_smape = calculate_smape(y_val_original, lgb_pred)
    ensemble_smape = calculate_smape(y_val_original, ensemble_pred)
    
    print(f"XGBoost SMAPE: {xgb_smape:.2f}%")
    print(f"LightGBM SMAPE: {lgb_smape:.2f}%")
    print(f"✓ Ensemble SMAPE: {ensemble_smape:.2f}%")
    
    xgb_models.append(xgb_model)
    lgb_models.append(lgb_model)
    cv_scores.append(ensemble_smape)

print(f"\n{'='*60}")
print(f"FINAL CV RESULTS")
print(f"{'='*60}")
print(f"Mean SMAPE: {np.mean(cv_scores):.2f}%")
print(f"Std SMAPE: {np.std(cv_scores):.2f}%")
print(f"Best Fold: {np.min(cv_scores):.2f}%")
print(f"{'='*60}")

# ============================================================================
# STEP 6: FINAL PREDICTIONS
# ============================================================================
print("\n[6/6] Generating final predictions...")

all_predictions = []

for fold in range(N_FOLDS):
    xgb_pred_log = xgb_models[fold].predict(X_test_scaled)
    lgb_pred_log = lgb_models[fold].predict(X_test_scaled)
    
    if USE_LOG_TRANSFORM:
        xgb_pred = np.expm1(xgb_pred_log)
        lgb_pred = np.expm1(lgb_pred_log)
    else:
        xgb_pred = xgb_pred_log
        lgb_pred = lgb_pred_log
    
    fold_pred = 0.6 * xgb_pred + 0.4 * lgb_pred
    all_predictions.append(fold_pred)

final_pred = np.mean(all_predictions, axis=0)
final_pred = np.maximum(final_pred, 0.01)

# Save
submission = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': final_pred
})

submission.to_csv('test_out.csv', index=False)

print("\n" + "="*80)
print("✅ SUBMISSION COMPLETE!")
print("="*80)
print(f"File: test_out.csv")
print(f"Predictions: {len(submission):,}")
print(f"Price range: ${final_pred.min():.2f} - ${final_pred.max():.2f}")
print(f"Mean price: ${final_pred.mean():.2f}")
print(f"Expected SMAPE: ~{np.mean(cv_scores):.2f}%")
print("="*80)
print("\n📤 Ready to submit! Good luck! 🚀")