"""
CPU-OPTIMIZED SOLUTION FOR 8GB RAM
Target: Beat 42.23% SMAPE (Get to 38-42%)
Runtime: ~2 hours
No GPU needed!
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
import xgboost as xgb
import catboost as cb
from sentence_transformers import SentenceTransformer
from PIL import Image
import requests
from io import BytesIO
import re
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("CPU-OPTIMIZED SOLUTION - Beat 42.23% SMAPE!")
print("="*70)

# ============================================================================
# FAST IMAGE FEATURES (CPU-Friendly!)
# ============================================================================

class CPUImageFeatures:
    """Extract image features without GPU"""
    
    def download_image(self, url, timeout=3):
        try:
            response = requests.get(url, timeout=timeout)
            return Image.open(BytesIO(response.content)).convert('RGB')
        except:
            return None
    
    def extract_features(self, img):
        """Extract 20 simple but effective features"""
        if img is None:
            return np.zeros(20)
        
        try:
            # Resize to 32x32 (super fast!)
            img = img.resize((32, 32))
            arr = np.array(img, dtype=float)
            
            features = []
            
            # Color statistics per channel (RGB)
            for channel in range(3):
                ch_data = arr[:, :, channel]
                features.extend([
                    np.mean(ch_data),
                    np.std(ch_data),
                    np.median(ch_data),
                    np.percentile(ch_data, 25),
                    np.percentile(ch_data, 75)
                ])
            
            # Overall statistics
            features.append(np.mean(arr))  # Overall brightness
            features.append(np.std(arr))   # Overall contrast
            features.append(arr[:,:,0].mean() / (arr[:,:,1].mean() + 1))  # R/G ratio
            features.append(arr[:,:,0].mean() / (arr[:,:,2].mean() + 1))  # R/B ratio
            features.append(img.size[0] / img.size[1] if img.size[1] > 0 else 1.0)  # Aspect
            
            return np.array(features[:20])
        except:
            return np.zeros(20)
    
    def process_batch(self, urls, batch_idx=0):
        """Process images in batches"""
        features = []
        for idx, url in enumerate(urls):
            if (batch_idx + idx) % 5000 == 0 and idx > 0:
                print(f"   Images processed: {batch_idx + idx}")
            features.append(self.extract_features(self.download_image(url)))
        return np.array(features)


# ============================================================================
# ENHANCED TEXT FEATURES
# ============================================================================

def extract_text_features(text):
    """Extract 25+ handcrafted features"""
    text_str = str(text)
    text_lower = text_str.lower()
    features = {}
    
    # ===== IPQ (CRITICAL!) =====
    ipq_patterns = [
        r'ipq[:\s]*(\d+)',
        r'pack\s+of\s+(\d+)',
        r'(\d+)\s*pack',
        r'quantity[:\s]*(\d+)',
        r'count[:\s]*(\d+)',
        r'set\s+of\s+(\d+)',
        r'(\d+)\s*piece',
        r'(\d+)\s*ct',
        r'(\d+)\s*count'
    ]
    
    ipq_values = []
    for pattern in ipq_patterns:
        matches = re.findall(pattern, text_lower)
        ipq_values.extend([int(m) for m in matches if m.isdigit()])
    
    ipq = max(ipq_values) if ipq_values else 1
    features['ipq'] = ipq
    features['ipq_log'] = np.log1p(ipq)
    features['ipq_sqrt'] = np.sqrt(ipq)
    features['ipq_inv'] = 1.0 / ipq  # Per-item price indicator!
    features['is_bulk'] = 1 if ipq > 10 else 0
    features['is_mega_bulk'] = 1 if ipq > 50 else 0
    
    # ===== Numbers =====
    numbers = [float(n) for n in re.findall(r'\d+\.?\d*', text_str)]
    if numbers:
        features['max_num'] = max(numbers)
        features['max_num_log'] = np.log1p(max(numbers))
        features['sum_num'] = sum(numbers)
        features['mean_num'] = np.mean(numbers)
        features['num_count'] = len(numbers)
    else:
        features.update({
            'max_num': 0, 'max_num_log': 0, 'sum_num': 0,
            'mean_num': 0, 'num_count': 0
        })
    
    # ===== Weight/Volume =====
    weight_match = re.search(r'(\d+\.?\d*)\s*(oz|ounce|lb|pound|kg|g|gram)', text_lower)
    features['has_weight'] = 1 if weight_match else 0
    features['weight_val'] = float(weight_match.group(1)) if weight_match else 0
    
    volume_match = re.search(r'(\d+\.?\d*)\s*(fl oz|ml|liter|l|gallon)', text_lower)
    features['has_volume'] = 1 if volume_match else 0
    features['volume_val'] = float(volume_match.group(1)) if volume_match else 0
    
    # ===== Premium/Budget =====
    premium_words = ['premium', 'luxury', 'deluxe', 'professional', 'pro', 
                     'ultra', 'supreme', 'gourmet', 'artisan', 'organic']
    features['premium_count'] = sum(1 for w in premium_words if w in text_lower)
    
    budget_words = ['basic', 'economy', 'budget', 'value', 'standard', 
                   'generic', 'essential']
    features['budget_count'] = sum(1 for w in budget_words if w in text_lower)
    
    features['price_tier_score'] = features['premium_count'] - features['budget_count']
    
    # ===== Brands =====
    premium_brands = ['amazon', 'kirkland', 'organic', 'trader', 'whole foods']
    features['has_store_brand'] = int(any(b in text_lower for b in premium_brands))
    
    # ===== Food-specific =====
    food_words = ['food', 'snack', 'drink', 'sauce', 'cookie', 'chips', 'candy']
    features['is_food'] = int(any(w in text_lower for w in food_words))
    
    # ===== Text stats =====
    features['text_length'] = len(text_str)
    features['word_count'] = len(text_str.split())
    features['char_per_word'] = features['text_length'] / max(features['word_count'], 1)
    
    # ===== Critical interactions =====
    features['ipq_x_premium'] = features['ipq'] * features['premium_count']
    features['ipq_x_weight'] = features['ipq'] * features['weight_val']
    features['weight_per_item'] = features['weight_val'] / max(features['ipq'], 1)
    
    return features


# ============================================================================
# MAIN PIPELINE
# ============================================================================

print("\n[1/6] Loading data...")
train_df = pd.read_csv('dataset/train.csv')
test_df = pd.read_csv('dataset/test.csv')
print(f"✓ Train: {len(train_df):,} | Test: {len(test_df):,}")

# ============================================================================
print("\n[2/6] Extracting text features...")

train_text_features = [extract_text_features(t) for t in train_df['catalog_content']]
test_text_features = [extract_text_features(t) for t in test_df['catalog_content']]

X_train_hc = pd.DataFrame(train_text_features)
X_test_hc = pd.DataFrame(test_text_features)
print(f"✓ Handcrafted: {X_train_hc.shape[1]} features")

# Text embeddings
print("   Generating embeddings...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')
train_emb = embedder.encode(train_df['catalog_content'].tolist(), 
                            batch_size=32, show_progress_bar=True)
test_emb = embedder.encode(test_df['catalog_content'].tolist(),
                           batch_size=32, show_progress_bar=True)

train_emb_df = pd.DataFrame(train_emb, columns=[f'emb_{i}' for i in range(384)])
test_emb_df = pd.DataFrame(test_emb, columns=[f'emb_{i}' for i in range(384)])

X_train_text = pd.concat([X_train_hc, train_emb_df], axis=1)
X_test_text = pd.concat([X_test_hc, test_emb_df], axis=1)
print(f"✓ Total text features: {X_train_text.shape[1]}")

# ============================================================================
print("\n[3/6] Extracting image features...")
print("   This will take 15-20 minutes...")

img_extractor = CPUImageFeatures()

print("   Processing training images...")
train_img = img_extractor.process_batch(train_df['image_link'].tolist())

print("   Processing test images...")
test_img = img_extractor.process_batch(test_df['image_link'].tolist())

train_img_df = pd.DataFrame(train_img, columns=[f'img_{i}' for i in range(20)])
test_img_df = pd.DataFrame(test_img, columns=[f'img_{i}' for i in range(20)])

print(f"✓ Image features: {train_img_df.shape[1]}")

# Combine all
X_train = pd.concat([X_train_text, train_img_df], axis=1).fillna(0)
X_test = pd.concat([X_test_text, test_img_df], axis=1).fillna(0)

print(f"✓ TOTAL FEATURES: {X_train.shape[1]}")

# ============================================================================
print("\n[4/6] Preparing target...")
y_train = train_df['price'].values
y_train_log = np.log1p(y_train)
print("✓ Using log transformation")

# ============================================================================
print("\n[5/6] Training optimized models...")
print("   Using 10-fold CV for stability...")

def calculate_smape(y_true, y_pred):
    return np.mean(np.abs(y_pred - y_true) / ((np.abs(y_true) + np.abs(y_pred)) / 2)) * 100

scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

kf = KFold(n_splits=10, shuffle=True, random_state=42)

xgb_models = []
cat_models = []
cv_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train_scaled)):
    print(f"\n{'─'*50}")
    print(f"Fold {fold + 1}/10")
    print(f"{'─'*50}")
    
    X_tr, X_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    y_tr, y_val = y_train_log[train_idx], y_train_log[val_idx]
    y_val_orig = y_train[val_idx]
    
    # XGBoost (aggressive settings)
    xgb_model = xgb.XGBRegressor(
        n_estimators=2000,
        max_depth=12,
        learning_rate=0.01,
        subsample=0.7,
        colsample_bytree=0.7,
        min_child_weight=1,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    xgb_model.fit(X_tr, y_tr)
    
    # CatBoost (great for CPU!)
    cat_model = cb.CatBoostRegressor(
        iterations=1500,
        depth=10,
        learning_rate=0.02,
        random_seed=42,
        verbose=False,
        thread_count=-1
    )
    cat_model.fit(X_tr, y_tr)
    
    # Predictions
    xgb_pred = np.expm1(xgb_model.predict(X_val))
    cat_pred = np.expm1(cat_model.predict(X_val))
    
    # Ensemble (80% XGBoost, 20% CatBoost)
    ensemble_pred = 0.8 * xgb_pred + 0.2 * cat_pred
    ensemble_pred = np.maximum(ensemble_pred, 0.01)
    
    smape = calculate_smape(y_val_orig, ensemble_pred)
    cv_scores.append(smape)
    
    print(f"XGBoost: {calculate_smape(y_val_orig, xgb_pred):.2f}%")
    print(f"CatBoost: {calculate_smape(y_val_orig, cat_pred):.2f}%")
    print(f"✓ Ensemble: {smape:.2f}%")
    
    xgb_models.append(xgb_model)
    cat_models.append(cat_model)

print(f"\n{'='*60}")
print(f"FINAL CV RESULTS")
print(f"{'='*60}")
print(f"Mean SMAPE: {np.mean(cv_scores):.2f}%")
print(f"Std SMAPE: {np.std(cv_scores):.2f}%")
print(f"Best Fold: {np.min(cv_scores):.2f}%")
print(f"Worst Fold: {np.max(cv_scores):.2f}%")
print(f"{'='*60}")

# ============================================================================
print("\n[6/6] Final predictions...")

all_preds = []
for xgb_m, cat_m in zip(xgb_models, cat_models):
    xgb_p = np.expm1(xgb_m.predict(X_test_scaled))
    cat_p = np.expm1(cat_m.predict(X_test_scaled))
    all_preds.append(0.8 * xgb_p + 0.2 * cat_p)

final_pred = np.mean(all_preds, axis=0)
final_pred = np.maximum(final_pred, 0.01)

submission = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': final_pred
})
submission.to_csv('test_out.csv', index=False)

print("\n" + "="*70)
print("✅ CPU-OPTIMIZED SOLUTION COMPLETE!")
print("="*70)
print(f"📁 File: test_out.csv")
print(f"📊 Predictions: {len(submission):,}")
print(f"\n💰 Price Statistics:")
print(f"   Min: ${final_pred.min():.2f}")
print(f"   Max: ${final_pred.max():.2f}")
print(f"   Mean: ${final_pred.mean():.2f}")
print(f"   Median: ${np.median(final_pred):.2f}")
print(f"\n🎯 Expected SMAPE: {np.mean(cv_scores):.2f}%")
print(f"🎖️ Target to Beat: 42.23%")
if np.mean(cv_scores) < 42.23:
    print("🏆 YOU SHOULD BEAT 4TH PLACE!")
else:
    print("📈 Close! Try next optimization round")
print("="*70)