#
# EMERGENCY SCRIPT - 30 MINUTE RUNTIME
#

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import RobustScaler
from scipy.sparse import hstack
import lightgbm as lgb
import re
import warnings
warnings.filterwarnings('ignore')

def extract_features(text):
    """A slightly simplified feature extractor for speed."""
    text_lower = str(text).lower()
    f = {}
    ipq_patterns = [
        r'ipq[:\s]*(\d+)', r'pack\s+of\s+(\d+)', r'(\d+)\s*pack',
        r'count[:\s]*(\d+)', r'(\d+)\s*ct', r'(\d+)\s*count'
    ]
    ipq_vals = [int(m) for p in ipq_patterns for m in re.findall(p, text_lower) if m.isdigit()]
    ipq = max(ipq_vals) if ipq_vals else 1
    f['ipq'] = ipq
    f['ipq_log'] = np.log1p(ipq)
    premium_words = ['premium', 'luxury', 'organic', 'professional']
    f['premium_score'] = sum(1 for w in premium_words if w in text_lower)
    f['word_count'] = len(str(text).split())
    f['ipq_x_premium'] = ipq * f['premium_score']
    return f

def main():
    print("="*70)
    print("EMERGENCY SCRIPT - RUNNING FAST!")
    print("="*70)

    # 1. Load Data
    train = pd.read_csv('dataset/train.csv')
    test = pd.read_csv('dataset/test.csv')

    # 2. Fast Feature Engineering
    print("[1/3] Extracting features... (fast)")
    X_train_hc = pd.DataFrame([extract_features(t) for t in train['catalog_content']])
    X_test_hc = pd.DataFrame([extract_features(t) for t in test['catalog_content']])

    # 3. Use TF-IDF instead of Embeddings (MUCH FASTER)
    print("[2/3] Vectorizing text with TF-IDF... (very fast)")
    vectorizer = TfidfVectorizer(
        max_features=40000,  # More features as this is our main text source now
        ngram_range=(1, 2),  # Use single words and word pairs
        token_pattern=r'\b[a-zA-Z0-9]+\b' # Allow numbers in tokens
    )
    X_train_text = vectorizer.fit_transform(train['catalog_content'].str.lower())
    X_test_text = vectorizer.transform(test['catalog_content'].str.lower())

    # 4. Combine Features
    # Use hstack to combine sparse TF-IDF matrix with dense handcrafted features
    X_train_full = hstack([X_train_text, X_train_hc.values]).tocsr()
    X_test_full = hstack([X_test_text, X_test_hc.values]).tocsr()

    # 5. Prepare Target Variable
    y_log = np.log1p(train['price'].values)
    # Clip target variable to handle extreme outliers
    y_log = np.clip(y_log, np.percentile(y_log, 1), np.percentile(y_log, 99))
    
    # 6. Train a SINGLE fast model on ALL data (NO CROSS-VALIDATION)
    print("[3/3] Training single LightGBM model... (fast)")
    lgb_model = lgb.LGBMRegressor(
        objective='regression_l1', # MAE is robust
        n_estimators=2000,         # A solid number of trees
        learning_rate=0.015,
        num_leaves=40,
        max_depth=10,
        subsample=0.7,
        colsample_bytree=0.7,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    
    lgb_model.fit(X_train_full, y_log)
    
    # 7. Predict and Save
    print("Creating final submission file...")
    log_preds = lgb_model.predict(X_test_full)
    final_price = np.expm1(log_preds)
    final_price = np.maximum(final_price, 0.01) # Ensure prices are positive

    submission_df = pd.DataFrame({'sample_id': test['sample_id'], 'price': final_price})
    submission_df.to_csv('emergency_submission.csv', index=False)
    
    print("\n" + "="*70)
    print("✅ DONE! File created: emergency_submission.csv")
    print("SUBMIT THIS FILE NOW!")
    print("="*70)

if __name__ == "__main__":
    main()