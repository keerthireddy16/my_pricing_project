#
# HYBRID SPRINT SCRIPT - 70 MINUTE RUNTIME
# Target: Beat 52.291
#

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
import lightgbm as lgb
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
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
    print("HYBRID SPRINT SCRIPT - FINAL ATTEMPT!")
    print("="*70)

    # 1. Load Data
    train = pd.read_csv('dataset/train.csv')
    test = pd.read_csv('dataset/test.csv')

    # 2. Handcrafted Features (fast)
    print("[1/5] Extracting features...")
    X_train_hc = pd.DataFrame([extract_features(t) for t in train['catalog_content']])
    X_test_hc = pd.DataFrame([extract_features(t) for t in test['catalog_content']])

    # 3. TF-IDF Features (fast)
    print("[2/5] Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=40000,
        ngram_range=(1, 2),
        token_pattern=r'\b[a-zA-Z0-9]+\b'
    )
    X_train_text = vectorizer.fit_transform(train['catalog_content'].str.lower())
    X_test_text = vectorizer.transform(test['catalog_content'].str.lower())

    # 4. Semantic Embedding Features (THE SLOW PART: ~45-55 minutes)
    print("[3/5] Generating semantic embeddings (this is the slow step)...")
    # Increase batch_size for a potential speedup
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    train_emb = embedder.encode(train['catalog_content'].tolist(), batch_size=128, show_progress_bar=True)
    test_emb = embedder.encode(test['catalog_content'].tolist(), batch_size=128, show_progress_bar=True)

    # Reduce dimensions to make training faster
    print("[4/5] Compressing embeddings...")
    svd = TruncatedSVD(n_components=128, random_state=42) # Compress 384 dims -> 128
    train_emb_reduced = svd.fit_transform(train_emb)
    test_emb_reduced = svd.transform(test_emb)

    # 5. Combine ALL features and Train
    print("[5/5] Combining features and training final model...")
    # Combine TF-IDF (sparse), embeddings (dense), and handcrafted (dense)
    X_train_full = hstack([X_train_text, train_emb_reduced, X_train_hc.values]).tocsr()
    X_test_full = hstack([X_test_text, test_emb_reduced, X_test_hc.values]).tocsr()

    y_log = np.log1p(train['price'].values)
    y_log = np.clip(y_log, np.percentile(y_log, 1), np.percentile(y_log, 99))
    
    # Use slightly more powerful parameters now that we have better features
    lgb_model = lgb.LGBMRegressor(
        objective='regression_l1',
        n_estimators=2500, # More trees
        learning_rate=0.01,
        num_leaves=50,      # More complex leaves
        max_depth=12,
        subsample=0.7,
        colsample_bytree=0.7,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    
    lgb_model.fit(X_train_full, y_log)
    
    # 6. Predict and Save
    print("Creating final submission file...")
    log_preds = lgb_model.predict(X_test_full)
    final_price = np.expm1(log_preds)
    final_price = np.maximum(final_price, 0.01)

    submission_df = pd.DataFrame({'sample_id': test['sample_id'], 'price': final_price})
    submission_df.to_csv('hybrid_sprint_submission.csv', index=False)
    
    print("\n" + "="*70)
    print("✅ DONE! File created: hybrid_sprint_submission.csv")
    print("SUBMIT THIS FILE IMMEDIATELY!")
    print("="*70)

if __name__ == "__main__":
    main()