import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# STEP 1: Load the data
print("Loading data...")
train = pd.read_csv('dataset/train.csv')
test = pd.read_csv('dataset/test.csv')

print(f"Training data: {len(train)} products")
print(f"Test data: {len(test)} products")

# STEP 2: Simple feature extraction
def extract_simple_features(text):
    """Extract basic features from product description"""
    features = {}
    
    # Count how many words
    features['word_count'] = len(str(text).split())
    
    # Count how many numbers appear
    features['number_count'] = sum(c.isdigit() for c in str(text))
    
    # Length of text
    features['text_length'] = len(str(text))
    
    # Check for premium words
    premium_words = ['premium', 'luxury', 'professional', 'deluxe']
    features['is_premium'] = any(word in str(text).lower() for word in premium_words)
    
    return features

# STEP 3: Extract features for all products
print("\nExtracting features...")
train_features = train['catalog_content'].apply(extract_simple_features)
test_features = test['catalog_content'].apply(extract_simple_features)

# Convert to dataframe
X_train = pd.DataFrame(train_features.tolist())
X_test = pd.DataFrame(test_features.tolist())
y_train = train['price']

print(f"Features extracted: {X_train.shape[1]} features per product")

# STEP 4: Train a simple model
print("\nTraining model...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("✓ Model trained!")

# STEP 5: Make predictions
print("\nMaking predictions...")
predictions = model.predict(X_test)

# STEP 6: Create submission file
submission = pd.DataFrame({
    'sample_id': test['sample_id'],
    'price': predictions
})

submission.to_csv('test_out.csv', index=False)

print("\n✅ SUCCESS!")
print(f"Predictions saved to: test_out.csv")
print(f"Average predicted price: ${predictions.mean():.2f}")