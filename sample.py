# Run this and share the output:
import pandas as pd
train = pd.read_csv('dataset/train.csv')
print(train.head(3))
print("\nPrice statistics:")
print(train['price'].describe())