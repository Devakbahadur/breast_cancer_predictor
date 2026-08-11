import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import pickle

# Load data
df = pd.read_csv(
    'https://confrecordings.ams3.digitaloceanspaces.com/breast-cancer-wisconsin.data',
    header=None
)

# Column names
df.columns = ['a','b','c','d','e','f','g','h','i','j','class']

# Clean data
df = df[~df.isin(['?']).any(axis=1)]
df = df.astype(float)

# Convert class
df.iloc[:,10] = df.iloc[:,10].replace({2:0, 4:1})

# Split
y = df['class']
X = df.drop('class', axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# Model (FIXED version)
model = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LogisticRegression(max_iter=2000, class_weight='balanced'))
])

model.fit(X_train, y_train)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model trained and saved successfully!")
