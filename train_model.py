import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ---- Load data (skip the malformed row) ----
df = pd.read_csv('dataset.csv', on_bad_lines='skip', engine='python', header=0)
print(f"Loaded {len(df)} samples")
print(f"Total columns: {len(df.columns)}")

# ---- Split features and labels ----
# Last column is the gesture label, everything else is landmark data
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("\nSamples per gesture:")
print(y.value_counts())

# ---- Train/test split ----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Train the model ----
print("\n🔧 Training model...")
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ---- Evaluate ----
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Test Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ---- Save the trained model ----
joblib.dump(model, 'gesture_model.pkl')
print("\n💾 Model saved as 'gesture_model.pkl'")