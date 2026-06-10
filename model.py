import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

print("Loading dataset...")
# Load dataset
df = pd.read_csv("dataset/archive")

# Clean column names early to identify target
df.columns = df.columns.str.strip()

# Target column based on dataset
target = "Attack Type"
if target not in df.columns:
    target = "Label" # fallback

print("Balancing dataset...")
# Create a balanced sample: take all malicious rows and a subset of normal rows
malicious_df = df[~df[target].isin(['Normal Traffic', 'BENIGN', 'Normal'])]
normal_df = df[df[target].isin(['Normal Traffic', 'BENIGN', 'Normal'])].sample(n=min(50000, len(df)), random_state=42)

df = pd.concat([malicious_df, normal_df]).sample(frac=1, random_state=42)
print(f"Dataset balanced: {len(df)} total rows ({len(malicious_df)} malicious, {len(normal_df)} normal)")

print("Preprocessing data...")

# Handle missing values
# Replace inf values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)
# Drop rows with NaN
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Encode labels
le = LabelEncoder()
df[target] = le.fit_transform(df[target])

# Split features and target
X = df.drop(target, axis=1)
y = df[target]

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print("Training Random Forest Classifier...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

print("Training Support Vector Machine (LinearSVC)...")
svm_model = LinearSVC(random_state=42, max_iter=2000, dual="auto")
svm_model.fit(X_train, y_train)

print("\n--- Evaluation ---")
models = {'Random Forest': rf_model, 'SVM': svm_model}
best_acc = 0
best_model_name = ""
best_model = None

metrics_data = {}

for name, model in models.items():
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    metrics_data[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-Score': f1}
    
    print(f"\n{name} Results:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    if acc > best_acc:
        best_acc = acc
        best_model_name = name
        best_model = model

print(f"\nBest Model selected: {best_model_name} with Accuracy {best_acc:.4f}")

# Detailed Evaluation for Best Model
y_pred_best = best_model.predict(X_test)
print(f"\nClassification Report ({best_model_name}):")
print(classification_report(y_test, y_pred_best, target_names=le.classes_, zero_division=0))

# Ensure output directories exist
os.makedirs("model", exist_ok=True)
os.makedirs("static/images", exist_ok=True)

print("Saving Best Model...")
# Save model & scaler
joblib.dump(best_model, "model/trained_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(le, "model/label_encoder.pkl")
# Save feature columns to easily extract them later
joblib.dump(list(X.columns), "model/feature_columns.pkl")

# Generate sample for testing
test_sample = X.iloc[0:1].copy()
joblib.dump(test_sample, "model/test_sample.pkl")

print("Generating plots...")
# 1. Plot Accuracy Comparison
names = list(metrics_data.keys())
accuracies = [metrics_data[n]['Accuracy'] for n in names]

plt.figure(figsize=(8, 5))
# using hue and legend=False to avoid future warnings from seaborn
sns.barplot(x=names, y=accuracies, hue=names, palette='viridis', legend=False)
plt.title('Model Accuracy Comparison')
plt.ylim(0, 1.0)
plt.ylabel('Accuracy')
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, f"{v:.4f}", ha='center')
plt.savefig("static/images/accuracy_plot.png")
plt.close()

# 2. Plot Confusion Matrix for Best Model
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title(f'Confusion Matrix ({best_model_name})')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig("static/images/confusion_matrix.png")
plt.close()

print("Done. Files saved to 'model/' and 'static/images/'.")