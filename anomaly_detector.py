import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── STEP 1: Load Dataset ──
print("Step 1: Loading dataset... (this may take 1-2 mins)")
df = pd.read_csv('data/Monday-WorkingHours.pcap_ISCX.csv', encoding='utf-8', low_memory=False)

# ── STEP 2: Clean Data ──
print("Step 2: Cleaning data...")
df.columns = df.columns.str.strip()  # remove spaces from column names
print(f"  Total rows loaded: {len(df)}")
print(f"  Traffic types found: {df['Label'].value_counts().to_dict()}")

df.replace([np.inf, -np.inf], np.nan, inplace=True)  # replace infinity values
df.dropna(inplace=True)  # remove rows with missing values
print(f"  Rows after cleaning: {len(df)}")

# ── STEP 3: Prepare Features ──
print("Step 3: Preparing features...")
le = LabelEncoder()  # converts text labels to numbers
df['Label_Encoded'] = le.fit_transform(df['Label'])

X = df.drop(columns=['Label', 'Label_Encoded'])  # features (everything except label)
X = X.select_dtypes(include=[np.number])          # keep only number columns
y = df['Label_Encoded']                            # target (what we want to predict)
print(f"  Number of features: {X.shape[1]}")
print(f"  Classes: {list(le.classes_)}")

# Scale features (bring all values to same range 0-1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── STEP 4: Isolation Forest (Unsupervised) ──
print("\nStep 4: Running Isolation Forest (anomaly detector)...")
print("  This model finds unusual traffic WITHOUT being told what attacks look like")
iso = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
iso_preds = iso.fit_predict(X_scaled)
anomaly_count = np.sum(iso_preds == -1)
normal_count = np.sum(iso_preds == 1)
print(f"  Normal traffic detected: {normal_count}")
print(f"  Anomalies detected: {anomaly_count}")

# ── STEP 5: Random Forest (Supervised) ──
print("\nStep 5: Training Random Forest classifier...")
print("  This model learns FROM labeled examples to classify attack types")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"  Training on {len(X_train)} samples, testing on {len(X_test)} samples")

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
print("  Training complete!")

# ── STEP 6: Evaluate Model ──
print("\nStep 6: Evaluating model performance...")
y_pred = rf.predict(X_test)
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── STEP 7: Confusion Matrix Chart ──
print("Step 7: Saving confusion matrix chart...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix - Network Intrusion Detection')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("  Saved: confusion_matrix.png")

# ── STEP 8: Feature Importance Chart ──
print("Step 8: Saving feature importance chart...")
importances = rf.feature_importances_
feat_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances})
feat_df = feat_df.sort_values('Importance', ascending=False).head(15)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feat_df, palette='viridis')
plt.title('Top 15 Most Important Network Features for Attack Detection')
plt.tight_layout()
plt.savefig('feature_importance.png')
print("  Saved: feature_importance.png")

# ── STEP 9: Save Models ──
print("Step 9: Saving trained models...")
joblib.dump(rf, 'rf_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(le, 'label_encoder.pkl')
print("  Saved: rf_model.pkl, scaler.pkl, label_encoder.pkl")

print("\n✅ ALL DONE!")
print("You can now run: streamlit run dashboard.py")
