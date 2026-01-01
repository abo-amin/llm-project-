import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score  # Added for R^2 evaluation
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
import os

# Define paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'StudentsPerformance.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'model_data.pkl')
ANALYSIS_PATH = os.path.join(BASE_DIR, 'analysis_data.pkl')

print(f"Loading data from: {DATA_PATH}")

try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print("Error: StudentsPerformance.csv not found in the parent directory.")
    exit(1)

# --- Preprocessing ---
categorical_cols = [
    'gender', 'race/ethnicity',
    'parental level of education',
    'lunch', 'test preparation course'
]

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# --- 1. Regression (Actual vs Predicted) ---
# Features for regression (include reading/writing for high accuracy)
X = df.drop(['math score'], axis=1)
y = df['math score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# KNN
knn = KNeighborsRegressor(n_neighbors=4)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)

# # Random Forest
# rf = RandomForestRegressor(n_estimators=100, random_state=42)
# rf.fit(X_train, y_train)
# y_pred_rf = rf.predict(X_test)

# Compute R^2 scores
r2_lr = r2_score(y_test, y_pred_lr)
r2_knn = r2_score(y_test, y_pred_knn)
# r2_rf = r2_score(y_test, y_pred_rf)

print(f"R^2 Linear Regression: {r2_lr:.4f}")
print(f"R^2 KNN Regressor: {r2_knn:.4f}")
# print(f"R^2 Random Forest: {r2_rf:.4f}")
# --- 2. Clustering (KMeans) ---
# Using relevant features for clustering: math, reading, writing
clustering_features = ['math score', 'reading score', 'writing score']
X_cluster = df[clustering_features]

scaler = StandardScaler()
X_cluster_scaled = scaler.fit_transform(X_cluster)

# Elbow Method Data
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_cluster_scaled)
    wcss.append(kmeans.inertia_)

# Final Cluster
kmeans_final = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans_final.fit_predict(X_cluster_scaled)

# Save Artifacts for App (Inference)
# SWITCHING TO LINEAR REGRESSION AS MAIN MODEL
artifacts = {
    'model': lr, 
    'encoders': encoders,
    'feature_names': list(X.columns)
}
joblib.dump(artifacts, MODEL_PATH)
print(f"Inference objects saved to {MODEL_PATH} (Using Linear Regression)")

# Save Analysis Data for Charts
analysis_data = {
    # For Regression Plot
    'y_test': y_test.tolist(),
    'y_pred_lr': y_pred_lr.tolist(),
    'y_pred_knn': y_pred_knn.tolist(),
    
    # R^2 scores
    'r2_lr': r2_lr,
    'r2_knn': r2_knn,
    
    # For Elbow Plot
    'wcss': wcss,
    
    # For Cluster Plot
    'cluster_points': X_cluster_scaled.tolist(), # [math, reading, writing]
    'cluster_labels': y_kmeans.tolist(),
    'cluster_centers': kmeans_final.cluster_centers_.tolist()
}
joblib.dump(analysis_data, ANALYSIS_PATH)
print(f"Analysis data saved to {ANALYSIS_PATH}")
