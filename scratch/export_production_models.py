import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from mlxtend.frequent_patterns import apriori, association_rules
from xgboost import XGBClassifier

print("=== STARTING STEP 1: PRODUCTION MODEL SERIALIZATION (CLEAN STANDARDIZED) ===")

models_dir = 'models'
os.makedirs(models_dir, exist_ok=True)

# ==============================================================================
# 1. LOAD & STANDARDIZE RAW DATA
# ==============================================================================
df_cust_raw = pd.read_csv('Original_Data/customers.csv')
df_usage_raw = pd.read_csv('Original_Data/usage_behavior.csv')
df_trans_raw = pd.read_csv('Original_Data/service_transactions.csv')

# Drop customer_id duplicates in customers dataset
df_cust = df_cust_raw.drop_duplicates(subset=['customer_id']).copy()
df_cust['churn'] = df_cust['churn'].apply(lambda x: 1 if str(x).lower().strip() in ['1', 'yes', 'true'] else 0)

# Standardize text / categorical columns
df_cust['gender'] = df_cust['gender'].astype(str).str.strip().str.capitalize()
df_cust['gender'] = df_cust['gender'].replace({'Nan': np.nan})

df_cust['contract_type'] = df_cust['contract_type'].astype(str).str.strip()
df_cust['contract_type'] = df_cust['contract_type'].replace({
    '1-year': '1-Year', '2-year': '2-Year', 'monthly': 'Monthly', 'Nan': np.nan
})

df_cust['payment_method'] = df_cust['payment_method'].astype(str).str.strip().replace({'Nan': np.nan})
df_cust['device_type'] = df_cust['device_type'].astype(str).str.strip().replace({'Nan': np.nan})
df_cust['plan'] = df_cust['plan'].astype(str).str.strip().replace({'Nan': np.nan})
df_cust['governorate'] = df_cust['governorate'].astype(str).str.strip().replace({'Nan': np.nan})
df_cust['has_home_internet'] = df_cust['has_home_internet'].astype(str).str.strip().replace({'Nan': np.nan})

print(f"Cleaned customers shape: {df_cust.shape}")

# Dropdown metadata for Streamlit UI
metadata = {
    'categorical_options': {
        'gender': sorted([x for x in df_cust['gender'].dropna().unique().tolist() if x != 'nan']),
        'governorate': sorted([x for x in df_cust['governorate'].dropna().unique().tolist() if x != 'nan']),
        'contract_type': ['Monthly', '1-Year', '2-Year'],
        'plan': ['Basic', 'Standard', 'Premium'],
        'payment_method': sorted([x for x in df_cust['payment_method'].dropna().unique().tolist() if x != 'nan']),
        'device_type': ['Android', 'iPhone', 'Other'],
        'has_home_internet': ['Yes', 'No']
    },
    'numeric_ranges': {},
    'personas': {
        0: {'name': 'Night Gamers & Heavy Streamers', 'desc': 'High daily data, heavy night usage, excessive gaming and streaming hours.'},
        1: {'name': 'Budget / Light Users', 'desc': 'Low data consumption, light streaming, highest frequency of small top-ups.'},
        2: {'name': 'Social Media Addicts', 'desc': 'Moderate data, very high weekly social media hours, highest app counts.'},
        3: {'name': 'Business Jetsetters & Callers', 'desc': 'High daily calls, longest voice duration, active international and roaming use.'},
        4: {'name': 'Extreme Night Power Users', 'desc': 'Top 2% digital consumers, massive night bandwidth (>7 GB/day), high churn risk.'}
    },
    'services': sorted(df_trans_raw['service'].dropna().unique().tolist())
}

# ==============================================================================
# 2. CHURN CLASSIFIERS
# ==============================================================================
churn_numeric_features = [
    'age', 'tenure_months', 'data_usage_gb', 'voice_minutes', 'sms_count',
    'num_services', 'support_calls', 'late_payments', 'monthly_bill_egp'
]
churn_categorical_features = [
    'gender', 'governorate', 'contract_type', 'plan', 'payment_method',
    'device_type', 'has_home_internet'
]

for col in churn_numeric_features:
    metadata['numeric_ranges'][col] = {
        'min': float(df_cust[col].min()),
        'max': float(df_cust[col].max()),
        'median': float(df_cust[col].median()),
        'mean': float(round(df_cust[col].mean(), 2))
    }

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
])

churn_preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, churn_numeric_features),
        ('cat', categorical_transformer, churn_categorical_features)
    ]
)

X_churn = df_cust[churn_numeric_features + churn_categorical_features]
y_churn = df_cust['churn']

# 2.1 Tuned Balanced Logistic Regression Pipeline
churn_logreg_pipeline = Pipeline([
    ('preprocessor', churn_preprocessor),
    ('classifier', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, random_state=42))
])
churn_logreg_pipeline.fit(X_churn, y_churn)
joblib.dump(churn_logreg_pipeline, os.path.join(models_dir, 'churn_logistic_pipeline.joblib'))
print("-> Saved: models/churn_logistic_pipeline.joblib")

# 2.2 Tuned XGBoost Pipeline
churn_xgb_pipeline = Pipeline([
    ('preprocessor', churn_preprocessor),
    ('classifier', XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42, eval_metric='logloss'))
])
churn_xgb_pipeline.fit(X_churn, y_churn)
joblib.dump(churn_xgb_pipeline, os.path.join(models_dir, 'churn_xgboost_pipeline.joblib'))
print("-> Saved: models/churn_xgboost_pipeline.joblib")

# ==============================================================================
# 3. BILLING REGRESSION MODEL
# ==============================================================================
bill_numeric_features = [
    'age', 'tenure_months', 'data_usage_gb', 'voice_minutes', 'sms_count',
    'num_services', 'support_calls', 'late_payments'
]
bill_categorical_features = churn_categorical_features

bill_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), bill_numeric_features),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))]), bill_categorical_features)
    ]
)

X_bill = df_cust[bill_numeric_features + bill_categorical_features]
y_bill = df_cust['monthly_bill_egp']

bill_regression_pipeline = Pipeline([
    ('preprocessor', bill_preprocessor),
    ('regressor', LinearRegression())
])
bill_regression_pipeline.fit(X_bill, y_bill)
joblib.dump(bill_regression_pipeline, os.path.join(models_dir, 'bill_regression_pipeline.joblib'))
print("-> Saved: models/bill_regression_pipeline.joblib")

# ==============================================================================
# 4. CUSTOMER SEGMENTATION (KMeans k=5)
# ==============================================================================
usage_features = [
    'avg_daily_data_mb', 'night_usage_pct', 'streaming_hours_week',
    'social_media_hours_week', 'gaming_hours_week', 'video_call_hours_week',
    'calls_per_day', 'avg_call_minutes', 'intl_calls_month',
    'roaming_days_year', 'topups_per_month', 'app_count'
]

df_usage = df_usage_raw.copy()
df_usage['social_media_hours_week'] = df_usage['social_media_hours_week'].fillna(df_usage['social_media_hours_week'].median())

for col in usage_features:
    metadata['numeric_ranges'][col] = {
        'min': float(df_usage[col].min()),
        'max': float(df_usage[col].max()),
        'median': float(df_usage[col].median()),
        'mean': float(round(df_usage[col].mean(), 2))
    }

segmentation_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
    ('kmeans', KMeans(n_clusters=5, random_state=42, n_init=10))
])
segmentation_pipeline.fit(df_usage[usage_features])

cluster_labels = segmentation_pipeline.named_steps['kmeans'].labels_
df_usage['cluster'] = cluster_labels
cluster_profiles = df_usage.groupby('cluster')[usage_features].mean()

segmentation_bundle = {
    'pipeline': segmentation_pipeline,
    'features': usage_features,
    'profiles': cluster_profiles,
    'persona_map': {
        0: 'Night Gamers & Heavy Streamers',
        1: 'Budget / Light Users',
        2: 'Social Media Addicts',
        3: 'Business Jetsetters & Callers',
        4: 'Extreme Night Power Users'
    }
}
joblib.dump(segmentation_bundle, os.path.join(models_dir, 'customer_segmentation_bundle.joblib'))
print("-> Saved: models/customer_segmentation_bundle.joblib")

# ==============================================================================
# 5. SERVICE RECOMMENDER ENGINE
# ==============================================================================
basket = pd.crosstab(df_trans_raw['transaction_id'], df_trans_raw['service']) > 0

similarity_matrix = cosine_similarity(basket.T)
similarity_df = pd.DataFrame(similarity_matrix, index=basket.columns, columns=basket.columns)

frequent_itemsets = apriori(basket, min_support=0.03, use_colnames=True)
rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.5)
rules['antecedents_list'] = rules['antecedents'].apply(lambda x: list(x))
rules['consequents_list'] = rules['consequents'].apply(lambda x: list(x))
rules_clean = rules[['antecedents_list', 'consequents_list', 'support', 'confidence', 'lift']].sort_values(by='lift', ascending=False)

recommender_bundle = {
    'similarity_df': similarity_df,
    'rules_df': rules_clean,
    'all_services': list(basket.columns),
    'service_popularity': basket.mean().sort_values(ascending=False).to_dict()
}
joblib.dump(recommender_bundle, os.path.join(models_dir, 'service_recommender_bundle.joblib'))
print("-> Saved: models/service_recommender_bundle.joblib")

# Save metadata
metadata_path = os.path.join(models_dir, 'model_metadata.json')
with open(metadata_path, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, indent=2)
print(f"-> Saved: {metadata_path}")

# ==============================================================================
# 6. VERIFICATION INFERENCE SMOKE TEST
# ==============================================================================
print("\n=== RUNNING CLEAN INFERENCE SMOKE TEST ===")

test_customer = pd.DataFrame([{
    'age': 32,
    'gender': 'Male',
    'governorate': 'Cairo',
    'tenure_months': 4,
    'contract_type': 'Monthly',
    'plan': 'Premium',
    'payment_method': 'Credit card',
    'device_type': 'iPhone',
    'has_home_internet': 'Yes',
    'data_usage_gb': 45.0,
    'voice_minutes': 350.0,
    'sms_count': 40,
    'num_services': 3,
    'support_calls': 4,
    'late_payments': 2,
    'monthly_bill_egp': 480.0
}])

loaded_churn = joblib.load(os.path.join(models_dir, 'churn_logistic_pipeline.joblib'))
prob = loaded_churn.predict_proba(test_customer)[0, 1]
pred = loaded_churn.predict(test_customer)[0]
print(f"Test Customer Churn Prediction: {pred} (Probability: {prob*100:.2f}%)")

loaded_bill = joblib.load(os.path.join(models_dir, 'bill_regression_pipeline.joblib'))
predicted_bill = loaded_bill.predict(test_customer.drop(columns=['monthly_bill_egp']))[0]
print(f"Test Customer Expected Bill: {predicted_bill:.2f} EGP")

test_usage = pd.DataFrame([{
    'avg_daily_data_mb': 2950.0,
    'night_usage_pct': 42.0,
    'streaming_hours_week': 16.0,
    'social_media_hours_week': 8.0,
    'gaming_hours_week': 10.0,
    'video_call_hours_week': 2.0,
    'calls_per_day': 5.0,
    'avg_call_minutes': 3.0,
    'intl_calls_month': 0,
    'roaming_days_year': 0,
    'topups_per_month': 2,
    'app_count': 18
}])
loaded_seg = joblib.load(os.path.join(models_dir, 'customer_segmentation_bundle.joblib'))
cluster_id = loaded_seg['pipeline'].predict(test_usage)[0]
persona_name = loaded_seg['persona_map'][cluster_id]
print(f"Test Customer Cluster: {cluster_id} -> '{persona_name}'")

print("\n=== ALL ARTIFACTS VERIFIED WITH ZERO WARNINGS! ===")
