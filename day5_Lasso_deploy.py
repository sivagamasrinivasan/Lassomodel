
import os
import joblib
import numpy as np
import pandas as pd

# Sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)

from sklearn.linear_model import LassoCV

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# 1. LOAD DATASET
# ==================================================

df = pd.read_csv("data/train.csv")

print("Dataset Shape:", df.shape)


# ==================================================
# 2. SELECT 12 FEATURES
# ==================================================

selected_features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "YearBuilt",
    "FullBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "Neighborhood",
    "KitchenQual",
    "GarageArea",
    "LotArea"
]

X = df[selected_features].copy()

y = np.log1p(df["SalePrice"])


# ==================================================
# 3. IDENTIFY FEATURE TYPES
# ==================================================

num_features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "YearBuilt",
    "FullBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "GarageArea",
    "LotArea"
]

cat_features = [
    "Neighborhood"
]

ord_features = [
    "KitchenQual"
]

print("Numerical Features:", num_features)
print("Categorical Features:", cat_features)
print("Ordinal Features:", ord_features)


# ==================================================
# 4. NUMERICAL PIPELINE
# ==================================================

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler())
])


# ==================================================
# 5. CATEGORICAL PIPELINE
# ==================================================

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])


# ==================================================
# 6. ORDINAL PIPELINE
# ==================================================

quality_order = [
    "Po",
    "Fa",
    "TA",
    "Gd",
    "Ex"
]

ord_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OrdinalEncoder(
        categories=[quality_order],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )),

    ("scaler", StandardScaler())
])


# ==================================================
# 7. COLUMN TRANSFORMER
# ==================================================

preprocessor = ColumnTransformer(
    transformers=[

        ("num", num_pipeline, num_features),

        ("cat", cat_pipeline, cat_features),

        ("ord", ord_pipeline, ord_features)

    ],

    remainder="drop"
)


# ==================================================
# 8. COMPLETE ML PIPELINE
# ==================================================

model_pipeline = Pipeline([

    ("preprocessor", preprocessor),

    ("model", LassoCV(
        cv=5,
        max_iter=50000,
        random_state=42
    ))

])


# ==================================================
# 9. TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42
)


# ==================================================
# 10. MODEL TRAINING
# ==================================================

model_pipeline.fit(X_train, y_train)


# ==================================================
# 11. MODEL EVALUATION
# ==================================================

pred_log = model_pipeline.predict(X_test)

# Convert log predictions to original prices
y_pred = np.expm1(pred_log)

y_actual = np.expm1(y_test)

r2 = r2_score(y_actual, y_pred)

mae = mean_absolute_error(y_actual, y_pred)

rmse = np.sqrt(mean_squared_error(y_actual, y_pred))


print("\n========== MODEL PERFORMANCE ==========")

print("R2 Score:", round(r2, 4))

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

# LassoCV – automatically select alpha
# ==================================================
# 12. BEST ALPHA
# ==================================================
# Can we provide our own alpha values? alphas = np.logspace(-3, 2, 50)

#model = LassoCV(alphas=alphas, cv=5, max_iter=50000)

lasso_model = model_pipeline.named_steps["model"]

print("\nBest Alpha:", lasso_model.alpha_)


# ==================================================
# 13. SAVE COMPLETE PIPELINE
# ==================================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    model_pipeline,
    "models/ames_selected_model.pkl"
)

print("\nModel saved successfully!")

print("Path: models/ames_selected_model.pkl")
