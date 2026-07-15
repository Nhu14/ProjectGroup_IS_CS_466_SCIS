import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# =======================================
# PHAN 1
# đọc file train.csv và test.csv
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
# print(train.head(5))
# print(test)
# hien thi kích thước 
print(train.shape)
print(test.shape)
# danh sachs cacs cot
# print(train.columns)
# hien thi thong tin dataset
# train.info()
# test.info()
#   ktra missing value
# missing = train.isnull().sum()
# missing = missing[missing > 0]
# missing = missing.sort_values(ascending=False)
# print(missing)
# số lượng numerical features 
# numfea_train = train.select_dtypes(include=['int64', 'float64']).columns
# numfea_test = test.select_dtypes(include=['int64', 'float64']).columns
# print("so luong numerical features cua train.csv la: ", len(numfea_train))
# print("so luong numerical features cua test.csv la: ", len(numfea_test))
# số lượng categorical features 
# catfea_train = train.select_dtypes(include=['object', 'str']).columns
# catfea_test = test.select_dtypes(include=['object', 'str']).columns
# print("so luong categorical features cua train.csv la: ",len(catfea_train))
# print("so luong categorical features cua test.csv la: ",len(catfea_test))
# thông kê
# print(train.describe())
# print(test.describe())


# ================================
# PHẦN 2: Data Clearn
# xử lý missing value
# them None vào các vi tri NAN = No
cols = [
    "PoolQC",
    "Alley",
    "Fence",
    "FireplaceQu",
    "MiscFeature",
    "MasVnrType",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtExposure",
    "BsmtQual",
    "BsmtCond",
    "BsmtFinType1",
    "BsmtFinType2",
]
for col in cols:
    train[col] = train[col].fillna("None")
    test[col] = test[col].fillna("None")

train["MasVnrArea"] = train["MasVnrArea"].fillna(0)
test["MasVnrArea"] = test["MasVnrArea"].fillna(0)

train["GarageYrBlt"] = train["GarageYrBlt"].fillna(0)
test["GarageYrBlt"] = test["GarageYrBlt"].fillna(0)

# them gtri median vào vi trị còn thiếu của LotFrontage
train["LotFrontage"] = train["LotFrontage"].fillna(
    train["LotFrontage"].median()
)
test["LotFrontage"] = test["LotFrontage"].fillna(
    train["LotFrontage"].median()
)

# them gtri mode vào vi trị còn thiếu của Electrical
train["Electrical"] = train["Electrical"].fillna(
    train["Electrical"].mode()[0]
)
test["Electrical"] = test["Electrical"].fillna(
    test["Electrical"].mode()[0]
)
# ktra lại
missing = train.isnull().sum()
missing = missing[missing > 0]
missing = missing.sort_values(ascending=False)
print(missing)
print

#  kiem tra duplicate
print("Duplicate:", train.duplicated().sum())
# ko co duclicate ko can xu ly

# ktra Outlier 
# dung IQR để ktra
Q1 = train["SalePrice"].quantile(0.25)
Q3 = train["SalePrice"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = train[
    (train["SalePrice"] < lower) |
    (train["SalePrice"] > upper)
]
print(outliers) 
#Có 61 outliers theo IQR.
# Không loại bỏ vì đây có thể là các căn nhà cao cấp thực sự.

# ktra datatype
train.info()
test.info()
# datatype ok


# ==============================
# PHẦN 3: EDA
# Histogram 
# plt.figure(figsize=(8,5))
# sns.histplot(train["SalePrice"], bins=30, kde=True)
# plt.title("Distribution of SalePrice")
# plt.xlabel("SalePrice")
# plt.ylabel("Count")
# plt.show()

# Correlation Heatmap
# plt.figure(figsize=(14,10))
# corr = train.corr(numeric_only=True)
# sns.heatmap(
#     corr,
#     cmap="coolwarm"
# )
# plt.show()

# Scatter Plot
# plt.figure(figsize=(8,5))
# sns.scatterplot(
#     x=train["OverallQual"],
    # x=train["GrLivArea"],
    # x=train["GarageCars"],
    # x=train["GarageArea"],
    # x=train["TotalBsmtSF"],
    # x=train["YearBuilt"],
#     y=train["SalePrice"]
# )
# plt.show()

# Boxplot
# plt.figure(figsize=(12,6))
# sns.boxplot(
#     x=train["OverallQual"],
#     y=train["SalePrice"]
# )
# plt.show()

# Pairplot
# cols = [
#     "SalePrice",
#     "OverallQual",
#     "GrLivArea",
#     "GarageCars",
#     "TotalBsmtSF"
# ]
# sns.pairplot(train[cols])
# plt.show()

# ==============================
# PHẦN 4: Feature Engineering
# Feature Selection
#   HouseAge
train["HouseAge"] = train["YrSold"] - train["YearBuilt"]
test["HouseAge"] = test["YrSold"] - test["YearBuilt"]
#   TotalArea
train["TotalArea"] = (
    train["TotalBsmtSF"]
    + train["1stFlrSF"]
    + train["2ndFlrSF"]
)
test["TotalArea"] = (
    test["TotalBsmtSF"]
    + test["1stFlrSF"]
    + test["2ndFlrSF"]
)
# TotalBath
train["TotalBath"] = (
    train["FullBath"]
    + 0.5 * train["HalfBath"]
    + train["BsmtFullBath"]
    + 0.5 * train["BsmtHalfBath"]
)
test["TotalBath"] = (
    test["FullBath"]
    + 0.5 * test["HalfBath"]
    + test["BsmtFullBath"]
    + 0.5 * test["BsmtHalfBath"]
)
# encoding
y = np.log1p(train["SalePrice"])
X = train.drop("SalePrice", axis=1)
X = pd.get_dummies(X)
test = pd.get_dummies(test)
X, test = X.align(test, join="left", axis=1, fill_value=0)
# Scaling 
from sklearn.preprocessing import StandardScaler 
scaler = StandardScaler() 
X_scaled = scaler.fit_transform(X)
# Chia dữ liệu Train/Test
from sklearn.model_selection import train_test_split
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =================================
# PHẦN 5: Machine Learning
# mô hinh Linear Regression
from sklearn.linear_model import LinearRegression
# tạo mô hình
lr = LinearRegression()
# huấn luyện
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)
lr.fit(X_train_scaled, y_train)
# dự đoán
y_pred = lr.predict(X_valid_scaled)

# GridSearchCV
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
param_grid = {
    "n_estimators":[200,300],
    "max_depth":[10,15],
    "min_samples_leaf":[1,2]
}
grid = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=3,
    scoring="r2",
    n_jobs=-1
)
grid.fit(X_train, y_train)
print("Best Parameters:", grid.best_params_)
print("Best CV Score:", grid.best_score_)
# Random Forest
rf = grid.best_estimator_
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_valid)


# ===============
# PHẦN 6: ĐÁNH GIÁ
# đánh giá (Linear Regression)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
# MAE
mae = mean_absolute_error(y_valid, y_pred)
# RMSE
import numpy as np
rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
# R² Score
r2 = r2_score(y_valid, y_pred)

# Đánh giá random forest
rf_mae = mean_absolute_error(y_valid, rf_pred)
rf_rmse = np.sqrt(
    mean_squared_error(y_valid, rf_pred)
)
rf_r2 = r2_score(
    y_valid,
    rf_pred
)

# bảng so sánh
print("Linear Regression")
print("MAE :", mae)
print("RMSE:", rmse)
print("R2 :", r2)

print()

print("Random Forest")
print("MAE :", rf_mae)
print("RMSE:", rf_rmse)
print("R2 :", rf_r2)


# =======================
# PHẦN 7: Phân tích Feature Importance
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": rf.feature_importances_
})
importance = importance.sort_values(
    by="Importance",
    ascending=False
)
print(importance.head(10))
top10 = importance.head(10)
# plt.figure(figsize=(8,6))
# sns.barplot(
#     data=top10,
#     x="Importance",
#     y="Feature"
# )
# plt.title("Top 10 Important Features")
# plt.show()

# ====================
# PHẦN 8: DỰ ĐOÁN
# Kiểm tra Train Score
print("Train Score:", rf.score(X_train, y_train))
print("Validation Score:", rf.score(X_valid, y_valid))

# Dự đoán trên test.csv
final_model = grid.best_estimator_
final_model.fit(X, y)
prediction = final_model.predict(test)
prediction = np.expm1(prediction)
print(prediction)
# Tao submission
submission = pd.DataFrame({
    "Id": test["Id"],
    "SalePrice": prediction
})
# xuất CSV
submission.to_csv(
    "submission.csv",
    index=False
)
