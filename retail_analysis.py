# ==========================================================
# Retail Sales Analysis and Prediction
# ==========================================================

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================================
# Create folders
# ==========================================================

os.makedirs("output", exist_ok=True)
os.makedirs("model", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================

df = pd.read_csv("dataset/retail_sales.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================================
# Data Cleaning
# ==========================================================

# Convert dates
df["Orderdate"] = pd.to_datetime(df["Orderdate"])

# Convert numeric columns
numeric_columns = [
    "OrderQuantity",
    "ListPrice",
    "UnitPrice",
    "SalesAmount",
    "DiscountAmount",
    "TaxAmount",
    "Freight",
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Fill missing values
for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

# Fill missing text values
df["Color"] = df["Color"].fillna("Unknown")
df["SalesRegion"] = df["SalesRegion"].fillna("Unknown")

# Create new features
df["Year"] = df["Orderdate"].dt.year
df["Month"] = df["Orderdate"].dt.month

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
# ==========================================================
# Monthly Sales Trend
# ==========================================================

monthly_sales = df.groupby("Month")["SalesAmount"].sum()

plt.figure(figsize=(8,5))
monthly_sales.plot(marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales Amount")
plt.grid(True)
plt.tight_layout()
plt.savefig("output/monthly_sales.png")
plt.close()

# ==========================================================
# Top 10 Products
# ==========================================================

top_products = (
    df.groupby("ProductName")["SalesAmount"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10,5))
top_products.plot(kind="bar")
plt.title("Top 10 Selling Products")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("output/top_products.png")
plt.close()

# ==========================================================
# Sales Distribution
# ==========================================================

plt.figure(figsize=(8,5))
plt.hist(df["SalesAmount"], bins=30)
plt.title("Sales Distribution")
plt.xlabel("Sales Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("output/sales_distribution.png")
plt.close()

# ==========================================================
# Correlation Heatmap
# ==========================================================

numeric = df.select_dtypes(include="number")
corr = numeric.corr()

plt.figure(figsize=(8,6))
plt.imshow(corr, cmap="coolwarm")
plt.colorbar()

plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("output/correlation_heatmap.png")
plt.close()

# ==========================================================
# Machine Learning
# ==========================================================

features = [
    "OrderQuantity",
    "UnitPrice",
    "ListPrice",
    "DiscountAmount",
    "TaxAmount",
    "Freight",
]

X = df[features]
y = df["SalesAmount"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ==========================================================
# Evaluation
# ==========================================================

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-" * 40)
print(f"Mean Absolute Error : {mae:.2f}")
print(f"Mean Squared Error  : {mse:.2f}")
print(f"R2 Score            : {r2:.4f}")

# ==========================================================
# Prediction Graph
# ==========================================================

plt.figure(figsize=(8,6))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.tight_layout()
plt.savefig("output/prediction_results.png")
plt.close()

# ==========================================================
# Save Model
# ==========================================================

joblib.dump(model, "model/sales_prediction_model.pkl")

print("\nModel saved successfully!")
print("Location: model/sales_prediction_model.pkl")

# ==========================================================
# Final Business Insights
# ==========================================================

print("\n" + "=" * 60)
print("BUSINESS INSIGHTS")
print("=" * 60)

print(f"Total Sales: {df['SalesAmount'].sum():,.2f}")
print(f"Average Sales: {df['SalesAmount'].mean():.2f}")

print("\nTop Selling Product:")
print(top_products.head(1))

print("\nProject completed successfully!")
print("Charts saved in the output folder.")