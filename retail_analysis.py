import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

print("=" * 50)
print("RETAIL SALES ANALYSIS AND FORECASTING")
print("=" * 50)

# Load dataset
df = pd.read_csv("retail_sales.csv")

print("\nDataset:")
print(df)

print("\nStatistical Summary:")
print(df.describe())

# Convert month to number
df["Month_No"] = range(1, len(df) + 1)

# ----------------------------
# Sales Trend Visualization
# ----------------------------
plt.figure(figsize=(8,5))
plt.plot(df["Month"], df["Sales"], marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.savefig("sales_trend.png")
plt.show()

# ----------------------------
# Machine Learning Prediction
# ----------------------------
X = df[["Month_No"]]
y = df["Sales"]

model = LinearRegression()
model.fit(X, y)

future_months = np.array([[13], [14], [15]])
predictions = model.predict(future_months)

print("\nPredicted Sales:")

for month, pred in zip(
    ["Next Month 1", "Next Month 2", "Next Month 3"],
    predictions
):
    print(month, "=", round(pred))

# Prediction Graph
plt.figure(figsize=(8,5))

plt.plot(df["Month_No"], y,
         marker="o",
         label="Actual Sales")

plt.plot(
    future_months,
    predictions,
    marker="o",
    linestyle="--",
    label="Predicted Sales"
)

plt.title("Sales Forecast")
plt.xlabel("Month Number")
plt.ylabel("Sales")
plt.legend()

plt.savefig("sales_prediction.png")
plt.show()

print("\nProject Completed Successfully!")