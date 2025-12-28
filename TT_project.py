# ==============================
# 1. Import Required Libraries
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ==============================
# 2. Create Sample Retail Dataset
# ==============================

data = {
    "Date": pd.date_range(start="2024-01-01", periods=15),
    "Product_ID": [101,101,101,101,101,
                   102,102,102,102,102,
                   103,103,103,103,103],
    "Product_Name": ["Soap","Soap","Soap","Soap","Soap",
                     "Shampoo","Shampoo","Shampoo","Shampoo","Shampoo",
                     "Biscuits","Biscuits","Biscuits","Biscuits","Biscuits"],
    "Daily_Sales": [12,10,11,13,9,
                    8,7,9,6,8,
                    20,18,22,19,21],
    "Current_Stock": [40,40,40,40,40,
                      30,30,30,30,30,
                      60,60,60,60,60],
    "Lead_Time": [5,5,5,5,5,
                  4,4,4,4,4,
                  3,3,3,3,3]
}

df = pd.DataFrame(data)


# ==============================
# 3. Basic EDA (Exploratory Data Analysis)
# ==============================

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# ==============================
# 4. Average Daily Sales per Product
# ==============================

avg_sales = df.groupby("Product_Name")["Daily_Sales"].mean().reset_index()
print("\nAverage Daily Sales:")
print(avg_sales)


# ==============================
# 5. Line Chart – Daily Sales Trend
# ==============================

plt.figure()
sns.lineplot(data=df, x="Date", y="Daily_Sales", hue="Product_Name", marker="o")
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Units Sold")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# ==============================
# 6. Bar Plot – Average Daily Sales
# ==============================

plt.figure()
sns.barplot(data=avg_sales, x="Product_Name", y="Daily_Sales")
plt.title("Average Daily Sales per Product")
plt.xlabel("Product")
plt.ylabel("Average Units Sold")
plt.show()


# ==============================
# 7. Reorder Point Calculation
# Formula: Reorder Point = Avg Daily Sales × Lead Time
# ==============================

df["Avg_Daily_Sales"] = df.groupby("Product_Name")["Daily_Sales"].transform("mean")
df["Reorder_Point"] = df["Avg_Daily_Sales"] * df["Lead_Time"]


# ==============================
# 8. Reorder Status Identification
# ==============================

df["Reorder_Status"] = np.where(
    df["Current_Stock"] <= df["Reorder_Point"],
    "Reorder Needed",
    "Stock OK"
)

print("\nReorder Analysis:")
print(df[["Product_Name", "Current_Stock", "Reorder_Point", "Reorder_Status"]])


# ==============================
# 9. Stock vs Reorder Point Comparison
# ==============================

summary = df.groupby("Product_Name").agg({
    "Current_Stock": "mean",
    "Reorder_Point": "mean"
}).reset_index()

print("\nStock Summary:")
print(summary)

summary.plot(
    x="Product_Name",
    y=["Current_Stock", "Reorder_Point"],
    kind="bar",
    title="Current Stock vs Reorder Point"
)

plt.xlabel("Product")
plt.ylabel("Units")
plt.show()


# ==============================
# 10. Final Result – Products Needing Reorder
# ==============================

reorder_products = df[df["Reorder_Status"] == "Reorder Needed"]

print("\nProducts That Need Reorder:")
print(reorder_products[["Product_Name", "Current_Stock", "Reorder_Point"]])
