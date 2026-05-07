# main.py - مشروع تحليل المبيعات كامل

# ----------------------------
# 1. استيراد المكتبات
# ----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.stats import zscore

# ----------------------------
# 2. قراءة البيانات
# ----------------------------
data = pd.read_csv('sales_data.csv')
print("📊 أول 5 صفوف:")
print(data.head())

print("\n📌 أسماء الأعمدة:")
print(data.columns)

print("\n📈 معلومات البيانات:")
print(data.info())

# ----------------------------
# 3. تنظيف البيانات
# ----------------------------
# حذف أي صفوف فارغة
data.dropna(inplace=True)
# حذف التكرارات
data.drop_duplicates(inplace=True)
# تحويل عمود التاريخ
data['Sale_Date'] = pd.to_datetime(data['Sale_Date'])
# التعامل مع outliers في Sales_Amount
data = data[(zscore(data['Sales_Amount']) < 3)]

print("\n✅ تم تنظيف البيانات")

# ----------------------------
# 4. التحليل الاستكشافي (EDA)
# ----------------------------
print("\n📊 وصف إحصائي للبيانات:")
print(data.describe())

# رسم المبيعات حسب الوقت
data.groupby('Sale_Date')['Sales_Amount'].sum().plot(kind='line', figsize=(10,5))
plt.title('📈 Sales Over Time')
plt.xlabel('Date')
plt.ylabel('Sales Amount')
plt.show()

# أفضل 10 منتجات
top_products = data.groupby('Product_ID')['Sales_Amount'].sum().nlargest(10)
top_products.plot(kind='bar', figsize=(10,5))
plt.title('🏆 Top 10 Products by Sales')
plt.xlabel('Product_ID')
plt.ylabel('Sales Amount')
plt.show()

# توزيع المبيعات حسب المنطقة
sns.barplot(x='Region', y='Sales_Amount', data=data)
plt.title('🌍 Sales by Region')
plt.show()

# ----------------------------
# 5. خوارزمية KMeans لتقسيم العملاء
# ----------------------------
X = data[['Sales_Amount', 'Quantity_Sold', 'Discount']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

data['Customer_Segment'] = clusters
print("\n📊 توزيع العملاء حسب المجموعات:")
print(data['Customer_Segment'].value_counts())

# رسم المجموعات
plt.figure(figsize=(8,5))
sns.scatterplot(data=data, x='Quantity_Sold', y='Sales_Amount', hue='Customer_Segment', palette='Set1')
plt.title('🔹 Customer Segmentation')
plt.show()

# ----------------------------
# 6. حفظ البيانات النهائية
# ----------------------------
data.to_csv('sales_cleaned.csv', index=False)
print("\n✅ تم حفظ البيانات النظيفة في sales_cleaned.csv")