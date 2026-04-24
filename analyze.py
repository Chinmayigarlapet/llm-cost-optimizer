import pandas as pd

df = pd.read_csv("logs.csv")

print("📄 Preview:")
print(df.head())

print("\n💰 Total Cost:")
print(df["cost"].sum())

print("\n⚡ Avg Response Time per Model:")
print(df.groupby("model")["time"].mean())

print("\n🤖 Model Usage Count:")
print(df["model"].value_counts())