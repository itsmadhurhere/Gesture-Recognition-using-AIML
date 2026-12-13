import pandas as pd

df = pd.read_csv('dataset.csv', on_bad_lines='skip')

print(f"Before: {len(df)} rows")
print(df.iloc[:, -1].value_counts().tail())

# Remove last 400 rows
df = df.iloc[:-400]

print(f"\nAfter: {len(df)} rows")

# Save back
df.to_csv('dataset.csv', index=False)
print("✅ Last 400 removed and saved")