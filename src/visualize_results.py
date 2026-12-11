
import pandas as pd
import matplotlib.pyplot as plt

# Load evaluation results
results = pd.read_csv("model_evaluation_results.csv")

# Display results
print("Model Evaluation Results:")
print(results)

# Precision Comparison
plt.figure(figsize=(8, 5))

plt.bar(results['Model'], results['Precision@5'])

plt.title("Precision@5 Comparison")
plt.xlabel("Recommendation Models")
plt.ylabel("Precision@5")

plt.savefig("precision_comparison.png")
plt.show()

# Recall Comparison
plt.figure(figsize=(8, 5))

plt.bar(results['Model'], results['Recall@5'])

plt.title("Recall@5 Comparison")
plt.xlabel("Recommendation Models")
plt.ylabel("Recall@5")

plt.savefig("recall_comparison.png")
plt.show()

# RMSE Comparison
plt.figure(figsize=(8, 5))

plt.bar(results['Model'], results['RMSE'])

plt.title("RMSE Comparison")
plt.xlabel("Recommendation Models")
plt.ylabel("RMSE")

plt.savefig("rmse_comparison.png")
plt.show()

print("\nAll comparison graphs saved successfully!")
