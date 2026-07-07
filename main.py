import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("preprocessed_data.csv")

# Convert regression target into classification target
median_price = df["MEDV"].median()
df["target"] = (df["MEDV"] >= median_price).astype(int)

X = df.drop(["MEDV", "target"], axis=1)
y = df["target"]

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# NORMALIZE FEATURES
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# EXPERIMENT WITH DIFFERENT K VALUES
# ============================================================

k_values = range(1, 21)
accuracy = []

for k in k_values:

    knn = KNeighborsClassifier(n_neighbors=k)

    knn.fit(X_train_scaled, y_train)

    y_pred = knn.predict(X_test_scaled)

    accuracy.append(accuracy_score(y_test, y_pred))

best_k = k_values[np.argmax(accuracy)]

print("Best K =", best_k)
print("Best Accuracy =", max(accuracy))

# ============================================================
# TRAIN FINAL MODEL
# ============================================================

model = KNeighborsClassifier(n_neighbors=best_k)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

# ============================================================
# EVALUATION
# ============================================================

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report\n")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Low Price", "High Price"]
))

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Low Price", "High Price"]
).plot(cmap="Blues")

plt.title("KNN Confusion Matrix")

plt.show()

# ============================================================
# ACCURACY VS K
# ============================================================

plt.figure(figsize=(8,5))

plt.plot(
    k_values,
    accuracy,
    marker="o"
)

plt.xlabel("K Value")

plt.ylabel("Accuracy")

plt.title("Accuracy vs K")

plt.grid(True)

plt.show()

# ============================================================
# DECISION BOUNDARY
# (Using first two features only)
# ============================================================

X2 = X.iloc[:, :2]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X2,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler2 = StandardScaler()

X_train2 = scaler2.fit_transform(X_train2)
X_test2 = scaler2.transform(X_test2)

knn2 = KNeighborsClassifier(n_neighbors=best_k)

knn2.fit(X_train2, y_train2)

x_min, x_max = X_train2[:,0].min()-1, X_train2[:,0].max()+1
y_min, y_max = X_train2[:,1].min()-1, X_train2[:,1].max()+1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = knn2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))

plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")

plt.scatter(
    X_train2[:,0],
    X_train2[:,1],
    c=y_train2,
    cmap="coolwarm",
    edgecolors="k"
)

plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.title("KNN Decision Boundary")

plt.show()

print("\nMODEL TRAINING COMPLETE")