import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score

# load data 
data = load_iris(as_frame=True)
df = data.frame
print("Dataset Shape :", df.shape)
print("Classes       :", list(data.target_names))
print(df.head())

#train-test split
X = df.drop('target', axis=1).values
y = df['target'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)
print(f"\nTraining Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

#feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# model training
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# predication
predictions = model.predict(X_test)

# evaluation
accuracy = model.score(X_test, y_test)
f1 = f1_score(y_test, predictions, average='weighted')

print(f"\nAccuracy : {accuracy * 100:.2f}%")
print(f"F1 Score : {f1:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, predictions,
                             target_names=data.target_names))

#confusion matrix
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=data.target_names,
            yticklabels=data.target_names)
plt.title('Confusion Matrix-KNN Classifier')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# evaluating error rate for each K to find optimal neighbor count
error_rates = []

for k in range(1, 31):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    error_rates.append(1 - knn.score(X_test, y_test))

plt.figure(figsize=(10, 5))
plt.plot(range(1, 31), error_rates,
         marker='o', color='red', linestyle='--')
plt.title('Elbow Curve - Error Rate vs K Value')
plt.xlabel('K Value')
plt.ylabel('Error Rate')
plt.grid(True)
plt.tight_layout()
plt.savefig('elbow_curve.png')
plt.show()

print(f"\nFinal Accuracy : {accuracy * 100:.2f}%")
print(f"Final F1 Score : {f1:.4f}")