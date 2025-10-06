import sys

assert sys.version_info >= (3, 5)

import sklearn
assert sklearn.__version__ >= "0.20"

import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import learning_curve, GridSearchCV

mpl.rc('axes', labelsize=14)
mpl.rc('xtick', labelsize=12)
mpl.rc('ytick', labelsize=12)

mnist = fetch_openml('mnist_784', version=1, as_frame=False)

X, y = mnist["data"], mnist["target"]

X_train, X_test, y_train, y_test = X[:60000], X[60000:], y[:60000], y[60000:]

knn_clf = KNeighborsClassifier()

param_dist = {
    'n_neighbors': [1, 3, 5, 7],
    'weights' : ['uniform', 'distance']
}

grid_search = GridSearchCV(knn_clf, param_dist, cv=3, scoring='accuracy', n_jobs=-1)

grid_search.fit(X_train, y_train)
best_knn_clf = grid_search.best_estimator_    # KNeighborsClassifier(n_neighbors=3, weights='distance') = grid_search.best_estimator_ 
print("The best params to use are: ", grid_search.best_params_)
best_knn_clf.fit(X_train, y_train)
y_test_predict = best_knn_clf.predict(X_test)

accuracy = accuracy_score(y_test, y_test_predict)

print("The accuracy score is: ",accuracy)


cm = confusion_matrix(y_test, y_test_predict)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(values_format='d', cmap='viridis', colorbar=False)
plt.title("KNN Confusion Matrix (Test Set)")
plt.tight_layout()
plt.show()


train_sizes, train_scores, val_scores = learning_curve(best_knn_clf, X_train, y_train, cv=3, scoring='accuracy',
    n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 6), shuffle=True, random_state=42
)

train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_mean = val_scores.mean(axis=1)
val_std = val_scores.std(axis=1)

plt.plot(train_sizes, train_mean, marker='o', label='Training accuracy')
plt.fill_between(train_sizes, train_mean-train_std, train_mean+train_std, alpha=0.2)
plt.plot(train_sizes, val_mean, marker='o', label='CV accuracy')
plt.fill_between(train_sizes, val_mean-val_std, val_mean+val_std, alpha=0.2)
plt.xlabel("Training examples")
plt.ylabel("Accuracy")
plt.title("Learning Curve — KNN on MNIST")
plt.legend()
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.show()
