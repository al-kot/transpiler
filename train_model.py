from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification, make_regression
from joblib import dump
import os

if not os.path.exists('models'):
    os.makedirs('models')

X_reg, y_reg = make_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)
lr_model = LinearRegression()
lr_model.fit(X_reg, y_reg)
dump(lr_model, 'models/linear_regression.joblib')

X_clf, y_clf = make_classification(n_samples=1000, n_features=20, n_informative=8, n_redundant=2, random_state=42)
log_model = LogisticRegression()
log_model.fit(X_clf, y_clf)
dump(log_model, 'models/logistic_regression.joblib')

tree_model = DecisionTreeClassifier(max_depth=10, random_state=42)
tree_model.fit(X_clf, y_clf)
dump(tree_model, 'models/decision_tree.joblib')
