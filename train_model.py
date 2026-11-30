import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Load dataset
heart_data = pd.read_csv('heart.csv')

X = heart_data.drop(columns='target')
Y = heart_data['target']

# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# Train model (increased max_iter to prevent convergence warnings)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# Evaluate
train_acc = accuracy_score(model.predict(X_train), Y_train)
test_acc = accuracy_score(model.predict(X_test), Y_test)
print(f'Training Accuracy: {train_acc:.2%}')
print(f'Test Accuracy: {test_acc:.2%}')

# Save the trained model
joblib.dump(model, 'heart_model.pkl')
print('Model saved successfully as heart_model.pkl')