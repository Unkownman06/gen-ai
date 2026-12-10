
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Create Heatwave Dataset
data = {
    'temperature': [32, 35, 38, 30, 37, 34, 40, 31, 36, 39, 33, 35],
    'humidity': [65, 70, 75, 60, 80, 68, 85, 55, 72, 78, 62, 75],
    'wind_speed': [12, 10, 8, 15, 9, 11, 7, 14, 10, 8, 13, 9],
    'heat_index': [35, 39, 44, 33, 43, 38, 48, 33, 41, 46, 36, 40],
    'bug_severity': [
        'Low', 'Medium', 'High', 'Low',
        'High', 'Medium', 'High', 'Low',
        'Medium', 'High', 'Low', 'Medium'
    ]
}

df = pd.DataFrame(data)

# Step 2: Display Dataset
print("HEATWAVE DATASET")
print(df)

# Step 3: Separate Input and Output
X = df[['temperature', 'humidity', 'wind_speed', 'heat_index']]
y = df['bug_severity']

# Step 4: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Step 5: Train Machine Learning Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Step 6: Predict Test Data
y_pred = model.predict(X_test)

# Step 7: Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")

# Step 8: Predict Bug Severity for New Data
new_data = pd.DataFrame({
    'temperature': [38],
    'humidity': [75],
    'wind_speed': [8],
    'heat_index': [44]
})

prediction = model.predict(new_data)

print("\nNEW DATA:")
print(new_data)

print("\nPredicted Software Bug Severity:", prediction[0])

# Step 9: Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
