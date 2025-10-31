import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# === Load the dataset (same one used for svc.pkl) ===
data = pd.read_csv("Training.csv")  # Ensure this CSV exists in your folder

# Separate input and output columns
X = data.drop(columns=['prognosis'])
y = data['prognosis']

# Split data for validation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# === Train Decision Tree Model ===
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# === Save the model properly ===
with open('dt.pkl', 'wb') as model_file:
    pickle.dump(dt, model_file)

print("✅ Decision Tree model trained and saved successfully as dt.pkl")

