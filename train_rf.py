from sklearn.ensemble import RandomForestClassifier
import pickle
import pandas as pd

# Load your training data (same as you used for svc/dt)
data = pd.read_csv('Training.csv')  # or whichever file you used
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Train Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

# Save it
pickle.dump(rf, open('rf.pkl', 'wb'))

