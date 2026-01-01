# train.py
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load data
df = pd.read_csv('methane_hist_emissions.csv').dropna()

# We train the model to predict the "Next Year" 
# based on "Year-1", "Year-2", and "Year-3"
features = ['Country', 'Sector', '2017', '2016', '2015']
target = '2018'

X = df[features].copy()
y = df[target]

# Encoding
from sklearn.preprocessing import LabelEncoder
le_country = LabelEncoder()
le_sector = LabelEncoder()

X['Country'] = le_country.fit_transform(X['Country'])
X['Sector'] = le_sector.fit_transform(X['Sector'])

# Train the best model (Random Forest)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X.values, y) # Using .values to avoid feature name warnings later

# Save the model and encoders
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('le_country.pkl', 'wb') as f:
    pickle.dump(le_country, f)
with open('le_sector.pkl', 'wb') as f:
    pickle.dump(le_sector, f)

print("Model trained and saved to predict the next year's emissions!")