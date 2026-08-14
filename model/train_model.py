from pathlib import Path
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / 'data' / 'inventory_data.csv'
MODEL_PATH = BASE / 'model' / 'demand_model.pkl'

df = pd.read_csv(DATA_PATH)
features = ['sales','price','promotion','season']
X, y = df[features], df['demand']
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = RandomForestRegressor(n_estimators=150, random_state=42, max_depth=8)
model.fit(X_train,y_train)
predictions = model.predict(X_test)
print(f'MAE: {mean_absolute_error(y_test,predictions):.2f}')
print(f'R2 Score: {r2_score(y_test,predictions):.2f}')
joblib.dump(model, MODEL_PATH)
print(f'Saved model: {MODEL_PATH}')
