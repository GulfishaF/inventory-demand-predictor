from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load('model/demand_model.pkl')

@app.route('/', methods=['GET','POST'])
def index():
    prediction = None
    message = None
    if request.method == 'POST':
        try:
            sales = float(request.form['sales'])
            price = float(request.form['price'])
            promotion = int(request.form['promotion'])
            season = int(request.form['season'])
            if sales < 0 or price < 0 or promotion not in (0,1) or season not in (1,2,3,4):
                raise ValueError
            features = pd.DataFrame([{'sales':sales,'price':price,'promotion':promotion,'season':season}])
            prediction = max(0, round(float(model.predict(features)[0]), 2))
        except (ValueError, TypeError):
            message = 'Please enter valid values.'
    return render_template('index.html', prediction=prediction, message=message)

if __name__ == '__main__':
    app.run(debug=True)
