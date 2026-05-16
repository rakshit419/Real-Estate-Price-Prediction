from flask import Flask, render_template, request, jsonify
import joblib, json, os
import numpy as np
import pandas as pd

app = Flask(__name__)
BASE = os.path.dirname(__file__)

# Load artefacts once at startup
model   = joblib.load(os.path.join(BASE, 'models/best_model.pkl'))
le_loc  = joblib.load(os.path.join(BASE, 'models/le_location.pkl'))
le_fur  = joblib.load(os.path.join(BASE, 'models/le_furnished.pkl'))
with open(os.path.join(BASE, 'models/meta.json')) as f:
    meta = json.load(f)

@app.route('/')
def index():
    return render_template('index.html',
                           locations=meta['locations'],
                           furnished=meta['furnished'],
                           model_r2=meta['model_r2'],
                           results=meta['results'])

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        loc_enc = le_loc.transform([data['location']])[0]
        fur_enc = le_fur.transform([data['furnished']])[0]
        features = np.array([[
            float(data['area_sqft']),
            int(data['bedrooms']),
            int(data['bathrooms']),
            int(data['floor']),
            int(data['age_years']),
            int(data['parking']),
            int(data['amenities_score']),
            loc_enc,
            fur_enc,
        ]])
        price = model.predict(features)[0]
        return jsonify({'success': True, 'price': round(float(price), 2)})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/chart-data')
def chart_data():
    df = pd.read_csv(os.path.join(BASE, 'data/real_estate_data.csv'))
    # avg price by location
    loc_avg = df.groupby('location')['price'].mean().sort_values(ascending=False)
    # avg price by bedrooms
    bed_avg = df.groupby('bedrooms')['price'].mean().sort_index()
    # price vs area sample (300 points)
    sample = df.sample(300, random_state=1)[['area_sqft','price']].sort_values('area_sqft')
    return jsonify({
        'location_labels': loc_avg.index.tolist(),
        'location_prices': [round(v/1e6, 2) for v in loc_avg.values],
        'bed_labels':      bed_avg.index.tolist(),
        'bed_prices':      [round(v/1e6, 2) for v in bed_avg.values],
        'scatter_area':    sample['area_sqft'].tolist(),
        'scatter_price':   [round(v/1e6, 2) for v in sample['price']],
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
