# Real Estate Price Prediction System
**Rakshit Arora | Roll No. 2221402 | B.Tech AI & Data Science | CGC COE Landran | 2026**

---

## Project Overview
A machine learning web application that predicts Indian real estate property prices based on features like location, area, bedrooms, and amenities.

## Tech Stack
| Layer | Technology |
|---|---|
| Language | Python 3.x |
| ML Library | Scikit-learn |
| Data Analysis | Pandas, NumPy |
| Visualization | Chart.js (frontend), Matplotlib, Seaborn |
| Web Framework | Flask |
| Frontend | HTML5, CSS3, JavaScript |
| Model Tuning | GridSearchCV |

## Model Performance
| Algorithm | R² Score |
|---|---|
| Linear Regression | ~0.62 |
| Decision Tree | ~0.90 |
| Random Forest | ~0.94 |
| **RF + GridSearchCV** | **~0.94 (Best)** |

## Setup & Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn flask matplotlib seaborn joblib
```

### 2. Generate dataset & train models
```bash
python generate_and_train.py
```

### 3. Run the web application
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

## Project Structure
```
real_estate_project/
├── app.py                    # Flask web application
├── generate_and_train.py     # Dataset generation & model training
├── data/
│   └── real_estate_data.csv  # Synthetic dataset (2000 records)
├── models/
│   ├── best_model.pkl        # Trained Random Forest model
│   ├── scaler.pkl            # StandardScaler
│   ├── le_location.pkl       # Location label encoder
│   ├── le_furnished.pkl      # Furnished label encoder
│   └── meta.json             # Model metadata & results
├── templates/
│   └── index.html            # Main web interface
└── README.md
```

## Features
- **Price Prediction**: Enter property details → get instant AI price estimate
- **3 Visualisation Charts**: Price by location, by bedrooms, area vs price scatter
- **Model Comparison**: All 4 algorithms benchmarked with R² scores
- **Responsive UI**: Works on desktop and mobile

## Input Features
| Feature | Description |
|---|---|
| Location | 10 Mumbai-area neighbourhoods |
| Area (sq ft) | 200 – 5000 sq ft |
| Bedrooms | 1 – 5 BHK |
| Bathrooms | 1 – 6 |
| Floor | 1 – 40 |
| Age | 0 – 30 years |
| Parking | 0, 1, or 2 spots |
| Furnished | Unfurnished / Semi-Furnished / Furnished |
| Amenities Score | 0 – 10 (gym, pool, security, etc.) |

## Supervisors
- Mr. Jagbir Singh Gill, Assistant Professor, Dept. of CSE
- Dr. Pardeep Singh Tiwana, Assistant Professor, Dept. of CSE
