from pathlib import Path
import pandas as pd
import numpy as np

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import train_test_split
except ImportError:
    RandomForestRegressor = None
    LinearRegression = None
    mean_absolute_error = None
    r2_score = None
    train_test_split = None

FIELDS = {"study_hours": ("Study hours per day",0,10), "attendance": ("Attendance (%)",40,100),
    "previous_score": ("Previous exam score",30,100), "assignments": ("Assignment score",0,100),
    "sleep_hours": ("Sleep hours per day",4,10)}
data = pd.read_csv(Path(__file__).parent/"data/students.csv")
X, y = data[list(FIELDS)], data.final_score

if LinearRegression is not None:
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=.2, random_state=42)
    models = {"Linear Regression": LinearRegression(),
              "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42)}
    scores = {}
    for name, m in models.items():
        p = m.fit(Xa, ya).predict(Xb)
        scores[name] = (round(mean_absolute_error(yb,p),2), round(r2_score(yb,p),3))
else:
    rng = np.random.RandomState(42)
    indices = np.arange(len(X))
    rng.shuffle(indices)
    split = int(len(indices) * .8)
    train_indices, test_indices = indices[:split], indices[split:]
    Xa, Xb = X.iloc[train_indices], X.iloc[test_indices]
    ya, yb = y.iloc[train_indices], y.iloc[test_indices]

    train_values = Xa.to_numpy(dtype=float)
    train_matrix = np.column_stack((np.ones(len(train_values)), train_values))
    coefficients = np.linalg.lstsq(train_matrix, ya.to_numpy(dtype=float), rcond=None)[0]

    test_values = Xb.to_numpy(dtype=float)
    test_matrix = np.column_stack((np.ones(len(test_values)), test_values))
    predictions = test_matrix @ coefficients

    mae = np.mean(np.abs(yb.to_numpy(dtype=float) - predictions))
    ss_res = np.sum((yb.to_numpy(dtype=float) - predictions) ** 2)
    ss_tot = np.sum((yb.to_numpy(dtype=float) - np.mean(yb.to_numpy(dtype=float))) ** 2)
    r2 = 1 - ss_res / ss_tot

    class LinearRegressionFallback:
        def predict(self, rows):
            values = rows[list(FIELDS)].to_numpy(dtype=float)
            matrix = np.column_stack((np.ones(len(values)), values))
            return matrix @ coefficients

    models = {"Linear Regression": LinearRegressionFallback()}
    scores = {"Linear Regression": (round(mae, 2), round(r2, 3))}
best = min(scores, key=lambda k: scores[k][0])

def predict(values):
    s = float(models[best].predict(pd.DataFrame([values])[list(FIELDS)])[0])
    s = round(min(100, max(0, s)), 1)
    grade = "A" if s>=80 else "B" if s>=65 else "C" if s>=50 else "D" if s>=40 else "F"
    return s, grade, "Pass" if s>=40 else "Fail"
