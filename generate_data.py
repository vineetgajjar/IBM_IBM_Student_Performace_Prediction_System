"""Creates the synthetic dataset (simulated, not real student records)."""
from pathlib import Path
import numpy as np, pandas as pd
r = np.random.default_rng(42); n = 1000
d = pd.DataFrame({"study_hours": r.uniform(0,10,n).round(1), "attendance": r.uniform(40,100,n).round(1),
    "previous_score": r.uniform(30,100,n).round(1), "assignments": r.uniform(0,100,n).round(1),
    "sleep_hours": r.uniform(4,10,n).round(1)})
s = (2.5*d.study_hours + .2*d.attendance + .3*d.previous_score + .15*d.assignments
     - 1.5*(d.sleep_hours-7.5).abs() + r.normal(0,5,n))
d["final_score"] = s.clip(0,100).round(1)
d.to_csv(Path(__file__).parent/"data/students.csv", index=False)
