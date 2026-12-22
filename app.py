from flask import Flask, render_template, request
from model import FIELDS, best, predict, scores

app = Flask(__name__)

@app.route("/", methods=["GET","POST"])
def home():
    values = {k: (lo+hi)/2 for k,(_,lo,hi) in FIELDS.items()}
    result = error = None
    if request.method == "POST":
        try:
            values = {k: float(request.form[k]) for k in FIELDS}
            if not all(lo <= values[k] <= hi for k,(_,lo,hi) in FIELDS.items()):
                raise ValueError
            result = predict(values)
        except (ValueError, KeyError):
            error = "Please enter every value within its range."
    return render_template("index.html", fields=FIELDS, values=values, result=result,
                           error=error, scores=scores, best=best)

if __name__ == "__main__":
    app.run(port=5000)
