from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the saved model and label encoder
model = joblib.load("models/hdi_model.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        life = float(request.form["life"])
        mean = float(request.form["mean"])
        expected = float(request.form["expected"])
        gni = float(request.form["gni"])

        data = pd.DataFrame([[life, mean, expected, gni]],
                            columns=[
                                "Life_Expectancy",
                                "Mean_Years_of_Schooling",
                                "Expected_Years_of_Schooling",
                                "GNI_Per_Capita"
                            ])

        result = model.predict(data)
        prediction = label_encoder.inverse_transform(result)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)