from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model_data = pickle.load(open('models.pkl', 'rb'))
pipeline = model_data['pipeline']
feature_names = model_data['feature_names']

@app.route('/')
def Index():
    return render_template('index.html', feature_names=feature_names)

@app.route('/', methods=['POST'])
def predict():
    form_data = {}
    for key in request.form:
        form_data[key] = int(request.form[key])

    input_df = pd.DataFrame([form_data])
    input_df = input_df.reindex(columns=feature_names)

    prediction = pipeline.predict(input_df)
    result = int(prediction[0])

    return render_template('index.html', prediction_text=result, feature_names=feature_names)

if __name__ == "__main__":
    app.run(debug=True)
