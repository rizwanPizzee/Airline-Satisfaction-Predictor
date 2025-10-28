import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
import pickle
from sklearn.metrics import accuracy_score

df = pd.read_csv('airline.csv')
df.drop(['Unnamed: 0', 'id'], axis=1, inplace=True)

cols = ['Departure Delay in Minutes', 'Arrival Delay in Minutes']
cols = df.columns.difference(cols)
df[cols] = df[cols].replace(0, np.nan)
df.dropna(inplace=True)

df['Arrival Delay in Minutes'] = df['Arrival Delay in Minutes'].astype('int64')
object_col = df.select_dtypes('object').columns.to_list()

encoders = {}
for col in object_col:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop(['satisfaction', 'Gate location', 'Gender', 'Age'], axis=1)
y = df['satisfaction']

feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)

pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
pipeline.fit(X_train, y_train)
y_hat = pipeline.predict(X_test)
model_data = {
    'pipeline': pipeline,
    'encoders': encoders,
    'feature_names': feature_names
}

pickle.dump(model_data, open('models.pkl', 'wb'))
print('accuracy_score: ', round(accuracy_score(y_test,y_hat)*100, 2))