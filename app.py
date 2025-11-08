import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

# ---------- Load artifacts ----------
ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), 'artifacts')
MODEL_PATH = os.path.join(ARTIFACT_DIR, 'best_model_random_forest.pkl')
SCALER_PATH = os.path.join(ARTIFACT_DIR, 'scaler.pkl')
DEV_ENCODER_PATH = os.path.join(ARTIFACT_DIR, 'dev_encoder.pkl')
PUB_ENCODER_PATH = os.path.join(ARTIFACT_DIR, 'pub_encoder.pkl')
META_PATH = os.path.join(ARTIFACT_DIR, 'metadata.json')

# Define SafeLabelEncoder to support unpickling of saved encoders
class SafeLabelEncoder:
    def __init__(self, top_n=500):
        self.top_n = top_n
        self.encoder = LabelEncoder()
        self.known = set()

    def fit(self, series):
        counts = pd.Series(series).value_counts()
        top = counts.head(self.top_n).index.tolist()
        proc = [v if v in top else 'Other' for v in series]
        self.encoder.fit(proc)
        self.known = set(self.encoder.classes_)
        return self

    def transform(self, series):
        proc = [v if v in self.known else 'Other' for v in series]
        return self.encoder.transform(proc)

    def fit_transform(self, series):
        self.fit(series)
        return self.transform(series)


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    dev_encoder = joblib.load(DEV_ENCODER_PATH)
    pub_encoder = joblib.load(PUB_ENCODER_PATH)
    with open(META_PATH, 'r') as f:
        meta = json.load(f)
    return model, scaler, dev_encoder, pub_encoder, meta

model, scaler, dev_encoder, pub_encoder, meta = load_artifacts()
feature_names = meta['feature_names']
TOP_TAGS = meta.get('top_tags', [])
TOP_GENRES = meta.get('top_genres', [])

st.set_page_config(page_title='Steam Game Success Predictor', page_icon='🎮', layout='centered')
st.title('Steam Game Success Predictor')
st.caption('Predict probability of success using only pre-release features (Random Forest).')

# ---------- Input form ----------
with st.form('input_form'):
    col1, col2 = st.columns(2)
    with col1:
            price = st.number_input(
                'Price (USD)',
                min_value=0.0,
                max_value=200.0,
                value=19.99,
                step=0.5,
                help='Launch price in US dollars. Used directly as a numeric feature.'
            )
            dlc_count = st.number_input(
                'DLC count',
                min_value=0,
                max_value=100,
                value=0,
                step=1,
                help='Number of DLCs planned at or before launch. Higher counts can correlate with engagement.'
            )
            required_age = st.selectbox(
                'Required age',
                options=[0, 7, 12, 16, 18],
                index=0,
                help='Age restriction / rating gate. 0 means no restriction.'
            )
            release_year = st.number_input(
                'Release year',
                min_value=2006,
                max_value=2030,
                value=2025,
                step=1,
                help='Planned release year. Model learned temporal trends.'
            )
    with col2:
        platforms = st.multiselect(
            'Platforms',
            options=['Windows', 'Mac', 'Linux'],
            default=['Windows'],
            help='Target launch platforms. Each platform is encoded as a binary feature.'
        )
        developer = st.text_input(
            'Developer',
            value='Other',
            help='Developer name. If unseen in training top 500, it is mapped to "Other".'
        )
        publisher = st.text_input(
            'Publisher',
            value='Other',
            help='Publisher name. Same encoding logic as developer.'
        )
    tags = st.multiselect(
        'Tags (choose a few)',
        options=TOP_TAGS,
        default=[],
        help='Steam-style descriptive tags (subset of top frequency tags). Each chosen tag sets a binary flag.'
    )
    genres = st.multiselect(
        'Genres (choose 1-2)',
        options=TOP_GENRES,
        default=[],
        help='Primary genre labels (subset of common genres). Each sets a binary feature.'
    )
    submitted = st.form_submit_button('Predict')

# ---------- Predict function (mirrors notebook) ----------
def build_feature_row(price, developer, publisher, platforms, tags, genres, release_year,
                      required_age=0, dlc_count=0):
    feat = {c: 0 for c in feature_names}
    if 'Required age' in feat:
        feat['Required age'] = required_age
    if 'Price' in feat:
        feat['Price'] = float(price)
    if 'DLC count' in feat:
        feat['DLC count'] = int(dlc_count)
    if 'release_year' in feat:
        feat['release_year'] = int(release_year)
    for p in ['Windows','Mac','Linux']:
        if p in feat:
            feat[p] = 1 if p in platforms else 0
    # Dev/Publisher encodings with fallback to 'Other'
    if 'developer_encoded' in feat:
        dev_code = dev_encoder.transform([developer])[0] if developer in dev_encoder.known else dev_encoder.encoder.transform(['Other'])[0]
        feat['developer_encoded'] = int(dev_code)
    if 'publisher_encoded' in feat:
        pub_code = pub_encoder.transform([publisher])[0] if publisher in pub_encoder.known else pub_encoder.encoder.transform(['Other'])[0]
        feat['publisher_encoded'] = int(pub_code)
    # Tags / Genres flags
    for t in tags:
        col = f"tag_{t.replace(' ', '_').replace('-', '_')}"
        if col in feat:
            feat[col] = 1
    for g in genres:
        col = f"genre_{g.replace(' ', '_').replace('-', '_')}"
        if col in feat:
            feat[col] = 1
    return pd.DataFrame([feat], columns=feature_names)

if submitted:
    row = build_feature_row(price, developer.strip() or 'Other', publisher.strip() or 'Other',
                            platforms, tags, genres, release_year, required_age, dlc_count)
    row_scaled = scaler.transform(row)
    prob = float(model.predict_proba(row_scaled)[0][1])
    pred = 'Success' if prob > 0.5 else 'Fail'

    st.subheader('Prediction')
    st.metric('Probability of Success', f"{prob:.2%}")
    st.write(f'Prediction: **{pred}** (threshold 0.5)')

    with st.expander('Input features used'):
        st.json({
            'price': price,
            'dlc_count': dlc_count,
            'required_age': required_age,
            'release_year': release_year,
            'platforms': platforms,
            'tags': tags,
            'genres': genres,
            'developer': developer,
            'publisher': publisher
        })

st.sidebar.header('About')
st.sidebar.write('Model trained on historical Steam data using only features available before release (no reviews, owners, playtime, scores).')
st.sidebar.subheader('Feature Glossary')
st.sidebar.markdown('''
**Price (USD):** Launch price captured numerically.  
**DLC count:** Planned downloadable content count at/around launch.  
**Required age:** Age gate (0 = none).  
**Release year:** Calendar year to capture temporal shifts (platform saturation, genre trends).  
**Platforms:** Windows/Mac/Linux binary indicators.  
**Developer / Publisher:** Encoded into categorical indices; unseen names -> Other.  
**Tags / Genres:** High-frequency lists converted to binary columns. Only those selected become 1.  
**Prediction:** Probability that positive reviews will exceed threshold (success definition from training).  
''')
