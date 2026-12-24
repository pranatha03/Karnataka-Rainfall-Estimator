import json, math, joblib
import numpy as np, pandas as pd
import streamlit as st

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

@st.cache_resource
def load():
    return joblib.load('rain_model.joblib'), json.load(open('app_meta.json'))

def make_row(meta, district, month, prev_mm, mean7_mm=None, count7=None, stations=None):
    d = meta['districts'][district]; m = d['months'].get(str(month), d)          # district-month typicals, district fallback
    lag1 = math.log(max(prev_mm, 0.1))
    mean7 = math.log(mean7_mm) if mean7_mm else m['mean7'] + (lag1 - m['lag1']) / 7   # yesterday is 1 of the 7 days
    row = {'Lag1': lag1, 'Mean7': mean7, 'Count7': count7 if count7 is not None else m['count7'],
           'Stations_Lag1': stations if stations is not None else m['stations'], 'Coastal': d['coastal'],
           'Month_sin': math.sin(2 * math.pi * month / 12), 'Month_cos': math.cos(2 * math.pi * month / 12), 'Dist_Median': d['dist_median']}
    return pd.DataFrame([row])[meta['features']]

def predict(model, meta, X):
    p = float(model.predict(X)[0]); lo, hi = meta['range_log']
    return math.exp(p), math.exp(p + lo), math.exp(p + hi)

def main():
    st.set_page_config(page_title='Karnataka rainfall estimator', layout='centered')
    model, meta = load()
    st.title('Karnataka rainfall estimator')
    st.caption(f"Model: {meta['final_model']} | trained on 2021-2024, tested on 2025 (R\u00b2 {meta['test']['R2']:.2f} on the log scale). "
               'Estimates the district-average rainfall on a day that follows a rainy day.')
    c1, c2 = st.columns(2)
    district = c1.selectbox('District', sorted(meta['districts']), index=sorted(meta['districts']).index('Udupi') if 'Udupi' in meta['districts'] else 0)
    month = c2.selectbox('Month', range(1, 13), format_func=lambda m: MONTHS[m - 1], index=6)
    prev = st.slider('Rainfall yesterday (mm)', 0.5, 150.0, 10.0, 0.5)
    with st.expander('Advanced inputs (defaults are typical for the district and month)'):
        use = st.checkbox('Override the defaults')
        m7 = st.number_input('Average rainfall over the last 7 rainy-day records (mm)', 0.1, 300.0, 5.0) if use else None
        cnt = st.slider('Rainy days among the last 7', 0, 7, 4) if use else None
        stn = st.number_input('Stations that reported yesterday', 1, 60, 5) if use else None
    mm, lo, hi = predict(model, meta, make_row(meta, district, month, prev, m7, cnt, stn))
    st.metric('Predicted rainfall today', f'{mm:.1f} mm')
    st.write(f'Likely range (80%): **{lo:.1f} to {hi:.1f} mm**. On the 2025 test data this range held on {meta["coverage_test"]:.0%} of days.')
    heavy, alert = meta['heavy_mm'], meta['alert_mm']
    if mm >= alert:
        st.warning(f"Heavy-rain watch: the estimate is at or above {alert:.0f} mm. Heavy days (>= {heavy:.0f} mm) are often under-predicted, so treat this as a prompt to check, not a forecast.")
    else:
        st.success(f"Below the heavy-rain watch level ({alert:.0f} mm). The watch caught about {meta['alert_recall']:.0%} of heavy days in 2025, and {meta['alert_precision']:.0%} of its alerts were right.")
    xs = np.unique(np.round(np.geomspace(0.5, 150, 40), 2))
    curve = pd.DataFrame({'Rainfall yesterday (mm)': xs, 'Predicted today (mm)': [predict(model, meta, make_row(meta, district, month, x, m7, cnt, stn))[0] for x in xs]})
    st.subheader(f'{district}, {MONTHS[month - 1]}: prediction against yesterday\'s rainfall')
    st.line_chart(curve, x='Rainfall yesterday (mm)', y='Predicted today (mm)')
    st.caption('Indicative only: the model is built on days that follow a rainy day, and heavy-rain days tend to be under-predicted.')

if __name__ == '__main__':
    main()
