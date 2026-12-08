"""Karachi WaterWise - household water-scarcity prediction app.

Two pages: Home and Household Prediction.
Uses the saved Logistic Regression pipeline (no training happens here).
Run with: streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import streamlit as st

from utils import data_io, model_loader, predict, validation
from utils.schema import load_schema

st.set_page_config(
    page_title="Karachi WaterWise",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Water-inspired visual theme: deep ocean, teal, aqua and soft blue.
st.markdown(
    """
    <style>
    :root {
        --ocean: #063B4C;
        --teal: #087E8B;
        --aqua: #39C6C8;
        --mist: #EAF7F8;
        --ink: #12343B;
    }
    .stApp {
        background:
            radial-gradient(circle at 88% 4%, rgba(57,198,200,.13), transparent 27%),
            linear-gradient(180deg, #F3FBFC 0%, #FFFFFF 48%, #EFF8FA 100%);
    }
    [data-testid="stHeader"] { background: rgba(243,251,252,.88); }
    .block-container { max-width: 1240px; padding-top: 1.4rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #063B4C 0%, #075568 58%, #087E8B 100%);
    }
    [data-testid="stSidebar"] * { color: #F2FCFD !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .45rem .55rem; border-radius: 9px;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #FFFFFF, #EAF7F8);
        border: 1px solid #CDE9EC;
        padding: 17px 18px;
        border-radius: 16px;
        box-shadow: 0 5px 18px rgba(6,59,76,.06);
    }
    div[data-testid="stForm"] {
        background: rgba(255,255,255,.92);
        border: 1px solid #D5EAED;
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 8px 26px rgba(6,59,76,.06);
    }
    .hero {
        background: linear-gradient(120deg, #063B4C 0%, #087E8B 62%, #20AEB5 100%);
        padding: 2.1rem 2.2rem;
        border-radius: 24px;
        color: white;
        margin: .2rem 0 1.5rem 0;
        box-shadow: 0 12px 32px rgba(6,59,76,.16);
    }
    .hero h1 { color: white; font-size: 2.35rem; margin: 0 0 .45rem 0; }
    .hero p { color: #E4FAFB; font-size: 1.05rem; margin: 0; max-width: 780px; }
    .section-kicker {
        color: #087E8B; font-weight: 700; text-transform: uppercase;
        letter-spacing: .09em; font-size: .76rem; margin-bottom: .25rem;
    }
    .soft-card {
        background: #FFFFFF; border: 1px solid #D5EAED;
        border-radius: 16px; padding: 1.1rem 1.2rem; height: 100%;
        box-shadow: 0 5px 18px rgba(6,59,76,.045);
    }
    .soft-card h3 { color: #063B4C; margin: 0 0 .45rem 0; font-size: 1.08rem; }
    .soft-card p { color: #42636A; margin: 0; font-size: .94rem; }
    .result-card {
        background: linear-gradient(135deg, #E5F7F5, #F3FBFC);
        border: 1px solid #A9DEDA; border-radius: 18px;
        padding: 1.35rem 1.5rem; margin: .7rem 0;
    }
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button {
        background: linear-gradient(90deg, #087E8B, #13A6A8);
        border: 0; color: white; border-radius: 11px;
        font-weight: 700; min-height: 2.8rem;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button:hover {
        background: linear-gradient(90deg, #063B4C, #087E8B); color: white;
    }
    .footnote { color: #5D7A80; font-size: .84rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,.12); }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- cached loaders
@st.cache_resource(show_spinner="Loading the saved prediction model...")
def get_primary_model():
    ok, message = model_loader.check_environment()
    if not ok:
        raise RuntimeError(message)
    return model_loader.load_classifier("Logistic Regression")


@st.cache_data(show_spinner=False)
def get_model_data():
    return data_io.load_modeling_data()


@st.cache_data(show_spinner=False)
def get_ranges():
    return data_io.training_ranges(get_model_data())


@st.cache_data(show_spinner=False)
def get_area_districts():
    """Which district(s) each survey area was recorded under (used for a gentle warning)."""
    grouped = get_model_data().groupby("area_name")["district"]
    return {name: sorted(set(values)) for name, values in grouped}


# ---------------------------------------------------------------- Page 1: Home
def go_to(page_name):
    """Button callback: switch the sidebar page."""
    st.session_state.page = page_name


def show_home():
    st.markdown(
        """
        <div class="hero">
          <div class="section-kicker" style="color:#A8F1EE">Household water security</div>
          <h1>Karachi WaterWise 💧</h1>
          <p>Check whether a household's situation looks like households in Karachi
          that reported water scarcity.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### How it works")
    a, b, c = st.columns(3)
    with a:
        st.markdown(
            '<div class="soft-card"><h3>① Enter household details</h3>'
            '<p>Family size, district, area, housing, income and your water-supply situation '
            '(piped connection, supply days, storage tanks).</p></div>',
            unsafe_allow_html=True,
        )
    with b:
        st.markdown(
            '<div class="soft-card"><h3>② Get the prediction</h3>'
            '<p>The model compares your household with surveyed Karachi households and '
            'shows the probability of facing water scarcity.</p></div>',
            unsafe_allow_html=True,
        )
    with c:
        st.markdown(
            '<div class="soft-card"><h3>③ Understand the result</h3>'
            '<p>See the predicted category and the estimated probability of '
            'reported water scarcity.</p></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.button("💧 Check my household", type="primary", width="stretch",
              on_click=go_to, args=("Household Prediction",))


# ---------------------------------------------------------------- Page 2: Prediction
def show_prediction(schema, primary_model):
    st.markdown('<div class="section-kicker">Household assessment</div>', unsafe_allow_html=True)
    st.header("Household Water Scarcity Prediction")

    # No st.form here: widgets update immediately, so a field that depends on
    # another (e.g. rent for owners, supply days without a pipe) locks right away.
    yes_no = lambda x: "Yes" if x == 1 else "No"

    st.markdown("#### Household")
    a, b, c, d = st.columns(4)
    members = a.number_input("Household members", min_value=1, max_value=100, value=5, step=1)
    district = b.selectbox("District", schema.allowed_values["district"])
    area_options = schema.allowed_values["area_name"]
    area_name = c.selectbox(
        "Area name", area_options,
        index=area_options.index("Paharganj") if "Paharganj" in area_options else 0,
    )
    education = d.selectbox("Education", schema.allowed_values["education"])

    st.markdown("#### Housing")
    a, b, c = st.columns(3)
    house_type = a.selectbox("House type", schema.allowed_values["house_type"])
    area_known = b.selectbox("House size information", ["Known", "Unknown / not provided"])
    area_input = c.number_input(
        "House size (area of housing unit, survey units)", min_value=0.1, value=100.0, step=10.0,
        disabled=(area_known != "Known"),
    )

    # Entitlement, rent information and monthly rent sit in one row.
    # Owner -> rent is locked to 0. Rented -> rent amount is entered only if known.
    a, b, c = st.columns(3)
    entitlement = a.selectbox("Housing entitlement", schema.allowed_values["entitlement"])
    owner = validation.forced_rent(entitlement) == 0
    rent_known = b.selectbox(
        "Rent information", ["Known", "Unknown / not provided"], disabled=owner
    )
    rent_input = c.number_input(
        "Monthly rent (PKR)",
        min_value=0.0 if owner else 1.0,
        value=0.0 if owner else 8000.0,
        step=500.0,
        disabled=owner or rent_known != "Known",
    )

    st.markdown("#### Income and expenditure")
    a, b, c = st.columns(3)
    income_rank = a.selectbox("Income rank (1–9)", list(range(1, 10)), index=3)
    expenditure_rank = b.selectbox("Expenditure rank (1–9)", list(range(1, 10)), index=3)

    st.markdown("#### Water supply")
    a, b, c = st.columns(3)
    has_piped = a.selectbox("Has piped water connection?", [1, 0], format_func=yes_no)
    # No pipe -> supply days fixed at 0 and timing fixed at Not_Applicable.
    no_pipe = validation.forced_supply_days(has_piped) == 0
    supply_days = b.number_input(
        "Water supply days per month", min_value=0, max_value=30,
        value=0 if no_pipe else 10, step=1, disabled=no_pipe,
    )
    fixed_timing = c.selectbox(
        "Fixed supply timing", validation.fixed_timing_options(has_piped, schema),
        disabled=no_pipe,
    )
    a, b, c = st.columns(3)
    has_underground = a.selectbox("Underground water tank?", [1, 0], format_func=yes_no)
    has_overhead = b.selectbox("Overhead water tank?", [1, 0], format_func=yes_no)

    if not st.button("💧 Predict Water Scarcity", type="primary", width="stretch"):
        return

    record = {
        "household_members": int(members),
        "house_size": float(area_input) if area_known == "Known" else np.nan,
        "district": district,
        "area_name": area_name,
        "education": education,
        "house_type": house_type,
        "entitlement": entitlement,
        "rent": 0.0 if owner else (float(rent_input) if rent_known == "Known" else np.nan),
        "income_rank": int(income_rank),
        "expenditure_rank": int(expenditure_rank),
        "has_piped": int(has_piped),
        "supply_days": 0 if no_pipe else int(supply_days),
        "fixed_timing": fixed_timing,
        "has_underground": int(has_underground),
        "has_overhead": int(has_overhead),
    }
    try:
        results, check = predict.predict_household(
            {"Logistic Regression": primary_model}, record, schema, get_ranges(),
            get_area_districts()
        )
        result = results.iloc[0]
    except predict.InvalidHouseholdError as exc:
        st.error("Please correct these household details:")
        for message in exc.errors:
            st.write(f"- {message}")
        return
    except Exception as exc:
        st.error(f"Prediction could not be completed: {type(exc).__name__}: {exc}")
        return

    st.markdown("### Prediction result")
    if int(result.predicted_class) == 1:
        st.error("### Reported water scarcity predicted")
    else:
        st.success("### No reported water scarcity predicted")
    st.markdown(
        f"""
        <div class="result-card">
          <div class="section-kicker">Probability of water scarcity</div>
          <h2 style="color:#063B4C;margin:.15rem 0">{result.probability_scarcity:.1%}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(float(result.probability_scarcity))
    for warning in check.warnings:
        st.warning(warning)


# ---------------------------------------------------------------- start-up + navigation
try:
    schema = load_schema()
    primary_model = get_primary_model()
except Exception as exc:
    st.error(f"WaterWise could not start: {exc}")
    st.info("Check that the project environment is activated and install requirements.txt.")
    st.stop()

with st.sidebar:
    st.markdown("## 💧 WaterWise")
    page = st.radio("Navigation", ["Home", "Household Prediction"], key="page")

if page == "Home":
    show_home()
else:
    show_prediction(schema, primary_model)
