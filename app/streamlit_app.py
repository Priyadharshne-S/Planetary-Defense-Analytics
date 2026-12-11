
import streamlit as st
import joblib
import os
import pandas as pd
import numpy as np


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM DASHBOARD THEME
# ==========================================

st.markdown("""
<style>


/* MAIN BACKGROUND - ENHANCED COSMIC STAR EFFECT */

.stApp {
    background-color: #795747 !important;

    background-image:
        radial-gradient(circle at 8% 12%, #FFE5A6 0px, transparent 3px),
        radial-gradient(circle at 8% 12%, rgba(255,220,150,0.35) 0px, transparent 13px),

        radial-gradient(circle at 22% 35%, #FFF0C5 0px, transparent 2px),
        radial-gradient(circle at 22% 35%, rgba(255,220,150,0.3) 0px, transparent 11px),

        radial-gradient(circle at 40% 15%, #FFE5A6 0px, transparent 3px),
        radial-gradient(circle at 40% 15%, rgba(255,220,150,0.35) 0px, transparent 14px),

        radial-gradient(circle at 58% 55%, #FFF0C5 0px, transparent 2px),
        radial-gradient(circle at 58% 55%, rgba(255,220,150,0.3) 0px, transparent 12px),

        radial-gradient(circle at 75% 20%, #FFE5A6 0px, transparent 3px),
        radial-gradient(circle at 75% 20%, rgba(255,220,150,0.35) 0px, transparent 14px),

        radial-gradient(circle at 91% 42%, #FFF0C5 0px, transparent 2px),
        radial-gradient(circle at 91% 42%, rgba(255,220,150,0.3) 0px, transparent 12px),

        radial-gradient(circle at 15% 82%, #FFE5A6 0px, transparent 3px),
        radial-gradient(circle at 15% 82%, rgba(255,220,150,0.3) 0px, transparent 13px),

        radial-gradient(circle at 48% 88%, #FFF0C5 0px, transparent 2px),
        radial-gradient(circle at 48% 88%, rgba(255,220,150,0.3) 0px, transparent 12px),

        linear-gradient(135deg, #795747, #87634F 55%, #70503F);

    background-attachment: fixed;
    background-size: cover;
    color: #F7EEE5;
}


/* SHINY 3D PLANET DECORATIONS */

.stApp::before {
    content: "";
    position: fixed;
    top: 130px;
    right: 25px;
    width: 155px;
    height: 155px;
    border-radius: 50%;

    background:
        radial-gradient(
            circle at 30% 25%,
            #FFF4D1 0%,
            #D6B878 8%,
            #A87945 22%,
            #513323 52%,
            #211713 82%,
            #100C0A 100%
        );

    box-shadow:
        0 0 12px rgba(255, 220, 150, 0.8),
        0 0 35px rgba(214, 184, 120, 0.5),
        inset -18px -15px 30px rgba(0,0,0,0.8),
        inset 8px 6px 15px rgba(255,235,190,0.3);

    opacity: 0.85;
    pointer-events: none;
    z-index: 0;
}

.stApp::after {
    content: "";
    position: fixed;
    bottom: 15px;
    left: 20px;
    width: 105px;
    height: 105px;
    border-radius: 50%;

    background:
        radial-gradient(
            circle at 28% 25%,
            #FFF0C9 0%,
            #C5A77A 10%,
            #66503D 35%,
            #29201B 72%,
            #100C0A 100%
        );

    box-shadow:
        0 0 12px rgba(255, 225, 170, 0.65),
        0 0 28px rgba(214, 184, 120, 0.4),
        inset -12px -10px 22px rgba(0,0,0,0.85),
        inset 7px 5px 12px rgba(255,240,205,0.3);

    opacity: 0.9;
    pointer-events: none;
    z-index: 0;
}


/* MAIN CONTENT AREA */

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #242322 0%,
        #302D2A 100%
    );
    border-right: 1px solid rgba(205, 166, 107, 0.35);
}



/* MAIN TITLE - CHARCOAL */

.stApp h1,
.stApp h1 span,
[data-testid="stAppViewContainer"] h1 {
    color: #242322 !important;
    -webkit-text-fill-color: #242322 !important;
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    letter-spacing: 1.5px;
    text-align: center;
    text-shadow: 2px 2px 5px rgba(214, 184, 120, 0.35) !important;
}

/* HEADINGS */

h2, h3 {
    color: #D9B978 !important;
    font-weight: 700 !important;
}

/* NORMAL TEXT */

p, label, span {
    color: #F0E5D6;
}

/* DIVIDERS */

hr {
    border-color: rgba(214, 184, 120, 0.35) !important;
}


/* SUCCESS NOTIFICATION */

[data-testid="stAlert"][data-baseweb="notification"] {
    background: linear-gradient(
        120deg,
        #D6B878,
        #E8D5A5
    ) !important;
    border: 1px solid #F0DDAE !important;
    border-radius: 12px;
    color: #30221C !important;
    box-shadow: 0 5px 16px rgba(0,0,0,0.2);
}

/* SUCCESS NOTIFICATION TEXT */

[data-testid="stAlert"] p {
    color: #30221C !important;
    font-weight: 700 !important;
}

/* MODEL STATUS BOXES */

div[data-testid="stAlert"]:has(svg) {
    border-radius: 12px;
}

/* INFO NOTIFICATION BOXES */

div[data-testid="stAlert"]:has(svg[data-testid="stInfoIcon"]) {
    background: linear-gradient(
        135deg,
        #242322,
        #39332E
    ) !important;
    border: 1px solid #CDA66B !important;
    box-shadow: 0 5px 16px rgba(0,0,0,0.25);
}

div[data-testid="stAlert"]:has(svg[data-testid="stInfoIcon"]) p {
    color: #F1D99E !important;
    font-weight: 700 !important;
}


/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        135deg,
        #D6B878,
        #A77C48
    );
    color: #211813 !important;
    border: 1px solid #E8D09A;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1.3rem;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        135deg,
        #E9D5A5,
        #C69B5B
    );
    box-shadow: 0 0 18px rgba(214,184,120,0.4);
    transform: translateY(-2px);
}

/* METRIC CARDS */

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #49382F,
        #30231D
    );
    border: 1px solid rgba(214,184,120,0.55);
    border-left: 4px solid #B98268;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 6px 18px rgba(0,0,0,0.3);
}

/* METRIC TEXT */

[data-testid="stMetricLabel"] {
    color: #DCCBAE !important;
}

[data-testid="stMetricValue"] {
    color: #F1D99E !important;
}

/* INPUT FIELDS */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #F1E8DA !important;
    color: #30221C !important;
    border-radius: 8px;
}

/* TABS */

.stTabs [data-baseweb="tab"] {
    color: #E9D5A5;
    font-weight: 700;
}

.stTabs [aria-selected="true"] {
    border-bottom: 3px solid #D6B878 !important;
}

/* HIDE STREAMLIT BRANDING */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* VERTICAL NAVIGATION MENU */

div.st-key-nav_overview button,
div.st-key-nav_pha button,
div.st-key-nav_diameter button,
div.st-key-nav_model button {

    width: 100%;
    min-height: 92px;

    background: linear-gradient(135deg, #302D2A, #242322);
    color: #E9D5A5 !important;

    border: 1px solid #CDA66B;
    border-radius: 14px;

    font-size: 18px;
    font-weight: 700;
    text-align: left;

    padding: 15px 18px;
    margin-bottom: 15px;

    box-shadow: 0 5px 12px rgba(0,0,0,0.25);

    transition: all 0.3s ease;
}

/* NAVIGATION BUTTON HOVER EFFECT */

div.st-key-nav_overview button:hover,
div.st-key-nav_pha button:hover,
div.st-key-nav_diameter button:hover,
div.st-key-nav_model button:hover {

    background: linear-gradient(135deg, #CDA66B, #E8D5A5);
    color: #242322 !important;

    box-shadow: 0 0 18px rgba(214,184,120,0.4);
    transform: translateY(-2px);
}

/* COMPACT NAVIGATION SPACING */

h2 {
    margin-top: 0.3rem !important;
    margin-bottom: 0.5rem !important;
}

[data-testid="stVerticalBlock"] {
    gap: 0.5rem;
}

/* STREAMLIT TOP HEADER */

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}



/* Reduce spacing between classification heading and description */
.stApp h2 {
    margin-bottom: 5px !important;
}

/* Reduce spacing around the horizontal divider */
.stApp hr {
    margin-top: 1px !important;
    margin-bottom: 5px !important;
}

/* Reduce spacing before Enter Asteroid Parameters */
.stApp h3 {
    margin-top: 5px !important;
    margin-bottom: 10px !important;
}

/* Reduce gap before Enter Asteroid Parameters */
.stApp h3 {
    margin-top: 0px !important;
    padding-top: 0px !important;
    margin-bottom: 8px !important;
}
/* Reduce spacing on Diameter Prediction page */
.stApp h2 {
    margin-bottom: 5px !important;
}

.stApp h2 + p {
    margin-top: 0px !important;
    margin-bottom: 5px !important;
}



/* DIAMETER PREDICTION FORM */

.st-key-diameter_form_section [data-testid="stFormSubmitButton"] button {
    background: linear-gradient(135deg, #242322, #39332E) !important;
    color: #E9D5A5 !important;
    border: 1px solid #CDA66B !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    min-height: 48px;
}
/* DIAMETER PREDICTION BUTTON */

.st-key-diameter_form_section [data-testid="stFormSubmitButton"] button {
    background: linear-gradient(
        135deg,
        #242322,
        #39332E
    ) !important;

    color: #E9D5A5 !important;
    border: 1px solid #CDA66B !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    min-height: 48px;
}

.st-key-diameter_form_section [data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(
        135deg,
        #CDA66B,
        #E8D5A5
    ) !important;

    color: #242322 !important;
}


/* KEEP FORM LABELS IN CHAMPAGNE GOLD */

.st-key-pha_form_section [data-testid="stForm"] label,
.st-key-diameter_form_section [data-testid="stForm"] label {
    color: #E9D5A5 !important;
    font-weight: 600 !important;
}

/* PHA CLASSIFICATION FORM PANEL */

.st-key-pha_form_section {
    background: linear-gradient(135deg, #302D2A, #242322) !important;
    border: 1px solid #CDA66B !important;
    border-radius: 16px !important;
    padding: 20px !important;
    box-shadow: 0 8px 22px rgba(0,0,0,0.35) !important;
}

.st-key-pha_form_section [data-testid="stForm"] {
    background: transparent !important;
    border: none !important;
    padding: 5px !important;
    box-shadow: none !important;
}

/* DIAMETER FORM */

.st-key-diameter_form_section [data-testid="stForm"] {
    background: linear-gradient(
        135deg,
        #302D2A,
        #242322
    ) !important;

    border: 1px solid #CDA66B !important;
    border-radius: 16px !important;
    padding: 25px !important;
}

/* FORM LABELS */

.st-key-pha_form_section [data-testid="stForm"] label,
.st-key-diameter_form_section [data-testid="stForm"] label {
    color: #E9D5A5 !important;
    font-weight: 600 !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# DASHBOARD TITLE
# ==========================================

st.title("🪐 PLANETARY DEFENSE ANALYTICS")

st.markdown(
    "<p style='text-align:center; color:#D8C3A7; "
    "font-size:18px;'>An Interactive Machine Learning Dashboard "
    "for Asteroid Classification and Diameter Prediction</p>",
    unsafe_allow_html=True
)

st.markdown(
    "<div style='height:5px;'></div>",
    unsafe_allow_html=True
)

# SATURN PLANET RING DECORATION

st.markdown(
    """
    <div style="
        position: fixed;
        top: 175px;
        right: 0px;
        width: 195px;
        height: 65px;
        border: 4px solid rgba(226, 190, 125, 0.8);
        border-radius: 50%;
        transform: rotate(75deg);
        box-shadow: 0 0 10px rgba(255,220,150,0.6);
        pointer-events: none;
        z-index: 1;
    "></div>
    """,
    unsafe_allow_html=True
)

def show_status(message, box_type="success"):

    if box_type == "success":
        background = "linear-gradient(135deg, #CDA66B, #E8D5A5)"
        text_color = "#30221C"
        border_color = "#F0DDAE"

    else:
        background = "linear-gradient(135deg, #242322, #39332E)"
        text_color = "#F1D99E"
        border_color = "#CDA66B"

    st.markdown(
        f"""
        <div style="
            background: {background};
            color: {text_color};
            border: 1px solid {border_color};
            border-radius: 12px;
            padding: 5px 10px;
            margin: 7px 0;
            display: block;
            text-align: center;
            font-weight: 700;
            box-shadow: 0 5px 16px rgba(0,0,0,0.25);
        ">
            {message}
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================
# LOAD MACHINE LEARNING MODELS
# ==========================================

@st.cache_resource
def load_models():

    classification_model = joblib.load(
        "models/best_pha_classification_model_compressed.pkl"
    )

    regression_model = joblib.load(
        "models/best_diameter_regression_model.pkl"
    )

    return classification_model, regression_model

try:
    classification_model, regression_model = load_models()

    show_status("Both Machine Learning Models Loaded Successfully!", "success")

    status1, status2 = st.columns(2, gap="small")

    with status1:
        show_status("☄️ PHA Classification Model: Ready", "info")

    with status2:
        show_status("📊 Diameter Regression Model: Ready", "info")

except Exception as e:
    st.error(f"Error loading models: {e}")


# LOAD CLASSIFICATION MODEL RESULTS

@st.cache_data
def load_classification_results():
    return pd.read_csv(
        "data/processed/classification_model_comparison.csv"
    )

classification_results = load_classification_results()

# LOAD REGRESSION MODEL RESULTS

def load_regression_results():
    return pd.read_csv(
        "data/processed/regression_model_comparison.csv"
    )

regression_results = load_regression_results()

# GET GRADIENT BOOSTING PERFORMANCE

gradient_boosting_results = regression_results[
    regression_results["Model"] == "Gradient Boosting"
].iloc[0]

# REMOVE DUPLICATE MODEL ENTRIES

classification_results = classification_results.drop_duplicates(
    subset="Model",
    keep="last"
)

# GET EXTRA TREES PERFORMANCE

extra_trees_results = classification_results[
    classification_results["Model"] == "Extra Trees"
].iloc[0]

# ==========================================
# VERTICAL DASHBOARD NAVIGATION
# ==========================================

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Overview"

menu_col, content_col = st.columns([1, 3.5], gap="small")

with menu_col:

    st.markdown(
    "<h3 style='margin-top:0px; margin-bottom:5px;'>🧭 Navigation</h3>",
    unsafe_allow_html=True
)

    if st.button("🏠  Overview", key="nav_overview", use_container_width=True):
        st.session_state.selected_page = "Overview"

    if st.button("☄️  PHA Classification", key="nav_pha", use_container_width=True):
        st.session_state.selected_page = "PHA Classification"

    if st.button("📊  Diameter Prediction", key="nav_diameter", use_container_width=True):
        st.session_state.selected_page = "Diameter Prediction"

    if st.button("🤖  Model Information", key="nav_model", use_container_width=True):
        st.session_state.selected_page = "Model Information"


with content_col:

    selected_page = st.session_state.selected_page

    
    if selected_page == "Overview":

        st.markdown(
        """
        <div style="
            background: linear-gradient(135deg, #30231D, #493326);
            border: 1px solid #CDA66B;
            border-left: 5px solid #D6B878;
            border-radius: 16px;
            margin-top: 25px;
            padding: 28px;
            text-align: center;
            box-shadow: 0 8px 22px rgba(0,0,0,0.30);
        ">
            <div style="
                font-size: 38px;
                margin-bottom: 10px;
            ">
                🪐 ☄️ 🌌
            </div>
            <div style="
                color: #F4D58D;
                font-size: 27px;
                font-weight: 800;
                margin-bottom: 12px;
            ">
                WELCOME TO PLANETARY DEFENSE ANALYTICS
            </div>
            <div style="
                color: #F0E5D6;
                font-size: 16px;
                line-height: 1.8;
            ">
                Explore the world of asteroids through
                Machine Learning. Analyze orbital
                characteristics, identify potentially
                hazardous asteroids, and estimate
                asteroid diameters.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )      
        # OVERVIEW KPI CARDS

        kpi1, kpi2, kpi3, kpi4 = st.columns(4, gap="small")

        kpi_cards = [
            (kpi1, "958,524", "TOTAL ASTEROID RECORDS", "☄️"),
            (kpi2, "938,603", "PHA CLASSIFIED RECORDS", "🌍"),
            (kpi3, "136,209", "DIAMETER RECORDS", "📊"),
            (kpi4, "2", "ML PREDICTION TASKS", "🤖")
        ]

        for column, value, label, emoji in kpi_cards:
            with column:
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(145deg, #30231D, #493326);
                        border: 1px solid #CDA66B;
                        border-bottom: 4px solid #D6B878;
                        border-radius: 14px;
                        margin-top: 25px;
                        padding: 20px 10px;
                        text-align: center;
                        box-shadow: 0 6px 16px rgba(0,0,0,0.25);
                        min-height: 145px;
                    ">
                        <div style="font-size: 25px;">{emoji}</div>
                        <div style="
                            color: #F4D58D;
                            font-size: 27px;
                            font-weight: 800;
                            margin: 8px 0;
                        ">{value}</div>
                        <div style="
                            color: #E9D5A5;
                            font-size: 11px;
                            font-weight: 700;
                            letter-spacing: 0.5px;
                        ">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                
        # MACHINE LEARNING PROJECT OVERVIEW

        st.markdown(
            """
            <div style="
                margin-top: 30px;
                margin-bottom: 15px;
                color: #F4D58D;
                font-size: 23px;
                font-weight: 800;
                text-align: center;
            ">
                MACHINE LEARNING MODULES
            </div>
            """,
            unsafe_allow_html=True
        )

        module1, module2 = st.columns(2, gap="medium")

        with module1:
            st.markdown(
                """
                <div style="
                    background: linear-gradient(145deg, #30231D, #493326);
                    border: 1px solid #CDA66B;
                    border-left: 5px solid #D6B878;
                    border-radius: 15px;
                    padding: 22px;
                    min-height: 190px;
                    box-shadow: 0 6px 16px rgba(0,0,0,0.25);
                ">
                    <div style="font-size: 30px;">☄️</div>
                    <div style="
                        color: #F4D58D;
                        font-size: 19px;
                        font-weight: 800;
                        margin: 10px 0;
                    ">PHA CLASSIFICATION</div>
                    <div style="
                        color: #F0E5D6;
                        font-size: 14px;
                        line-height: 1.7;
                    ">
                        Uses asteroid orbital parameters to predict
                        whether an asteroid belongs to the
                        Potentially Hazardous Asteroid category.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with module2:
            st.markdown(
                """
                <div style="
                    background: linear-gradient(145deg, #30231D, #493326);
                    border: 1px solid #CDA66B;
                    border-left: 5px solid #C18A80;
                    border-radius: 15px;
                    padding: 22px;
                    min-height: 190px;
                    box-shadow: 0 6px 16px rgba(0,0,0,0.25);
                ">
                    <div style="font-size: 30px;">📊</div>
                    <div style="
                        color: #F4D58D;
                        font-size: 19px;
                        font-weight: 800;
                        margin: 10px 0;
                    ">DIAMETER PREDICTION</div>
                    <div style="
                        color: #F0E5D6;
                        font-size: 14px;
                        line-height: 1.7;
                    ">
                        Uses asteroid physical and orbital parameters
                        to estimate its diameter in kilometres
                        through Machine Learning regression.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
    elif selected_page == "PHA Classification":
       
        st.header("☄️ Potentially Hazardous Asteroid Classification")
        st.write(
            "Enter asteroid orbital parameters to estimate "
            "whether it belongs to the Potentially Hazardous Asteroid class."
        )
        st.markdown(
            "<div style='height: 5px;'></div>",
             unsafe_allow_html=True
        )

        st.subheader("Enter Asteroid Orbital Parameters")
        
        with st.container(key="pha_form_section"):

          with st.form("pha_prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                H = st.number_input(
                    "Absolute Magnitude (H)",
                    value=17.2,
                    min_value=-5.0,
                    max_value=35.0
                )

                e = st.number_input(
                    "Eccentricity (e)",
                    value=0.1,
                    min_value=0.0,
                    max_value=0.99
                )

                a = st.number_input(
                    "Semi-major Axis (a) in AU",
                    value=2.5,
                    min_value=0.01
                )

                q = st.number_input(
                    "Perihelion Distance (q) in AU",
                    value=2.25,
                    min_value=0.01
                )

            with col2:

                i = st.number_input(
                    "Inclination (i) in degrees",
                    value=5.0,
                    min_value=0.0,
                    max_value=180.0
                )

                om = st.number_input(
                    "Longitude of Ascending Node (om) in degrees",
                    value=0.0,
                    min_value=0.0,
                    max_value=360.0
                )

                w = st.number_input(
                    "Argument of Perihelion (w) in degrees",
                    value=0.0,
                    min_value=0.0,
                    max_value=360.0
                )

                ma = st.number_input(
                    "Mean Anomaly (ma) in degrees",
                    value=0.0,
                    min_value=0.0,
                    max_value=360.0
                )

            predict_button = st.form_submit_button(
                "🔍 Predict Asteroid Classification",
                use_container_width=True
            )

        if predict_button:

            input_data = pd.DataFrame(
                [[
                    H, e, a, q, i,
                    np.sin(np.radians(om)),
                    np.cos(np.radians(om)),
                    np.sin(np.radians(w)),
                    np.cos(np.radians(w)),
                    np.sin(np.radians(ma)),
                    np.cos(np.radians(ma))
                ]],
                columns=[
                    "H", "e", "a", "q", "i",
                    "om_sin", "om_cos",
                    "w_sin", "w_cos",
                    "ma_sin", "ma_cos"
                ]
            )

            prediction = classification_model.predict(input_data)[0]

            if prediction == "Y":
                st.warning(
                    "Model Prediction: Potentially Hazardous Asteroid (PHA)"
                )
            else:
                st.success(
                    "Model Prediction: Not classified as a PHA"
                )

            if hasattr(classification_model, "predict_proba"):

                probabilities = classification_model.predict_proba(input_data)[0]

                classes = list(classification_model.classes_)

                if "Y" in classes:

                    pha_probability = probabilities[classes.index("Y")]
                    
                    st.metric(
                        "Estimated PHA Probability",
                        f"{pha_probability * 100:.2f}%"
                    )

            st.caption(
                "This is an educational machine-learning estimate, "
                "not an official asteroid hazard determination."
            )
    

   
    elif selected_page == "Diameter Prediction":

        st.header("Asteroid Diameter Prediction")

        st.write("Enter asteroid parameters to estimate its diameter.")

        st.markdown("### Enter Asteroid Parameters")

        
        with st.container(key="diameter_form_section"):

            with st.form("diameter_prediction_form"):

                col1, col2, col3 = st.columns(3, gap="medium")

                with col1:
                    H = st.number_input(
                        "Absolute Magnitude (H)",
                        value=17.2,
                        min_value=-10.0,
                        max_value=40.0
                    )

                    albedo = st.number_input(
                        "Albedo",
                        value=0.15,
                        min_value=0.0,
                        max_value=1.0
                    )

                    e = st.number_input(
                        "Eccentricity",
                        value=0.10,
                        min_value=0.0,
                        max_value=2.0
                    )

                with col2:
                    a = st.number_input(
                        "Semi-major Axis (AU)",
                        value=2.5,
                        min_value=0.001,
                        max_value=1000.0
                    )

                    q = st.number_input(
                        "Perihelion Distance (AU)",
                        value=2.25,
                        min_value=0.0,
                        max_value=1000.0
                    )

                    i = st.number_input(
                        "Inclination (°)",
                        value=10.0,
                        min_value=0.0,
                        max_value=180.0
                    )

                with col3:
                    om = st.number_input(
                        "Longitude of Ascending Node (°)",
                        value=80.0,
                        min_value=0.0,
                        max_value=360.0
                    )

                    w = st.number_input(
                        "Argument of Perihelion (°)",
                        value=150.0,
                        min_value=0.0,
                        max_value=360.0
                    )

                    ma = st.number_input(
                        "Mean Anomaly (°)",
                        value=45.0,
                        min_value=0.0,
                        max_value=360.0
                    )

                predict_button = st.form_submit_button(
                    "📊 Predict Asteroid Diameter",
                    use_container_width=True
                )

        if predict_button:

            om_rad = np.radians(om)
            w_rad = np.radians(w)
            ma_rad = np.radians(ma)

            input_data = pd.DataFrame([[
                H, albedo, e, a, q, i,
                np.sin(om_rad), np.cos(om_rad),
                np.sin(w_rad), np.cos(w_rad),
                np.sin(ma_rad), np.cos(ma_rad)
            ]], columns=[
                "H", "albedo", "e", "a", "q", "i",
                "om_sin", "om_cos", "w_sin", "w_cos",
                "ma_sin", "ma_cos"
            ])

            predicted_diameter = regression_model.predict(input_data)[0]

            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(135deg, #30231D, #453126);
                    border: 1px solid #CDA66B;
                    border-left: 5px solid #D6B878;
                    border-radius: 14px;
                    padding: 22px;
                    margin-top: 20px;
                    text-align: center;
                    box-shadow: 0 8px 20px rgba(0,0,0,0.30);
                ">
                    <div style="
                        color: #E9D5A5;
                        font-size: 16px;
                        font-weight: 600;
                    ">
                        ☄️ ESTIMATED ASTEROID DIAMETER
                    </div>
                    <div style="
                        color: #F4D58D;
                        font-size: 36px;
                        font-weight: 800;
                        margin-top: 10px;
                    ">
                        {predicted_diameter:.3f} km
                    </div>
                    <div style="
                        color: #D8C5AE;
                        font-size: 13px;
                        margin-top: 5px;
                    ">
                        Machine Learning Regression Prediction
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
    elif selected_page == "Model Information":

        st.header("🤖 Machine Learning Model Information")

        st.write(
            "Explore the algorithms used to classify potentially "
            "hazardous asteroids and predict asteroid diameters."
        )

        st.markdown(
            "<div style='height:20px;'></div>",
            unsafe_allow_html=True
        )

        # MODEL SUMMARY CARDS

        model1, model2 = st.columns(2, gap="medium")

        with model1:
            st.markdown(
                """
                <div style="
                    background: linear-gradient(145deg, #30231D, #493326);
                    border: 1px solid #CDA66B;
                    border-left: 5px solid #D6B878;
                    border-radius: 15px;
                    padding: 22px;
                    min-height: 190px;
                    box-shadow: 0 6px 16px rgba(0,0,0,0.25);
                ">
                    <div style="font-size:28px;">☄️</div>
                    <div style="
                        color:#F4D58D;
                        font-size:19px;
                        font-weight:800;
                        margin:10px 0;
                    ">PHA CLASSIFICATION</div>
                    <div style="color:#F0E5D6;font-size:15px;">
                        <b>Selected Algorithm:</b> Extra Trees Classifier
                    </div>
                    <div style="
                        color:#E9D5A5;
                        font-size:13px;
                        margin-top:10px;
                    ">
                        Predicts whether an asteroid belongs to the
                        Potentially Hazardous Asteroid category.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with model2:
            st.markdown(
                """
                <div style="
                    background: linear-gradient(145deg, #30231D, #493326);
                    border: 1px solid #CDA66B;
                    border-left: 5px solid #C18A80;
                    border-radius: 15px;
                    padding: 22px;
                    min-height: 190px;
                    box-shadow: 0 6px 16px rgba(0,0,0,0.25);
                ">
                    <div style="font-size:28px;">📊</div>
                    <div style="
                        color:#F4D58D;
                        font-size:19px;
                        font-weight:800;
                        margin:10px 0;
                    ">DIAMETER REGRESSION</div>
                    <div style="color:#F0E5D6;font-size:15px;">
                        <b>Selected Algorithm:</b> Gradient Boosting Regressor
                    </div>
                    <div style="
                        color:#E9D5A5;
                        font-size:13px;
                        margin-top:10px;
                    ">
                        Estimates asteroid diameter using physical
                        and orbital characteristics.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
                # CLASSIFICATION MODEL PERFORMANCE

        st.markdown(
            """
            <div style="
                margin-top: 35px;
                margin-bottom: 15px;
                color: #F4D58D;
                font-size: 22px;
                font-weight: 800;
            ">
                ☄️ PHA CLASSIFICATION PERFORMANCE
            </div>
            """,
            unsafe_allow_html=True
        )

        classification_metrics = st.columns(4, gap="small")

        metrics = [
            (f"{extra_trees_results['Precision']:.4f}", "PRECISION"),
            (f"{extra_trees_results['Recall']:.4f}", "RECALL"),
            (f"{extra_trees_results['F1 Score']:.4f}", "F1 SCORE"),
            (f"{extra_trees_results['ROC-AUC']:.4f}", "ROC-AUC")
        ]

        for column, (value, label) in zip(classification_metrics, metrics):
            with column:
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(145deg, #30231D, #493326);
                        border: 1px solid #CDA66B;
                        border-radius: 12px;
                        padding: 18px 8px;
                        text-align: center;
                        min-height: 105px;
                    ">
                        <div style="
                            color: #F4D58D;
                            font-size: 25px;
                            font-weight: 800;
                        ">{value}</div>
                        <div style="
                            color: #E9D5A5;
                            font-size: 11px;
                            font-weight: 700;
                            margin-top: 8px;
                        ">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                    # REGRESSION MODEL PERFORMANCE

        st.markdown(
            """
            <div style="
                margin-top: 35px;
                margin-bottom: 15px;
                color: #F4D58D;
                font-size: 22px;
                font-weight: 800;
            ">
                📊 DIAMETER REGRESSION PERFORMANCE
            </div>
            """,
            unsafe_allow_html=True
        )

        regression_metrics = st.columns(3, gap="small")

        metrics = [
            (f"{gradient_boosting_results['R2 Score']:.4f}", "R² SCORE"),
            (f"{gradient_boosting_results['RMSE']:.4f} km", "RMSE"),
            (f"{gradient_boosting_results['MAE']:.4f} km", "MAE")
        ]

        for column, (value, label) in zip(regression_metrics, metrics):
            with column:
                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(145deg, #30231D, #493326);
                        border: 1px solid #CDA66B;
                        border-radius: 12px;
                        padding: 18px 8px;
                        text-align: center;
                        min-height: 105px;
                    ">
                        <div style="
                            color: #F4D58D;
                            font-size: 25px;
                            font-weight: 800;
                        ">{value}</div>
                        <div style="
                            color: #E9D5A5;
                            font-size: 11px;
                            font-weight: 700;
                            margin-top: 8px;
                        ">{label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                    # MODEL PERFORMANCE INTERPRETATION

        st.markdown(
            """
            <div style="
                margin-top: 35px;
                margin-bottom: 15px;
                color: #F4D58D;
                font-size: 22px;
                font-weight: 800;
            ">
                💡 MODEL PERFORMANCE INTERPRETATION
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info(
            "PHA Classification: The Extra Trees model identifies "
            "approximately 67.8% of actual potentially hazardous asteroids "
            "in the test dataset."
        )

        st.info(
            "Diameter Regression: The Gradient Boosting model achieves "
            "an R² score of 0.9382, with an average absolute prediction "
            "error of approximately 0.536 km."
        )
                
        
