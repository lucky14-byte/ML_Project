import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)


# =========================================================
# DARK THEME
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background-color: #151922;
    border-right: 1px solid #292f3a;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p {
    color: white;
}

/* Main title */

.main-title {
    font-size: 36px;
    font-weight: 700;
    color: white;
}

.subtitle {
    color: #9ca3af;
    font-size: 16px;
    margin-bottom: 25px;
}

/* Cards */

.card {
    background-color: #171b24;
    border: 1px solid #292f3a;
    border-radius: 14px;
    padding: 22px;
}

/* Prediction */

.prediction-price {
    font-size: 34px;
    font-weight: 700;
    color: white;
}

.prediction-label {
    color: #9ca3af;
    font-size: 14px;
}

/* Section */

.section-title {
    font-size: 22px;
    font-weight: 600;
    color: white;
    margin-bottom: 15px;
}

/* Button */

.stButton > button {
    width: 100%;
    height: 45px;
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1d4ed8;
}

/* Footer */

.footer {
    text-align: center;
    color: #6b7280;
    font-size: 13px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL
# =========================================================

try:

    with open("house_price_model.pkl", "rb") as file:
        model = pickle.load(file)

except FileNotFoundError:

    st.error("❌ house_price_model.pkl not found.")

    st.info(
        "Place house_price_model.pkl in the same folder as app.py."
    )

    st.stop()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("# 🏠 HousePredict")

    st.caption("Machine Learning Dashboard")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "🔮 Prediction",
            "📊 Analysis",
            "ℹ️ About"
        ]
    )

    st.divider()

    st.caption("Model")

    st.write("Linear Regression")

    st.caption("Built with")

    st.write("Python • Pandas • Streamlit")


# =========================================================
# HOME PAGE
# =========================================================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-title">🏠 House Price Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning powered house price estimation'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            '<div class="card">🏡<br><br>'
            '<b>Property Analysis</b><br>'
            'Enter property details to estimate its price.'
            '</div>',
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            '<div class="card">🤖<br><br>'
            '<b>Machine Learning</b><br>'
            'Prediction powered by a trained regression model.'
            '</div>',
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            '<div class="card">📊<br><br>'
            '<b>Price Analysis</b><br>'
            'Visualize the relationship between area and price.'
            '</div>',
            unsafe_allow_html=True
        )

    st.write("")

    st.info(
        "Go to 🔮 Prediction from the sidebar to estimate a house price."
    )


# =========================================================
# PREDICTION PAGE
# =========================================================

elif page == "🔮 Prediction":

    st.markdown(
        '<div class="main-title">🔮 House Price Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter the property information below'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # -----------------------------------------------------
    # INPUT + RESULT
    # -----------------------------------------------------

    input_col, result_col = st.columns(
        [1, 1],
        gap="large"
    )

    # =====================================================
    # INPUT
    # =====================================================

    with input_col:

        st.markdown(
            '<div class="section-title">🏡 Property Details</div>',
            unsafe_allow_html=True
        )

        area = st.number_input(
            "Area (Square Feet)",
            min_value=100,
            max_value=10000,
            value=2000,
            step=100
        )

        bedrooms = st.number_input(
            "Number of Bedrooms",
            min_value=1,
            max_value=20,
            value=3,
            step=1
        )

        bathrooms = st.number_input(
            "Number of Bathrooms",
            min_value=1,
            max_value=20,
            value=2,
            step=1
        )

        age = st.number_input(
            "House Age (Years)",
            min_value=0,
            max_value=100,
            value=5,
            step=1
        )

        st.write("")

        predict_button = st.button(
            "🔮 Predict House Price"
        )


    # =====================================================
    # RESULT
    # =====================================================

    with result_col:

        st.markdown(
            '<div class="section-title">📊 Prediction Result</div>',
            unsafe_allow_html=True
        )

        if predict_button:

            new_house = pd.DataFrame({

                "area": [area],

                "bedrooms": [bedrooms],

                "bathrooms": [bathrooms],

                "age": [age]

            })

            try:

                prediction = model.predict(new_house)

                predicted_price = float(prediction[0])

                st.markdown(
                    '<div class="card">'
                    '<div class="prediction-label">'
                    'Estimated House Price'
                    '</div>'
                    f'<div class="prediction-price">'
                    f'₹ {predicted_price:,.2f}'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.write("")

                c1, c2 = st.columns(2)

                with c1:

                    st.metric(
                        "Area",
                        f"{area:,} sq ft"
                    )

                with c2:

                    st.metric(
                        "Bedrooms",
                        bedrooms
                    )

                c3, c4 = st.columns(2)

                with c3:

                    st.metric(
                        "Bathrooms",
                        bathrooms
                    )

                with c4:

                    st.metric(
                        "House Age",
                        f"{age} yrs"
                    )

            except Exception as e:

                st.error("Prediction failed.")

                st.code(str(e))

        else:

            st.info(
                "Enter the property details and click "
                "'Predict House Price'."
            )


    # =====================================================
    # SMALL GRAPH BESIDE INFORMATION
    # =====================================================

    if predict_button:

        st.divider()

        graph_col, info_col = st.columns(
            [1.4, 1],
            gap="large"
        )

        # -------------------------------------------------
        # GRAPH
        # -------------------------------------------------

        with graph_col:

            st.markdown(
                '<div class="section-title">📈 Price Analysis</div>',
                unsafe_allow_html=True
            )

            start_area = max(100, area - 1000)

            end_area = min(10000, area + 1000)

            area_values = list(
                range(
                    int(start_area),
                    int(end_area) + 1,
                    200
                )
            )

            if area not in area_values:

                area_values.append(area)

            area_values = sorted(area_values)

            graph_data = pd.DataFrame({

                "area": area_values,

                "bedrooms": [bedrooms] * len(area_values),

                "bathrooms": [bathrooms] * len(area_values),

                "age": [age] * len(area_values)

            })

            graph_prediction = model.predict(
                graph_data
            )

            fig, ax = plt.subplots(
                figsize=(6, 3.5)
            )

            fig.patch.set_facecolor("#0e1117")

            ax.set_facecolor("#171b24")

            ax.plot(
                area_values,
                graph_prediction,
                marker="o",
                linewidth=2
            )

            ax.set_xlabel(
                "Area",
                color="white"
            )

            ax.set_ylabel(
                "Price",
                color="white"
            )

            ax.tick_params(
                colors="white"
            )

            ax.grid(
                alpha=0.15
            )

            for spine in ax.spines.values():

                spine.set_color(
                    "#303746"
                )

            st.pyplot(
                fig,
                use_container_width=True
            )


        # -------------------------------------------------
        # PROPERTY SUMMARY
        # -------------------------------------------------

        with info_col:

            st.markdown(
                '<div class="section-title">'
                '📋 Property Summary'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="card">',
                unsafe_allow_html=True
            )

            st.write(f"**Area:** {area:,} sq ft")

            st.write(f"**Bedrooms:** {bedrooms}")

            st.write(f"**Bathrooms:** {bathrooms}")

            st.write(f"**House Age:** {age} years")

            st.write(
                f"**Predicted Price:** "
                f"₹ {predicted_price:,.2f}"
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )


# =========================================================
# ANALYSIS PAGE
# =========================================================

elif page == "📊 Analysis":

    st.markdown(
        '<div class="main-title">📊 Price Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore how property area relates to predicted price'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.info(
        "This analysis uses the trained Linear Regression model."
    )

    st.markdown(
        '<div class="section-title">'
        '📈 Model Prediction Curve'
        '</div>',
        unsafe_allow_html=True
    )

    analysis_area = st.slider(
        "Select area",
        100,
        10000,
        2000,
        100
    )

    analysis_data = pd.DataFrame({

        "area": [analysis_area],

        "bedrooms": [3],

        "bathrooms": [2],

        "age": [5]

    })

    analysis_prediction = model.predict(
        analysis_data
    )

    st.metric(
        "Predicted Price",
        f"₹ {float(analysis_prediction[0]):,.2f}"
    )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "ℹ️ About":

    st.markdown(
        '<div class="main-title">ℹ️ About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'House Price Prediction using Machine Learning'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 🤖 Machine Learning Model")

    st.write(
        "This application uses a trained Linear Regression "
        "model to estimate house prices."
    )

    st.markdown("### 📌 Input Features")

    st.write(
        "- Area\n"
        "- Number of Bedrooms\n"
        "- Number of Bathrooms\n"
        "- House Age"
    )

    st.markdown("### 🛠️ Technologies")

    st.write(
        "Python • Pandas • Scikit-learn • Streamlit"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(
    '<div class="footer">'
    'House Price Prediction • Machine Learning Dashboard'
    '</div>',
    unsafe_allow_html=True
)