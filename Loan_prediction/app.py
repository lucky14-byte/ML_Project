import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Loan Prediction",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# DARK THEME
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
}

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

.card {
    background-color: #171b24;
    border: 1px solid #292f3a;
    border-radius: 14px;
    padding: 22px;
}

.prediction-value {
    font-size: 34px;
    font-weight: 700;
    color: white;
}

.prediction-label {
    color: #9ca3af;
    font-size: 14px;
}

.section-title {
    font-size: 22px;
    font-weight: 600;
    color: white;
    margin-bottom: 15px;
}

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

.footer {
    text-align: center;
    color: #6b7280;
    font-size: 13px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

try:

    with open("loan_model.pkl", "rb") as file:
        model = pickle.load(file)

except FileNotFoundError:

    st.error("❌ loan_model.pkl not found.")

    st.info(
        "Place loan_model.pkl in the same folder as app.py."
    )

    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 💳 LoanPredict")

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

    st.write("Python • Pandas • Scikit-learn • Streamlit")


# ==================================================
# HOME PAGE
# ==================================================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-title">💳 Loan Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine Learning powered loan status prediction'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            '<div class="card">'
            '👤<br><br>'
            '<b>Applicant Analysis</b><br>'
            'Analyze applicant financial information.'
            '</div>',
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            '<div class="card">'
            '🤖<br><br>'
            '<b>Machine Learning</b><br>'
            'Prediction powered by a trained regression model.'
            '</div>',
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            '<div class="card">'
            '📊<br><br>'
            '<b>Financial Analysis</b><br>'
            'Explore credit score and loan-related data.'
            '</div>',
            unsafe_allow_html=True
        )

    st.write("")

    st.info(
        "Go to 🔮 Prediction from the sidebar to enter applicant details."
    )


# ==================================================
# PREDICTION PAGE
# ==================================================

elif page == "🔮 Prediction":

    st.markdown(
        '<div class="main-title">🔮 Loan Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Enter applicant information to generate a model prediction'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    input_col, result_col = st.columns(
        [1, 1],
        gap="large"
    )


    # --------------------------------------------------
    # INPUT SECTION
    # --------------------------------------------------

    with input_col:

        st.markdown(
            '<div class="section-title">'
            '👤 Applicant Details'
            '</div>',
            unsafe_allow_html=True
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30,
            step=1
        )

        income = st.number_input(
            "Income",
            min_value=0.0,
            value=50000.0,
            step=5000.0
        )

        loan_amount = st.number_input(
            "Loan Amount",
            min_value=0.0,
            value=100000.0,
            step=10000.0
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=0.0,
            max_value=900.0,
            value=700.0,
            step=10.0
        )

        employment_years = st.number_input(
            "Employment Years",
            min_value=0.0,
            max_value=50.0,
            value=5.0,
            step=1.0
        )

        existing_loans = st.number_input(
            "Existing Loans",
            min_value=0,
            value=1,
            step=1
        )

        debt_to_income = st.number_input(
            "Debt-to-Income Ratio",
            min_value=0.0,
            value=0.30,
            step=0.05
        )

        st.write("")

        predict_button = st.button(
            "🔮 Predict Loan Status"
        )


    # --------------------------------------------------
    # RESULT SECTION
    # --------------------------------------------------

    with result_col:

        st.markdown(
            '<div class="section-title">'
            '📊 Prediction Result'
            '</div>',
            unsafe_allow_html=True
        )

        if predict_button:

            user_input = pd.DataFrame({

                "age": [age],

                "income": [income],

                "loan_amount": [loan_amount],

                "credit_score": [credit_score],

                "employment_years": [employment_years],

                "existing_loans": [existing_loans],

                "debt_to_income": [debt_to_income]

            })

            try:

                prediction = model.predict(user_input)

                predicted_value = float(prediction[0])
                st.write("Model Prediction Value:", predicted_value)

                if predicted_value >= 0.5:
                    result = "Loan Approved"
                    result_icon = "🟢"
                else:
                    result = "Loan Rejected"
                    result_icon = "🔴"

                st.markdown(
                    '<div class="card">'
                    '<div class="prediction-label">'
                    'Loan Prediction Result'
                    '</div>'
                    f'<div class="prediction-value">'
                    f'{result_icon} {result}'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.write("")

                c1, c2 = st.columns(2)

                with c1:

                    st.metric(
                        "Credit Score",
                        f"{credit_score:.0f}"
                    )

                with c2:

                    st.metric(
                        "Income",
                        f"₹ {income:,.0f}"
                    )

                c3, c4 = st.columns(2)

                with c3:

                    st.metric(
                        "Loan Amount",
                        f"₹ {loan_amount:,.0f}"
                    )

                with c4:

                    st.metric(
                        "DTI Ratio",
                        f"{debt_to_income:.2f}"
                    )

            except Exception as e:

                st.error("Prediction failed.")

                st.code(str(e))

                st.stop()

        else:

            st.info(
                "Enter applicant details and click "
                "'Predict Loan Status'."
            )


    # --------------------------------------------------
    # LOWER SECTION
    # --------------------------------------------------

    if predict_button:

        st.divider()

        graph_col, summary_col = st.columns(
            [1.4, 1],
            gap="large"
        )


        # --------------------------------------------------
        # GRAPH
        # --------------------------------------------------

        with graph_col:

            st.markdown(
                '<div class="section-title">'
                '📈 Credit Score Analysis'
                '</div>',
                unsafe_allow_html=True
            )

            credit_values = list(
                range(
                    max(0, int(credit_score) - 100),
                    min(900, int(credit_score) + 100) + 1,
                    20
                )
            )

            graph_data = pd.DataFrame({

                "age": [age] * len(credit_values),

                "income": [income] * len(credit_values),

                "loan_amount": [loan_amount] * len(credit_values),

                "credit_score": credit_values,

                "employment_years":
                    [employment_years] * len(credit_values),

                "existing_loans":
                    [existing_loans] * len(credit_values),

                "debt_to_income":
                    [debt_to_income] * len(credit_values)

            })

            graph_prediction = model.predict(
                graph_data
            )

            fig, ax = plt.subplots(
                figsize=(6, 3.5)
            )

            fig.patch.set_facecolor(
                "#0e1117"
            )

            ax.set_facecolor(
                "#171b24"
            )

            ax.plot(
                credit_values,
                graph_prediction,
                marker="o",
                linewidth=2
            )

            ax.set_xlabel(
                "Credit Score",
                color="white"
            )

            ax.set_ylabel(
                "Predicted Loan Status",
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


        # --------------------------------------------------
        # SUMMARY
        # --------------------------------------------------

        with summary_col:

            st.markdown(
                '<div class="section-title">'
                '📋 Applicant Summary'
                '</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="card">',
                unsafe_allow_html=True
            )

            st.write(
                f"**Age:** {age} years"
            )

            st.write(
                f"**Income:** ₹ {income:,.0f}"
            )

            st.write(
                f"**Loan Amount:** ₹ {loan_amount:,.0f}"
            )

            st.write(
                f"**Credit Score:** {credit_score:.0f}"
            )

            st.write(
                f"**Employment:** "
                f"{employment_years:.0f} years"
            )

            st.write(
                f"**Existing Loans:** "
                f"{existing_loans}"
            )

            st.write(
                f"**Prediction:** "
                f"{result_icon} {result}"
            )

            st.write(
                f"**Prediction:** "
                f"{predicted_value:.2f}"
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )


# ==================================================
# ANALYSIS PAGE
# ==================================================

elif page == "📊 Analysis":

    st.markdown(
        '<div class="main-title">'
        '📊 Loan Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore how credit score affects the model prediction'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.info(
        "This analysis keeps the other applicant "
        "features fixed while changing the credit score."
    )

    st.markdown(
        '<div class="section-title">'
        '📈 Credit Score Analysis'
        '</div>',
        unsafe_allow_html=True
    )

    analysis_credit = st.slider(
        "Select Credit Score",
        0,
        900,
        700,
        10
    )

    analysis_data = pd.DataFrame({

        "age": [30],

        "income": [50000],

        "loan_amount": [100000],

        "credit_score": [analysis_credit],

        "employment_years": [5],

        "existing_loans": [1],

        "debt_to_income": [0.30]

    })

    analysis_prediction = model.predict(
        analysis_data
    )

    st.metric(
        "Predicted Loan Status",
        f"{float(analysis_prediction[0]):.2f}"
    )


# ==================================================
# ABOUT PAGE
# ==================================================

elif page == "ℹ️ About":

    st.markdown(
        '<div class="main-title">'
        'ℹ️ About the Project'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Loan Prediction using Machine Learning'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        "### 🤖 Machine Learning Model"
    )

    st.write(
        "This application uses a trained "
        "Linear Regression model to generate "
        "loan status predictions based on applicant "
        "financial information."
    )

    st.markdown(
        "### 📌 Input Features"
    )

    st.write(
        "- Age\n"
        "- Income\n"
        "- Loan Amount\n"
        "- Credit Score\n"
        "- Employment Years\n"
        "- Existing Loans\n"
        "- Debt-to-Income Ratio"
    )

    st.markdown(
        "### 🛠️ Technologies"
    )

    st.write(
        "Python • Pandas • NumPy • "
        "Scikit-learn • Matplotlib • Streamlit"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="footer">'
    'Loan Prediction • Machine Learning Dashboard'
    '</div>',
    unsafe_allow_html=True
)