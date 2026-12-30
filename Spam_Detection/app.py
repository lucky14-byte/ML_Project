import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")

# ==========================================================
# CUSTOM CSS
# ==========================================================
st.markdown(
    """
<style>
.main {background-color: #f5f7fb;}
[data-testid="stSidebar"] {background-color: #111827;}
[data-testid="stSidebar"] * {color: white;}
.logo {font-size: 28px; font-weight: 800; text-align: center; padding: 10px;}
.subtitle {text-align: center; color: #9ca3af; font-size: 13px; margin-bottom: 25px;}
.card {background: white; padding: 22px; border-radius: 16px;
       box-shadow: 0 4px 18px rgba(0,0,0,0.06); border: 1px solid #e5e7eb;}
.metric-title {color: #6b7280; font-size: 14px;}
.metric-value {font-size: 28px; font-weight: 700; margin-top: 5px; color: #111827;}
.prediction-spam {background: #fee2e2; border: 1px solid #fecaca; color: #991b1b;
       padding: 25px; border-radius: 16px; text-align: center; font-size: 30px; font-weight: 800;}
.prediction-ham {background: #dcfce7; border: 1px solid #bbf7d0; color: #166534;
       padding: 25px; border-radius: 16px; text-align: center; font-size: 30px; font-weight: 800;}
.info-box {background: #eff6ff; border-left: 5px solid #2563eb; padding: 18px;
       border-radius: 10px; color: #1e3a8a;}
</style>
""",
    unsafe_allow_html=True,
)


def card(title, value):
    return f"""
    <div class="card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
    </div>
    """


def gap():
    st.markdown("<br>", unsafe_allow_html=True)


# ==========================================================
# LOAD DATA
# ==========================================================
@st.cache_data
def load_data(path):
    return pd.read_csv(path).dropna()


if not os.path.exists(DATASET_PATH):
    st.error(f"❌ dataset.csv nahi mili: `{DATASET_PATH}`. File ko app.py ke same folder me rakho.")
    st.stop()

df = load_data(DATASET_PATH)


# ==========================================================
# TRAIN MODEL
# ==========================================================
@st.cache_resource
def train_model(df):
    X, y = df["message"], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)

    kw = dict(pos_label="spam", zero_division=0)
    return dict(
        model=model,
        vectorizer=vectorizer,
        X_train=X_train,
        X_test=X_test,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, **kw),
        recall=recall_score(y_test, y_pred, **kw),
        f1=f1_score(y_test, y_pred, **kw),
        cm=confusion_matrix(y_test, y_pred, labels=["ham", "spam"]),
        report=classification_report(y_test, y_pred, zero_division=0, output_dict=True),
    )


R = train_model(df)
model, vectorizer = R["model"], R["vectorizer"]
SPAM_IDX = list(model.classes_).index("spam")


def predict(texts):
    X = vectorizer.transform(texts)
    return model.predict(X), model.predict_proba(X)[:, SPAM_IDX]


def plot_cm(cmap=None, size=(6, 4)):
    fig, ax = plt.subplots(figsize=size)
    sns.heatmap(R["cm"], annot=True, fmt="d", cmap=cmap,
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig


# ==========================================================
# SIDEBAR
# ==========================================================
with st.sidebar:
    st.markdown('<div class="logo">🛡️ SpamGuard AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI Powered Spam Detection</div>', unsafe_allow_html=True)

    menu = st.radio(
        "MENU",
        [
            "🏠 Dashboard",
            "🔍 Spam Detector",
            "📊 Model Performance",
            "📈 Analytics",
            "📋 Dataset Explorer",
            "🧪 Test Multiple Emails",
            "⚙️ Model Information",
        ],
    )
    st.markdown("---")
    st.caption("Machine Learning")
    st.caption("TF-IDF + Logistic Regression")

# ==========================================================
# DASHBOARD
# ==========================================================
if menu == "🏠 Dashboard":
    st.title("🏠 Spam Detection Dashboard")
    st.write("Monitor your machine learning model and analyze spam emails.")
    gap()

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(card("Total Emails", len(df)), unsafe_allow_html=True)
    c2.markdown(card("Spam Emails", int((df["label"] == "spam").sum())), unsafe_allow_html=True)
    c3.markdown(card("Ham Emails", int((df["label"] == "ham").sum())), unsafe_allow_html=True)
    c4.markdown(card("Accuracy", f"{R['accuracy'] * 100:.2f}%"), unsafe_allow_html=True)
    gap()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📊 Email Distribution")
        counts = df["label"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(counts.index, counts.values, color=["#2563eb", "#ef4444"][: len(counts)])
        ax.set_xlabel("Email Type")
        ax.set_ylabel("Count")
        ax.set_title("Spam vs Ham")
        st.pyplot(fig)
    with col2:
        st.markdown("### 🎯 Confusion Matrix")
        st.pyplot(plot_cm())

# ==========================================================
# SPAM DETECTOR
# ==========================================================
elif menu == "🔍 Spam Detector":
    st.title("🔍 Spam Email Detector")
    st.write("Enter an email or message and let the AI classify it.")

    email = st.text_area(
        "✉️ Enter Email / Message",
        height=220,
        placeholder="Example: Congratulations! You have won a free prize...",
    )

    if st.button("🔎 Analyze Message", use_container_width=True):
        if not email.strip():
            st.warning("Please enter an email or message.")
        else:
            preds, probs = predict([email])
            prediction, p = preds[0], float(probs[0])
            gap()

            if prediction == "spam":
                st.markdown('<div class="prediction-spam">🚨 SPAM EMAIL DETECTED</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="prediction-ham">✅ HAM / SAFE EMAIL</div>',
                            unsafe_allow_html=True)
            gap()

            c1, c2, c3 = st.columns(3)
            c1.metric("Prediction", prediction.upper())
            c2.metric("Spam Probability", f"{p * 100:.2f}%")
            c3.metric("Ham Probability", f"{(1 - p) * 100:.2f}%")
            st.progress(p)

            # Words that influenced the decision
            vec = vectorizer.transform([email]).tocoo()
            if vec.nnz:
                names = vectorizer.get_feature_names_out()
                sign = 1 if SPAM_IDX == 1 else -1
                impact = vec.data * model.coef_[0][vec.col] * sign
                words = pd.DataFrame({"Word": names[vec.col], "Impact": impact})
                words = words.reindex(words.Impact.abs().sort_values(ascending=False).index).head(8)
                with st.expander("🔬 Kaun se words ne decision par asar dala?"):
                    st.bar_chart(words.set_index("Word"))
                    st.caption("Positive = spam ki taraf, negative = ham ki taraf")

# ==========================================================
# MODEL PERFORMANCE
# ==========================================================
elif menu == "📊 Model Performance":
    st.title("📊 Model Performance")
    st.write("Evaluation results of the Logistic Regression classifier.")
    gap()

    cols = st.columns(4)
    for col, (name, key) in zip(
        cols,
        [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1 Score", "f1")],
    ):
        col.markdown(card(name, f"{R[key] * 100:.2f}%"), unsafe_allow_html=True)
    gap()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎯 Confusion Matrix")
        st.pyplot(plot_cm(cmap="Blues", size=(6, 5)))
    with col2:
        st.subheader("📋 Classification Report")
        rep = pd.DataFrame(R["report"]).transpose()
        st.dataframe(rep.round(3), use_container_width=True)

# ==========================================================
# ANALYTICS
# ==========================================================
elif menu == "📈 Analytics":
    st.title("📈 Email Analytics")
    st.write("Explore patterns and statistics from your dataset.")
    gap()

    counts = df["label"].value_counts()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Spam / Ham Distribution")
        fig, ax = plt.subplots()
        ax.bar(counts.index, counts.values, color=["#2563eb", "#ef4444"][: len(counts)])
        ax.set_title("Email Classification Distribution")
        st.pyplot(fig)
    with col2:
        st.subheader("🥧 Percentage Distribution")
        fig, ax = plt.subplots()
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%")
        ax.set_title("Spam vs Ham Percentage")
        st.pyplot(fig)
    gap()

    st.subheader("🔤 Top Words")
    n = st.slider("Kitne words dikhaye?", 5, 30, 15)
    sign = 1 if SPAM_IDX == 1 else -1
    coefs = model.coef_[0] * sign
    names = vectorizer.get_feature_names_out()
    order = np.argsort(coefs)
    t1, t2 = st.columns(2)
    with t1:
        st.caption("🚨 Top spam words")
        top = order[-n:][::-1]
        st.bar_chart(pd.DataFrame({"word": names[top], "weight": coefs[top]}).set_index("word"))
    with t2:
        st.caption("✅ Top ham words")
        top = order[:n]
        st.bar_chart(pd.DataFrame({"word": names[top], "weight": -coefs[top]}).set_index("word"))
    gap()

    st.subheader("📏 Dataset Statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training Records", len(R["X_train"]))
    c2.metric("Testing Records", len(R["X_test"]))
    c3.metric("TF-IDF Features", len(vectorizer.get_feature_names_out()))

# ==========================================================
# DATASET EXPLORER
# ==========================================================
elif menu == "📋 Dataset Explorer":
    st.title("📋 Dataset Explorer")
    st.write("Explore the dataset used to train the spam detection model.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    gap()

    tabs = st.tabs(["📄 Dataset", "🔝 First 5 Rows", "🔚 Last 5 Rows", "ℹ️ Information", "📊 Labels"])
    with tabs[0]:
        search = st.text_input("🔎 Search in messages")
        view = df[df["message"].str.contains(search, case=False, na=False)] if search else df
        st.dataframe(view, use_container_width=True, height=450)
    with tabs[1]:
        st.dataframe(df.head(), use_container_width=True)
    with tabs[2]:
        st.dataframe(df.tail(), use_container_width=True)
    with tabs[3]:
        info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Missing Values": [int(df[c].isnull().sum()) for c in df.columns],
        })
        st.dataframe(info, use_container_width=True, hide_index=True)
    with tabs[4]:
        st.dataframe(
            df["label"].value_counts().rename_axis("Label").reset_index(name="Count"),
            use_container_width=True, hide_index=True,
        )

# ==========================================================
# MULTIPLE EMAIL TESTING
# ==========================================================
elif menu == "🧪 Test Multiple Emails":
    st.title("🧪 Test Multiple Emails")
    st.write("Test multiple messages at the same time (ek line = ek message), ya CSV upload karo.")

    emails_text = st.text_area(
        "✉️ Enter Messages",
        height=250,
        placeholder="Congratulations! You won a free prize.\nPlease send me the project report tomorrow.\nURGENT! Claim your reward now.\nCan we meet tomorrow?",
    )
    uploaded = st.file_uploader("…ya CSV upload karo (column: message)", type="csv")

    if st.button("🚀 Analyze All", use_container_width=True):
        emails = [e.strip() for e in emails_text.split("\n") if e.strip()]
        if uploaded is not None:
            up = pd.read_csv(uploaded)
            if "message" in up.columns:
                emails += up["message"].dropna().astype(str).tolist()
            else:
                st.error("CSV me 'message' column hona zaroori hai.")

        if not emails:
            st.warning("Please enter at least one message.")
        else:
            preds, probs = predict(emails)
            result = pd.DataFrame({
                "Message": emails,
                "Prediction": [p.upper() for p in preds],
                "Spam Probability": [f"{p * 100:.2f}%" for p in probs],
            })
            n_spam = int((preds == "spam").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("Total", len(emails))
            c2.metric("Spam", n_spam)
            c3.metric("Ham", len(emails) - n_spam)
            st.dataframe(result, use_container_width=True, height=400)
            st.download_button("⬇️ Download results", result.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")

# ==========================================================
# MODEL INFORMATION
# ==========================================================
elif menu == "⚙️ Model Information":
    st.title("⚙️ Model Information")
    st.write("Technical information about the spam detection pipeline.")
    gap()

    st.markdown(
        """
        <div class="info-box">
        <h3>🧠 Machine Learning Pipeline</h3>
        <p>Email / Message ➜ TF-IDF Vectorization ➜ Logistic Regression ➜ Spam / Ham Prediction</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    gap()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔤 TF-IDF")
        st.write("TF-IDF converts text messages into numerical features that the model can understand.")
        st.write("**Lowercase:** True")
        st.write("**Stop Words:** English")
        st.write("**N-Gram Range:** (1, 2)")
    with col2:
        st.subheader("🤖 Logistic Regression")
        st.write("Logistic Regression classifies messages into spam and ham.")
        st.write("**Maximum Iterations:** 1000")
        st.write("**Test Size:** 20%")
        st.write("**Random State:** 42")
    gap()

    st.subheader("📦 Model Components")
    st.dataframe(
        pd.DataFrame({
            "Component": ["Dataset", "Feature Extraction", "Machine Learning Model",
                          "Classification", "Target Column"],
            "Value": [os.path.basename(DATASET_PATH), "TF-IDF", "Logistic Regression",
                      "Binary Classification", "label"],
        }),
        use_container_width=True, hide_index=True,
    )