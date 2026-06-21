import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="EduPredict AI", page_icon="🚀", layout="wide")

# --- CUSTOM CSS FOR ANIMATIONS & STYLING ---
st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        font-weight: 800 !important;
        text-align: center;
        animation: fadeIn 2s;
    }
    .stMetric {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: transform 0.3s ease;
    }
    .stMetric:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 15px rgba(0,0,0,0.2);
    }
    @keyframes fadeIn {
        0% { opacity: 0; }
        100% { opacity: 1; }
    }
    </style>
""", unsafe_allow_html=True)

# --- APP HEADER ---
st.markdown('<p class="main-header">🚀 EduPredict AI: Student Dropout Predictor</p>', unsafe_allow_html=True)
st.markdown("<center>Upload your dataset below to dynamically train the machine learning engine.</center>", unsafe_allow_html=True)
st.divider()

# --- SIDEBAR & FILE UPLOAD ---
with st.sidebar:
    st.header("⚙️ Data Engine")
    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

# --- STRICT RULE: NO FILE = ERROR ---
if uploaded_file is None:
    st.warning("🚨 **File is not found.** Please upload a dataset in the sidebar to unlock the predictor.")
    st.info("The AI engine is currently in sleep mode. Awaiting data...")
    st.stop()

# --- MAIN LOGIC ---
df = pd.read_csv(uploaded_file)
st.toast("✅ Dataset uploaded successfully!", icon="🎉")

tab1, tab2, tab3 = st.tabs(["📂 Data Preview", "🧠 Train Engine", "📊 Visual Analytics"])

with tab1:
    st.subheader("Raw Data Inspector")
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Total Records Found: {len(df)}")

with tab2:
    st.subheader("Configure Artificial Intelligence")
    col1, col2 = st.columns(2)
    with col1:
        target_column = st.selectbox("🎯 Select the Target Column to Predict:", options=df.columns, index=len(df.columns)-1)
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        train_button = st.button("⚡ Initialize Training Sequence", type="primary", use_container_width=True)

    if train_button:
        with st.spinner("🤖 Analyzing data patterns and building Decision Tree..."):
            df_clean = df.dropna()
            cols_to_drop = [col for col in ['learner_id', 'enrollment_date', 'last_activity_date'] if col in df_clean.columns]
            df_clean = df_clean.drop(columns=cols_to_drop)

            X_raw = df_clean.drop(target_column, axis=1)
            y = df_clean[target_column]
            X = pd.get_dummies(X_raw, drop_first=True)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model = DecisionTreeClassifier(max_depth=4, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            st.session_state['trained'] = True
            st.session_state['acc'] = accuracy_score(y_test, y_pred) * 100
            st.session_state['model'] = model
            st.session_state['X_columns'] = X.columns
            st.session_state['classes'] = [str(c) for c in model.classes_]

        st.success("Training Complete!")
        st.balloons()

with tab3:
    if 'trained' in st.session_state:
        st.subheader("Model Performance Dashboard")
        m1, m2, m3 = st.columns(3)
        m1.metric(label="🎯 Model Accuracy", value=f"{st.session_state['acc']:.2f}%")
        m2.metric(label="📚 Total Data Points", value=f"{len(df)}")
        m3.metric(label="⚡ Algorithm", value="Decision Tree")
        
        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Top Predictive Features")
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            importances = st.session_state['model'].feature_importances_
            indices = np.argsort(importances)[::-1][:7]
            sns.barplot(x=importances[indices], y=st.session_state['X_columns'][indices], palette="coolwarm", ax=ax1)
            ax1.set_xlabel("Importance Weight")
            st.pyplot(fig1)
            
        with c2:
            st.markdown("#### Logic Mapping")
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            plot_tree(st.session_state['model'], feature_names=st.session_state['X_columns'], class_names=st.session_state['classes'], filled=True, rounded=True, ax=ax2)
            st.pyplot(fig2)
    else:
        st.info("👈 Go to the 'Train Engine' tab and run the model to view analytics.")
