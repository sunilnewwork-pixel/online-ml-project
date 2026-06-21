import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# --- ADVANCED PAGE CONFIGURATION ---
st.set_page_config(page_title="EduPredict AI Enterprise", page_icon="🎓", layout="wide")

# --- CUSTOM CSS FOR HIGH-ENGAGEMENT UI & HOVER ANIMATIONS ---
st.markdown("""
    <style>
    /* Gradient Title Styling */
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.2rem !important;
        font-weight: 800 !important;
        text-align: center;
        margin-bottom: 5px;
        animation: fadeIn 1.5s ease-in-out;
    }
    .sub-header {
        text-align: center;
        color: #57606f;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
    /* Metric Card Custom Styling with Soft Hover Shift */
    .stMetric {
        background: #ffffff;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        border: 1px solid #e1e8ed;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    .stMetric:hover {
        transform: translateY(-6px);
        box-shadow: 0 12px 24px rgba(0,0,0,0.12);
        border-color: #2a5298;
    }
    /* Keyframe Animations */
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(-10px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    </style>
""", unsafe_allow_html=True)

# --- APP LAYOUT HEADER ---
st.markdown('<p class="main-header">🎓 EduPredict AI: Student Dropout Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Fine-tuned machine learning engine for predictive student lifecycle analytics</p>', unsafe_allow_html=True)
st.divider()

# --- SIDEBAR INTERFACE & HYPERPARAMETER TUNING ---
with st.sidebar:
    st.markdown("### 🛠️ Control Center")
    uploaded_file = st.file_uploader("Upload Student Dataset (CSV)", type=["csv"])
    
    st.markdown("---")
    st.markdown("### 🧠 Model Tuning Parameters")
    # Allows the user to fine-tune the decision tree complexity live
    max_depth = st.slider("Tree Depth (Complexity)", min_value=2, max_value=10, value=5, step=1)
    criterion = st.selectbox("Splitting Criterion", options=["gini", "entropy"])
    test_size = st.slider("Testing Data Split (%)", min_value=10, max_value=40, value=20, step=5) / 100

# --- STRICTION GUARDRAIL: STOP IF FILE NOT FOUND ---
if uploaded_file is None:
    st.warning("🚨 **File is not found.** Please upload a student data CSV file via the sidebar engine to unlock optimization.")
    st.info("💡 The predictive AI framework is standing by. Awaiting raw dataset upload...")
    st.stop()

# --- DATA MANIPULATION & PIPELINE ---
# Read dataset directly from file buffer
df = pd.read_csv(uploaded_file)
st.toast("Dataset ingested successfully!", icon="🚀")

# Setup layout tabs
tab_data, tab_train, tab_analytics = st.tabs(["📂 Dataset Explorer", "⚡ Engine Optimization", "📊 Advanced Analytics"])

with tab_data:
    st.subheader("📋 Ingested Student Records Summary")
    st.dataframe(df.head(10), use_container_width=True)
    
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Dataset Attributes Detected:**")
        st.write(list(df.columns))
    with c_right:
        st.markdown("**Operational Scope:**")
        st.metric("Total Records Identified", f"{len(df):,}")

with tab_train:
    st.subheader("⚙️ Fine-Tune Predictive Engine")
    st.markdown("Select the target classification column. The engine automatically processes structural fields like *religion*, *course enrolled*, and *exam section* into actionable spatial metrics.")
    
    target_column = st.selectbox("🎯 Target Label for Dropout Prediction:", options=df.columns, index=len(df.columns)-1)
    
    run_pipeline = st.button("🚀 Initialize Fine-Tuned Model Pipeline", type="primary", use_container_width=True)
    
    if run_pipeline:
        with st.spinner("Executing rigorous data alignment, vectorization, and model training..."):
            
            # 1. Clean missing values natively
            df_pipeline = df.dropna().copy()
            
            # 2. Strict Identifier & Date Isolation
            # Automatically scans and eliminates heavy structural fields that confuse math logic
            blacklisted_patterns = ['id', 'date', 'enroll_date', 'student_id', 'learner_id']
            cols_to_drop = [col for col in df_pipeline.columns if any(p in col.lower() for p in blacklisted_patterns) and col != target_column]
            df_pipeline = df_pipeline.drop(columns=cols_to_drop)
            
            # 3. Target Vector Integrity Check
            y_target = df_pipeline[target_column]
            if y_target.dtype in ['float64', 'float32'] and y_target.nunique() > 15:
                st.error(f"❌ **Invalid Target Selection:** '{target_column}' is recognized as a continuous decimal score. For optimal classification accuracy, please select a discrete target column (e.g., 'label', 'course_completed', or multi-class text flags).")
                st.stop()
                
            # 4. Feature Space Separation
            X_features = df_pipeline.drop(columns=[target_column])
            
            # 5. One-Hot Vector Categorical Encoding
            # This safely maps text columns like religion or course names into continuous numbers
            X_encoded = pd.get_dummies(X_features, drop_first=True)
            
            # 6. Train-Test Stratification
            X_train, X_test, y_train, y_test = train_test_split(
                X_encoded, y_target, test_size=test_size, random_state=42, stratify=y_target if y_target.nunique() < 10 else None
            )
            
            # 7. Model Optimization Sequence
            clf_engine = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion, random_state=42)
            clf_engine.fit(X_train, y_train)
            predictions = clf_engine.predict(X_test)
            
            # 8. Store Session State Metrics
            st.session_state['trained'] = True
            st.session_state['accuracy'] = accuracy_score(y_test, predictions) * 100
            st.session_state['model'] = clf_engine
            st.session_state['feature_names'] = X_encoded.columns
            st.session_state['class_labels'] = [str(c) for c in clf_engine.classes_]
            
            # Dynamic Classification Report Generation
            report_dict = classification_report(y_test, predictions, output_dict=True)
            st.session_state['perf_report'] = pd.DataFrame(report_dict).transpose()
            
        st.success("Target Alignment and Machine Learning Training Finished Successfully!")
        st.balloons()

with tab_analytics:
    if 'trained' in st.session_state:
        st.subheader("🎯 Model Optimization Performance Report")
        
        # Performance Evaluation Panels
        p1, p2, p3 = st.columns(3)
        p1.metric("Overall System Accuracy", f"{st.session_state['accuracy']:.2f}%")
        p2.metric("Hyperparameter Max Depth", f"{max_depth} Levels")
        p3.metric("Splitting Metric Employed", f"{criterion.upper()}")
        
        st.markdown("### 📋 Mathematical Precision Analysis Matrix")
        st.dataframe(st.session_state['perf_report'], use_container_width=True)
        
        st.divider()
        
        # High-Fidelity Charting Operations
        layout_left, layout_right = st.columns(2)
        
        with layout_left:
            st.markdown("#### 📊 Key Predictive Features (What Drives Dropouts Most?)")
            fig_importance, ax_imp = plt.subplots(figsize=(7, 4.5))
            
            weights = st.session_state['model'].feature_importances_
            sorted_indices = np.argsort(weights)[::-1]
            top_features_to_show = min(8, len(sorted_indices))
            
            sns.barplot(
                x=weights[sorted_indices][:top_features_to_show],
                y=st.session_state['feature_names'][sorted_indices][:top_features_to_show],
                palette="viridis",
                ax=ax_imp
            )
            ax_imp.set_xlabel("Predictive Structural Weight")
            st.pyplot(fig_importance)
            
        with layout_right:
            st.markdown("#### 🧠 Extracted Decision Tree Pathway Architecture")
            fig_tree, ax_tree = plt.subplots(figsize=(7, 4.5))
            
            plot_tree(
                st.session_state['model'],
                feature_names=st.session_state['feature_names'],
                class_names=st.session_state['class_labels'],
                filled=True,
                rounded=True,
                fontsize=6,
                max_depth=2, # Limits visual clutter on front interface page
                ax=ax_tree
            )
            st.pyplot(fig_tree)
            
    else:
        st.info("👈 Systems Idle. Please direct to the 'Engine Optimization' tab and initialize training to populate validation metrics.")
