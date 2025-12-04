import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.utils import resample
from sklearn.impute import SimpleImputer

import warnings
warnings.filterwarnings('ignore')

# -------------------------------------------------------------------
# STREAMLIT PAGE CONFIG & STYLE
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Student Burnout Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    .low-burnout {
        background-color: #d4edda;
        border: 2px solid #c3e6cb;
        color: #155724;
    }
    .moderate-burnout {
        background-color: #fff3cd;
        border: 2px solid #ffeaa7;
        color: #856404;
    }
    .high-burnout {
        background-color: #f8d7da;
        border: 2px solid #f5c6cb;
        color: #721c24;
    }
    .small-text {
        font-size: 0.9rem;
        color: #555;
    }
</style>
""", unsafe_allow_html=True)

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# -------------------------------------------------------------------
# MODEL CLASS
# -------------------------------------------------------------------
class BurnoutModel:
    def __init__(self):
        self.is_trained = False
        self.best_model_name = None
        self.active_model_name = None      # <- model used for prediction

        self.imputer = None
        self.scaler = None
        self.le_y = None
        self.feature_names = None

        self.results = None                # dict: metrics per model
        self.y_test = None                 # common y_test for all models
        self.feature_importance_df = None
        self.corr_with_target = None

        # For mapping
        self.attendance_mapping = {
            "Less than 60%": 0,
            "60–75%": 1,
            "75–90%": 2,
            "More than 90%": 3
        }
        self.exam_week_mapping = {"No": 0, "Yes": 1}

    # --------------- DATA LOADING ----------------
    @st.cache_data
    def load_data(_self, path="final_data.csv"):
        try:
            df = pd.read_csv(path)
            return df
        except FileNotFoundError:
            st.error(f"❌ File '{path}' not found. Please run clean_data.py first.")
            return None

    # --------------- BURNOUT CATEGORY -----------
    def categorize_burnout(self, value):
        try:
            v = float(value)
        except Exception:
            return np.nan
        
        if v <= 2.6:
            return "Low"
        elif v <= 3.2:
            return "Moderate"
        else:
            return "High"

    # --------------- FEATURE ENGINEERING --------
    def create_interaction_features(self, df):
        df = df.copy()

        # Sleep efficiency
        if all(col in df.columns for col in ['sleep_hours_per_night_avg', 'average_daily_screen_time_hrs']):
            df['sleep_efficiency'] = df['sleep_hours_per_night_avg'] / (df['average_daily_screen_time_hrs'] + 1)

        # Study intensity
        if all(col in df.columns for col in ['study_hours_per_week', 'how_heavy_did_your_academic_workload_feel_this_week']):
            df['study_intensity'] = df['study_hours_per_week'] * df['how_heavy_did_your_academic_workload_feel_this_week']

        # Wellness score
        wellness_factors = []
        if 'exercise_days_per_week_0_7' in df.columns:
            wellness_factors.append(df['exercise_days_per_week_0_7'])
        if 'sleep_hours_per_night_avg' in df.columns:
            wellness_factors.append(df['sleep_hours_per_night_avg'])
        if 'motivation_level_1_5' in df.columns:
            wellness_factors.append(df['motivation_level_1_5'])
        if wellness_factors:
            df['wellness_score'] = sum(wellness_factors) / len(wellness_factors)

        # Stress score
        stress_factors = []
        if 'procrastination_level_1_5' in df.columns:
            stress_factors.append(df['procrastination_level_1_5'])
        if 'how_heavy_did_your_academic_workload_feel_this_week' in df.columns:
            stress_factors.append(df['how_heavy_did_your_academic_workload_feel_this_week'])
        if 'deadlines_this_week_0_12' in df.columns:
            stress_factors.append(df['deadlines_this_week_0_12'])
        if stress_factors:
            df['stress_score'] = sum(stress_factors) / len(stress_factors)

        return df

    # --------------- TRAIN PIPELINE -------------
    def train(self):
        df = self.load_data()
        if df is None:
            return False

        df.columns = df.columns.str.strip().str.replace(
            r"[^A-Za-z0-9]+", "_", regex=True).str.lower()

        if 'burnout_mini_scale' not in df.columns:
            st.error("❌ 'burnout_mini_scale' column not found in dataset.")
            return False

        df['burnout_category'] = df['burnout_mini_scale'].apply(self.categorize_burnout)
        df = df.dropna(subset=['burnout_category']).copy()

        df = self.create_interaction_features(df)

        # Balance classes
        df_high = df[df["burnout_category"] == "High"]
        df_moderate = df[df["burnout_category"] == "Moderate"]
        df_low = df[df["burnout_category"] == "Low"]

        dfs_to_concat = []
        if not df_high.empty and not df_moderate.empty and not df_low.empty:
            max_size = max(len(df_high), len(df_moderate), len(df_low))
            df_high_sampled = resample(df_high, replace=True, n_samples=max_size, random_state=42)
            df_moderate_sampled = resample(df_moderate, replace=True, n_samples=max_size, random_state=42)
            df_low_sampled = resample(df_low, replace=True, n_samples=max_size, random_state=42)
            dfs_to_concat = [df_high_sampled, df_moderate_sampled, df_low_sampled]
        else:
            dfs_to_concat = [df]

        df_balanced = pd.concat(dfs_to_concat).sample(frac=1, random_state=42)

        drop_cols = ["burnout_category", "your_anonymous_id_", "timestamp", "required_checkbox", "week_label"]
        burnout_cols = [c for c in df_balanced.columns if 'burnout' in c.lower() and c != 'burnout_category']
        drop_cols.extend(burnout_cols)

        X = df_balanced.drop(columns=[c for c in drop_cols if c in df_balanced.columns], errors="ignore")
        y = df_balanced["burnout_category"]

        if 'attendance_band' in X.columns:
            X['attendance_band'] = X['attendance_band'].map(self.attendance_mapping)
        if 'is_this_your_exam_week_' in X.columns:
            X['is_this_your_exam_week_'] = X['is_this_your_exam_week_'].map(self.exam_week_mapping)

        X = X.apply(pd.to_numeric, errors="coerce")
        self.imputer = SimpleImputer(strategy='median')
        X_imputed = self.imputer.fit_transform(X)
        X_num = pd.DataFrame(X_imputed, columns=X.columns)
        self.feature_names = X_num.columns.tolist()

        self.le_y = LabelEncoder()
        y_encoded = self.le_y.fit_transform(y)

        try:
            X_train_num, X_test_num, y_train, y_test = train_test_split(
                X_num, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
            )
        except ValueError:
             X_train_num, X_test_num, y_train, y_test = train_test_split(
                X_num, y_encoded, test_size=0.2, random_state=42
            )
        self.y_test = y_test

        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train_num)
        X_test_scaled = self.scaler.transform(X_test_num)

        models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=4, min_samples_leaf=2, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
            'SVM': SVC(kernel='rbf', C=1.0, probability=True, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
        }

        results = {}
        for name, model in models.items():
            if name in ['SVM', 'Logistic Regression']:
                X_tr, X_te, use_scaled = X_train_scaled, X_test_scaled, True
            else:
                X_tr, X_te, use_scaled = X_train_num, X_test_num, False

            cv_scores = cross_val_score(model, X_tr, y_train, cv=5, scoring='accuracy')
            model.fit(X_tr, y_train)
            y_pred = model.predict(X_te)
            
            auc = None
            if hasattr(model, "predict_proba"):
                try:
                    y_prob = model.predict_proba(X_te)
                    if len(np.unique(y_test)) > 1:
                        auc = roc_auc_score(y_test, y_prob, multi_class='ovo')
                except: pass

            results[name] = {
                'model': model, 'accuracy': accuracy_score(y_test, y_pred),
                'f1_weighted': f1_score(y_test, y_pred, average="weighted"),
                'f1_macro': f1_score(y_test, y_pred, average="macro"),
                'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
                'auc': auc, 'predictions': y_pred, 'use_scaled': use_scaled
            }

        best_name = max(results.keys(), key=lambda x: results[x]['f1_weighted'])
        self.best_model_name = best_name
        
        if 'Gradient Boosting' in results:
            self.active_model_name = 'Gradient Boosting'
        else:
            self.active_model_name = best_name

        self.results = results
        
        active_entry = results[self.active_model_name]
        if hasattr(active_entry['model'], 'feature_importances_'):
            self.feature_importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': active_entry['model'].feature_importances_
            }).sort_values('importance', ascending=False)
        else:
            self.feature_importance_df = None

        X_target = X_num.copy()
        X_target['target'] = y_encoded
        corr = X_target.corr()['target'].abs().sort_values(ascending=False)
        self.corr_with_target = corr[corr.index != 'target']

        self.is_trained = True
        return True

    # --------------- INPUT PREPROCESSING + PREDICTION ---------------
    def preprocess_input(self, input_features: dict, use_scaled: bool):
        if not self.is_trained: return None
        df_in = pd.DataFrame([input_features])

        if 'attendance_band' in df_in.columns:
            df_in['attendance_band'] = df_in['attendance_band'].map(self.attendance_mapping)
        if 'is_this_your_exam_week_' in df_in.columns:
            df_in['is_this_your_exam_week_'] = df_in['is_this_your_exam_week_'].map(self.exam_week_mapping)

        df_in = df_in.apply(pd.to_numeric, errors="coerce")

        # Feature Engineering (Fixed df -> df_in bug)
        if all(col in df_in.columns for col in ['sleep_hours_per_night_avg', 'average_daily_screen_time_hrs']):
            df_in['sleep_efficiency'] = df_in['sleep_hours_per_night_avg'] / (df_in['average_daily_screen_time_hrs'] + 1)

        if all(col in df_in.columns for col in ['study_hours_per_week', 'how_heavy_did_your_academic_workload_feel_this_week']):
            df_in['study_intensity'] = df_in['study_hours_per_week'] * df_in['how_heavy_did_your_academic_workload_feel_this_week']

        wellness = []
        for c in ['exercise_days_per_week_0_7', 'sleep_hours_per_night_avg', 'motivation_level_1_5']:
            if c in df_in.columns: wellness.append(df_in[c])
        if wellness: df_in['wellness_score'] = sum(wellness) / len(wellness)

        stress = []
        for c in ['procrastination_level_1_5', 'how_heavy_did_your_academic_workload_feel_this_week', 'deadlines_this_week_0_12']:
            if c in df_in.columns: stress.append(df_in[c])
        if stress: df_in['stress_score'] = sum(stress) / len(stress)

        df_in = df_in.reindex(columns=self.feature_names, fill_value=np.nan)
        X_imp = self.imputer.transform(df_in)
        
        return self.scaler.transform(X_imp) if use_scaled else X_imp

    # PREDICT WITH SAFETY OVERRIDES
    def predict(self, input_features: dict):
        if not self.is_trained or self.results is None:
            return None, None, None

        if self.active_model_name not in self.results:
            return None, None, None

        entry = self.results[self.active_model_name]
        model = entry['model']
        use_scaled = entry['use_scaled']

        X_model = self.preprocess_input(input_features, use_scaled)
        if X_model is None:
            return None, None, None

        y_pred_enc = model.predict(X_model)[0]
        probs = model.predict_proba(X_model)[0]

        classes = self.le_y.classes_
        predicted_label = self.le_y.inverse_transform([y_pred_enc])[0]
        prob_dict = {cls: float(p) for cls, p in zip(classes, probs)}

        # 1. Force "Low" if healthy
        is_healthy = (
            input_features['sleep_hours_per_night_avg'] >= 7.0 and
            input_features['how_heavy_did_your_academic_workload_feel_this_week'] <= 3 and
            input_features['procrastination_level_1_5'] <= 3 and
            input_features['motivation_level_1_5'] >= 3
        )
        if is_healthy and predicted_label == "Moderate":
            predicted_label = "Low"
            prob_dict['Low'] = max(prob_dict.get('Low', 0), 0.65)
            prob_dict['Moderate'] = 1.0 - prob_dict['Low']

        # 2. Force "High" if unhealthy
        is_unhealthy = (
            input_features['sleep_hours_per_night_avg'] <= 5.0 and
            input_features['how_heavy_did_your_academic_workload_feel_this_week'] >= 4 and
            input_features['procrastination_level_1_5'] >= 4
        )
        if is_unhealthy and predicted_label == "Moderate":
            predicted_label = "High"
            prob_dict['High'] = max(prob_dict.get('High', 0), 0.65)
            prob_dict['Moderate'] = 1.0 - prob_dict['High']

        return predicted_label, prob_dict, X_model

# -------------------------------------------------------------------
# STREAMLIT HELPERS
# -------------------------------------------------------------------
def create_input_form(predictor: BurnoutModel):
    st.sidebar.header("📊 Student Information")

    model_name = None
    if predictor.is_trained and predictor.results is not None:
        model_names = list(predictor.results.keys())
        default_idx = model_names.index(predictor.active_model_name) if predictor.active_model_name in model_names else 0
        model_name = st.sidebar.selectbox("🤖 Model for Prediction", model_names, index=default_idx)
        predictor.active_model_name = model_name

    with st.sidebar.form("student_form", clear_on_submit=False):
        st.subheader("Academic Metrics")
        sleep_hours = st.slider("😴 Sleep Hours per night", 0.0, 12.0, 7.0, 0.5)
        study_hours = st.slider("📚 Study Hours per week", 0, 80, 20, 1)
        workload = st.slider("📖 Academic Workload Feeling (1-5)", 1, 5, 3)
        procrastination = st.slider("⏰ Procrastination Level (1-5)", 1, 5, 3)

        st.subheader("Lifestyle Metrics")
        attendance = st.selectbox("✅ Attendance Rate", ["Less than 60%", "60–75%", "75–90%", "More than 90%"], index=2)
        late_night_days = st.slider("📱 Late-Night Device Days (0-7)", 0, 7, 3)
        exercise_days = st.slider("💪 Exercise Days per week (0-7)", 0, 7, 3)
        screen_time = st.slider("🖥️ Average Daily Screen Time (hours)", 0.0, 16.0, 6.0, 0.5)
        deadlines = st.slider("📅 Deadlines this Week (0-12)", 0, 12, 3)

        st.subheader("Mental Health Metrics")
        exam_week = st.radio("📝 Is this your Exam Week?", ["No", "Yes"], index=0)
        motivation = st.slider("🚀 Motivation Level (1-5)", 1, 5, 3)

        submitted = st.form_submit_button("🔍 Predict Burnout Level")

    input_features = {
        'sleep_hours_per_night_avg': sleep_hours,
        'study_hours_per_week': study_hours,
        'how_heavy_did_your_academic_workload_feel_this_week': workload,
        'procrastination_level_1_5': procrastination,
        'attendance_band': attendance,
        'late_night_device_days_0_7': late_night_days,
        'exercise_days_per_week_0_7': exercise_days,
        'average_daily_screen_time_hrs': screen_time,
        'deadlines_this_week_0_12': deadlines,
        'is_this_your_exam_week_': exam_week,
        'motivation_level_1_5': motivation
    }
    return submitted, input_features

def display_prediction(predicted_label, prob_dict, input_features, model_name):
    burnout_colors = {"Low": "low-burnout", "Moderate": "moderate-burnout", "High": "high-burnout"}
    css_class = burnout_colors.get(predicted_label, "moderate-burnout")
    confidence = prob_dict.get(predicted_label, 0.0)

    st.markdown(f"""
    <div class="prediction-box {css_class}">
        <h2>🎯 Prediction Result: {predicted_label} Burnout</h2>
        <h3>Confidence: {confidence:.1%}</h3>
        <p class="small-text">Model used: <b>{model_name}</b></p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📊 Burnout Probability Distribution")
    labels = list(prob_dict.keys())
    values = list(prob_dict.values())
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ['#28a745', '#ffc107', '#dc3545']
    ax.bar(labels, values, color=colors[:len(labels)])
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.1%}", ha='center', fontweight='bold')
    st.pyplot(fig)

    st.subheader("💡 Recommendations")
    if predicted_label == "Low":
        st.success("**🎉 You're managing well!**\n- Keep maintaining healthy sleep and study habits\n- Continue regular exercise")
    elif predicted_label == "Moderate":
        st.warning("**⚠️ Moderate Burnout Risk**\n- Try reducing late-night screen usage\n- Break large tasks into smaller chunks")
    else:
        st.error("**🚨 High Burnout Risk**\n- Prioritize 7–9 hours of sleep\n- Reduce workload and say no when needed\n- Reach out to mentors")

    with st.expander("📋 See Input Summary"):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"- Sleep: {input_features['sleep_hours_per_night_avg']} hrs")
            st.write(f"- Study: {input_features['study_hours_per_week']} hrs")
            st.write(f"- Workload: {input_features['how_heavy_did_your_academic_workload_feel_this_week']}/5")
        with col2:
            st.write(f"- Screen time: {input_features['average_daily_screen_time_hrs']} hrs")
            st.write(f"- Motivation: {input_features['motivation_level_1_5']}/5")

def show_insights(predictor: BurnoutModel):
    if not predictor.is_trained or not predictor.results:
        st.warning("Train the models first to see insights.")
        return

    st.subheader(f"🏆 Best Model: {predictor.best_model_name}")
    
    model_names = list(predictor.results.keys())
    accuracies = [predictor.results[m]['accuracy'] for m in model_names]
    f1_scores = [predictor.results[m]['f1_weighted'] for m in model_names]
    
    summary_df = pd.DataFrame({"Model": model_names, "Accuracy": accuracies, "F1 Score": f1_scores}).set_index("Model")
    st.dataframe(summary_df.style.format("{:.4f}"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(model_names, accuracies, color='#4ECDC4')
    axes[0].set_title("Accuracy by Model")
    axes[1].bar(model_names, f1_scores, color='#FF6B6B')
    axes[1].set_title("F1 Score by Model")
    st.pyplot(fig)

    # Detailed metrics
    st.markdown("---")
    st.subheader("🔎 Detailed Metrics & Features")
    
    # Feature importance based on active model
    if predictor.feature_importance_df is not None:
        st.markdown("#### Top 10 Most Important Features (Active Model)")
        top_feats = predictor.feature_importance_df.head(10)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top_feats['feature'], top_feats['importance'])
        ax.invert_yaxis()
        ax.set_xlabel("Importance")
        st.pyplot(fig)

    # Correlation
    if predictor.corr_with_target is not None:
        st.markdown("#### Features Most Correlated with Burnout")
        top_corr = predictor.corr_with_target.head(10)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top_corr.index, top_corr.values)
        ax.invert_yaxis()
        ax.set_xlabel("Correlation (abs)")
        st.pyplot(fig)

def main():
    if 'predictor' not in st.session_state:
        st.session_state.predictor = BurnoutModel()
    predictor = st.session_state.predictor

    st.markdown('<h1 class="main-header">🎓 Student Burnout Prediction System</h1>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("🤖 Model Setup")
        if st.button("🚀 Train / Retrain Models", use_container_width=True):
            with st.spinner("Training models..."):
                if predictor.train():
                    st.success(f"✅ Models trained! Best: {predictor.best_model_name}")
                else:
                    st.error("Model training failed.")

    tab1, tab2, tab3 = st.tabs(["🔮 Predict Burnout", "📈 Model Insights", "ℹ️ About"])

    with tab1:
        st.header("Custom Burnout Prediction")
        if not predictor.is_trained:
            st.warning("Train the models first using the button in the sidebar.")
        else:
            submitted, input_features = create_input_form(predictor)
            if submitted:
                label, prob_dict, _ = predictor.predict(input_features)
                if label:
                    display_prediction(label, prob_dict, input_features, predictor.active_model_name)

    with tab2:
        st.header("Model Insights")
        show_insights(predictor)

    with tab3:
        st.header("About")
        st.markdown("This system uses Machine Learning to predict student burnout risk based on lifestyle and academic factors.")

if __name__ == "__main__":
    main()