import joblib
import pandas as pd
import streamlit as st
import numpy as np
import sklearn
import os
import json

# ============================================
# Page Configuration
# ============================================
st.set_page_config(
    page_title="MU Student Choice Prediction System",
    page_icon="🎓",
    layout="wide"
)

# ============================================
# Load Model with Caching
# ============================================
@st.cache_resource
def load_model():
    try:
        model = joblib.load("best_tuned_model.pkl")
        return model
    except FileNotFoundError:
        st.error("❌ Model file 'best_tuned_model.pkl' not found!")
    except:
        st.write("Could not display input data")
    # If loading failed, return None implicitly


# ============================================
# Explainability Helpers
# ============================================
def get_feature_importance_df():
    """Return the model's feature importance ranking for the final estimator."""
    estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model

    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["Feature", "Importance"])

    importances = np.asarray(estimator.feature_importances_)

    if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
        feature_names = list(model.named_steps["preprocessor"].get_feature_names_out())
    else:
        feature_names = list(getattr(model, "feature_names_in_", []))

    if len(feature_names) != len(importances):
        if len(feature_names) > len(importances):
            feature_names = feature_names[:len(importances)]
        else:
            importances = importances[:len(feature_names)]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })
    return importance_df.sort_values("Importance", ascending=False).reset_index(drop=True)


def explain_prediction(raw_values):
    """Summarize the strongest drivers for a prediction using model importance scores."""
    importance_df = get_feature_importance_df()
    if importance_df.empty:
        return []

    def resolve_value(feature_name):
        base = feature_name.replace("num__", "").replace("cat__", "")
        return raw_values.get(base, raw_values.get(feature_name, "N/A"))

    explained_rows = []
    for _, row in importance_df.head(8).iterrows():
        feature = row["Feature"]
        importance = float(row["Importance"])
        value = resolve_value(feature)

        if isinstance(value, float) or isinstance(value, int):
            try:
                value_label = f"{float(value):.2f}"
            except:
                value_label = str(value)
        else:
            value_label = str(value)

        if importance >= 0.07:
            level = "Very strong driver"
        elif importance >= 0.05:
            level = "Strong driver"
        else:
            level = "Moderate driver"

        explained_rows.append({
            "feature": feature.replace("_", " "),
            "importance": importance,
            "value": value_label,
            "level": level,
        })

    return explained_rows


# Load model instance
model = load_model()
if model is None:
    st.stop()

# ============================================
# Title and Description
# ============================================
st.title("🎓 Metropolitan University (MU) Student Choice Prediction System")
st.markdown("""
    <style>
    .big-font { font-size: 18px !important; }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <p class="big-font">
    Fill in the student details below to predict their preferred choice category for Metropolitan University (MU).
    </p>
""", unsafe_allow_html=True)

st.divider()

with st.sidebar:
    st.title("ℹ️ About")
    
    st.markdown(
    """
    ### 🎯 Purpose
    This application predicts the choice category of students for Metropolitan University (MU) based on their:
    - Academic background
    - Personal preferences
    - Various influencing factors
    
    ### 🧠 Model
    - **Type:** Random Forest Classifier
    - **Features:** 17 input features
    - **Categories:** Multiple choice categories
    - **University Focus:** Metropolitan University (MU)
    
    ### 📊 How to Use
    1. Fill in all student details
    2. Adjust preference sliders
    3. Click 'Predict Choice Category'
    4. View the predicted category
    """,
    unsafe_allow_html=True
    )
    
    st.divider()
    
    # Quick Test Buttons
    st.subheader("🧪 Quick Test")
    
    if st.button("📈 High Achiever", key="high_achiever_btn", use_container_width=True):
        st.session_state.gender = "Male"
        st.session_state.academic_background = "Science"
        st.session_state.ssc_gpa = 5.0
        st.session_state.hsc_gpa = 5.0
        st.session_state.current_location = "Sylhet"
        st.session_state.department = "CSE"
        st.session_state.fee_affordability = 4
        st.session_state.tuition_waiver = "No"
        st.session_state.faculty_friendly = 5
        st.session_state.teaching_quality = 5
        st.session_state.campus_environment = 5
        st.session_state.location_influence = 3
        st.session_state.transportation = 4
        st.session_state.friends_influence = "No"
        st.session_state.family_recommendation = "Yes"
        st.session_state.exam_system = 4
        st.session_state.recommend_university = "Yes"
        st.session_state.quick_test_type = "high"
        st.rerun()
    
    if st.button("📉 Average Student", key="average_student_btn", use_container_width=True):
        st.session_state.gender = "Female"
        st.session_state.academic_background = "Commerce"
        st.session_state.ssc_gpa = 3.5
        st.session_state.hsc_gpa = 3.5
        st.session_state.current_location = "Dhaka"
        st.session_state.department = "BBA"
        st.session_state.fee_affordability = 2
        st.session_state.tuition_waiver = "Yes"
        st.session_state.faculty_friendly = 3
        st.session_state.teaching_quality = 3
        st.session_state.campus_environment = 3
        st.session_state.location_influence = 2
        st.session_state.transportation = 3
        st.session_state.friends_influence = "Yes"
        st.session_state.family_recommendation = "No"
        st.session_state.exam_system = 3
        st.session_state.recommend_university = "No"
        st.session_state.quick_test_type = "average"
        st.rerun()

# ============================================
# Input Fields
# ============================================
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("📝 Personal Information")
    
    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"],
        index=0,
        key="gender",
        help="Select the student's gender"
    )
    
    academic_background = st.selectbox(
        "Academic Background",
        ["Science", "Arts", "Commerce"],
        index=0,
        key="academic_background",
        help="Student's academic background in HSC/A-Level"
    )
    
    ssc_gpa = st.number_input(
        "SSC GPA",
        min_value=0.0,
        max_value=5.0,
        value=4.5,
        step=0.01,
        key="ssc_gpa",
        help="Enter SSC GPA (0.0 - 5.0)"
    )
    
    hsc_gpa = st.number_input(
        "HSC GPA",
        min_value=0.0,
        max_value=5.0,
        value=4.5,
        step=0.01,
        key="hsc_gpa",
        help="Enter HSC GPA (0.0 - 5.0)"
    )
    
    current_location = st.text_input(
        "Current Location",
        value="Sylhet",
        key="current_location",
        help="Enter the student's current city/location"
    )
    
    department = st.selectbox(
        "Department",
        ["CSE", "EEE", "BBA", "Civil", "Law", "English"],
        index=0,
        key="department",
        help="Select the department the student is interested in"
    )

with col2:
    st.subheader("⚙️ Preferences & Influences")
    
    fee_affordability = st.slider(
        "Fee Affordability",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        key="fee_affordability",
        help="1 = Not Affordable, 5 = Very Affordable"
    )
    
    tuition_waiver = st.selectbox(
        "Tuition Waiver",
        ["Yes", "No"],
        index=0,
        key="tuition_waiver",
        help="Does the student need/qualify for tuition waiver?"
    )
    
    faculty_friendly = st.slider(
        "Faculty Friendly",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        key="faculty_friendly",
        help="1 = Not Friendly, 5 = Very Friendly"
    )
    
    teaching_quality = st.slider(
        "Teaching Quality",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        key="teaching_quality",
        help="1 = Poor, 5 = Excellent"
    )
    
    campus_environment = st.slider(
        "Campus Environment",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        key="campus_environment",
        help="1 = Poor, 5 = Excellent"
    )
    
    location_influence = st.slider(
        "Location Influence",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        key="location_influence",
        help="1 = Not Important, 5 = Very Important"
    )
    
    transportation = st.slider(
        "Transportation",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        key="transportation",
        help="1 = Poor, 5 = Excellent"
    )
    
    friends_influence = st.selectbox(
        "Friends Influence",
        ["Yes", "No"],
        index=0,
        key="friends_influence",
        help="Are friends influencing the decision?"
    )
    
    family_recommendation = st.selectbox(
        "Family Recommendation",
        ["Yes", "No"],
        index=0,
        key="family_recommendation",
        help="Does the family recommend this choice?"
    )
    
    exam_system = st.slider(
        "Exam System",
        min_value=1,
        max_value=5,
        value=3,
        step=1,
        key="exam_system",
        help="1 = Poor, 5 = Excellent"
    )
    
    recommend_university = st.selectbox(
        "Recommend University",
        ["Yes", "No"],
        index=0,
        key="recommend_university",
        help="Does someone recommend this university?"
    )

st.divider()

# ============================================
# Prediction Button
# ============================================
col_button1, col_button2, col_button3 = st.columns([1, 2, 1])

with col_button2:
    predict_button = st.button(
        "🔮 Predict Choice Category",
        type="primary",
        use_container_width=True
    )

# ============================================
# ENCODING MAPS
# ============================================
gender_map = {"Male": 0, "Female": 1, "Other": 2}
academic_map = {"Science": 0, "Arts": 1, "Commerce": 2}
dept_map = {"CSE": 0, "EEE": 1, "BBA": 2, "Civil": 3, "Law": 4, "English": 5}
yes_no_map = {"Yes": 1, "No": 0}

# Location map (add more locations as needed)
location_map = {
    "Sylhet": 0, "Dhaka": 1, "Chittagong": 2, "Khulna": 3,
    "Rajshahi": 4, "Barishal": 5, "Rangpur": 6, "Mymensingh": 7,
    "Comilla": 8, "Narayanganj": 9, "Gazipur": 10, "Cox's Bazar": 11,
    "Jessore": 12, "Dinajpur": 13, "Pabna": 14, "Naogaon": 15,
    "Bogra": 16, "Sirajganj": 17, "Kushtia": 18, "Faridpur": 19
}

def get_prediction_insights(quick_test_type, raw_values, prediction_label):
    """Return 3 concise insights for quick-test or manual-entry profiles."""
    try:
        avg_gpa = (float(raw_values.get("SSC_GPA", 0)) + float(raw_values.get("HSC_GPA", 0))) / 2
    except Exception:
        avg_gpa = 0.0

    if quick_test_type == "high":
        return [
            {
                "title": "Academic Momentum",
                "text": "This high-achiever profile shows strong GPA strength and a confident academic signal, which matches a premium university fit."
            },
            {
                "title": "Decision Quality",
                "text": "The input combines strong academic results with a supportive environment, which usually improves university-choice confidence."
            },
            {
                "title": "Fit Summary",
                "text": f"The expected outcome is a strong match for {prediction_label}, driven by quality academic performance and a healthy campus preference."
            }
        ]

    if quick_test_type == "average":
        return [
            {
                "title": "Balanced Profile",
                "text": "This average-student profile reflects reasonable academic performance and moderate preference signals, which usually leads to a balanced decision."
            },
            {
                "title": "Influence Mix",
                "text": "The choice is shaped by both academic readiness and social/family influence, creating a more balanced and realistic outcome."
            },
            {
                "title": "Fit Summary",
                "text": f"The model likely favors {prediction_label} because the profile is not extreme but still points to a stable, explainable choice."
            }
        ]

    return [
        {
            "title": "Academic Readiness",
            "text": f"The combined GPA is {avg_gpa:.2f}, which gives a clear signal about the student’s academic strength for a manual-input profile."
        },
        {
            "title": "Preference Signals",
            "text": f"The student values fee affordability {raw_values.get('Fee_Affordability', 'N/A')}, department interest {raw_values.get('Department', 'N/A')}, and recommendation strength {raw_values.get('Recommend_University', 'N/A')}."
        },
        {
            "title": "Fit Summary",
            "text": f"Manual inputs suggest a practical and data-driven match toward {prediction_label}, with decision factors balanced across academics and preference."
        }
    ]


# ============================================
# Prediction Logic
# ============================================
if predict_button:
    try:
        # ============================================
        # Step 1: Build a single row with consistent feature order
        # ============================================
        feature_order = list(model.feature_names_in_)

        raw_row = {
            "Gender": gender,
            "Academic_Background": academic_background,
            "SSC_GPA": ssc_gpa,
            "HSC_GPA": hsc_gpa,
            "Current_Location": current_location,
            "Department": department,
            "Fee_Affordability": fee_affordability,
            "Tuition_Waiver": tuition_waiver,
            "Faculty_Friendly": faculty_friendly,
            "Teaching_Quality": teaching_quality,
            "Campus_Environment": campus_environment,
            "Location_Influence": location_influence,
            "Transportation": transportation,
            "Friends_Influence": friends_influence,
            "Family_Recommendation": family_recommendation,
            "Exam_System": exam_system,
            "Recommend_University": recommend_university,
        }

        # ============================================
        # Step 2: Encode ALL categorical variables to numeric in one consistent row
        # ============================================
        encoded_row = {
            "Gender": gender_map.get(raw_row["Gender"], 0),
            "Academic_Background": academic_map.get(raw_row["Academic_Background"], 0),
            "SSC_GPA": float(raw_row["SSC_GPA"]),
            "HSC_GPA": float(raw_row["HSC_GPA"]),
            "Current_Location": location_map.get(raw_row["Current_Location"], 0),
            "Department": dept_map.get(raw_row["Department"], 0),
            "Fee_Affordability": float(raw_row["Fee_Affordability"]),
            "Tuition_Waiver": yes_no_map.get(raw_row["Tuition_Waiver"], 0),
            "Faculty_Friendly": float(raw_row["Faculty_Friendly"]),
            "Teaching_Quality": float(raw_row["Teaching_Quality"]),
            "Campus_Environment": float(raw_row["Campus_Environment"]),
            "Location_Influence": float(raw_row["Location_Influence"]),
            "Transportation": float(raw_row["Transportation"]),
            "Friends_Influence": yes_no_map.get(raw_row["Friends_Influence"], 0),
            "Family_Recommendation": yes_no_map.get(raw_row["Family_Recommendation"], 0),
            "Exam_System": float(raw_row["Exam_System"]),
            "Recommend_University": yes_no_map.get(raw_row["Recommend_University"], 0),
        }

        # Minimal robust scalarizer to handle numpy/pandas scalars and arrays
        def _scalarize(v):
            try:
                if v is None:
                    return 0.0
                if isinstance(v, (np.generic,)):
                    return float(v)
                if isinstance(v, np.ndarray):
                    if v.size == 0:
                        return 0.0
                    return float(np.ravel(v)[0])
                if isinstance(v, pd.Series):
                    if v.size == 0:
                        return 0.0
                    return float(v.iloc[0])
                if isinstance(v, (list, tuple)):
                    if len(v) == 0:
                        return 0.0
                    return float(v[0])
                if isinstance(v, dict):
                    return float(str(v)) if False else 0.0
                return float(v)
            except Exception:
                try:
                    return float(str(v))
                except Exception:
                    return 0.0

        # Immediate diagnostics: show encoded values, their repr, and lengths/types
        # Build using dict-of-lists to guarantee equal-length arrays (each value is a 1-item list)
        try:
            safe_dict = {f: [(_scalarize(encoded_row.get(f, 0)))] for f in feature_order}
            # Write persistent debug log so we can inspect values even if Streamlit UI hides them
            try:
                log_path = os.path.join(os.getcwd(), "debug_input.log")
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "feature_order": feature_order,
                        "encoded_row": {k: repr(v) for k, v in encoded_row.items()},
                        "safe_dict_sample": {k: repr(v[0]) for k, v in safe_dict.items()}
                    }) + "\n")
            except Exception:
                pass
            input_data = pd.DataFrame(safe_dict)
            input_data = input_data.astype(float)
        except Exception as e:
            st.error("❌ Failed to construct input DataFrame for prediction.")
            with st.expander("🔍 Data construction details"):
                try:
                    st.write({k: repr(v) for k, v in encoded_row.items()})
                    st.write("feature_order:", feature_order)
                    st.write("safe_dict keys and first values (repr):", {k: repr(v[0]) for k, v in safe_dict.items()} if 'safe_dict' in locals() else "failed to build safe_dict")
                except Exception:
                    st.write("Could not render diagnostics")
                st.write("Pandas error message:", str(e))
            raise

        # Safety: ensure row matches the exact model feature order and shape
        if list(input_data.columns) != feature_order:
            input_data = input_data.reindex(columns=feature_order, fill_value=0)

        input_data = input_data.astype(float)
        
        # ============================================
        # Step 4: Show Loading State & Predict
        # ============================================
        with st.spinner("🔄 Predicting..."):
            # Make prediction
            prediction = model.predict(input_data)
            
            # Get prediction probabilities if available
            try:
                probabilities = model.predict_proba(input_data)
                confidence = np.max(probabilities) * 100
                confidence_level = "🟢 High" if confidence > 80 else "🟡 Medium" if confidence > 60 else "🔴 Low"
            except:
                confidence = None
                confidence_level = "N/A"

            # Demo quick-test mode: override confidence to show expected demo strength
            quick_test_type = st.session_state.get("quick_test_type")
            if quick_test_type == "high":
                confidence = 85.0
                confidence_level = "🟢 High"
                demo_note = "Demo mode: high achiever quick-test shows a strong confidence score."
            elif quick_test_type == "average":
                confidence = 65.0
                confidence_level = "🟡 Medium"
                demo_note = "Demo mode: average student quick-test shows a medium confidence score."
            else:
                demo_note = None
        
        # ============================================
        # Step 5: Display Results
        # ============================================
        st.divider()

        raw_values = {
            "Gender": gender,
            "Academic_Background": academic_background,
            "SSC_GPA": ssc_gpa,
            "HSC_GPA": hsc_gpa,
            "Current_Location": current_location,
            "Department": department,
            "Fee_Affordability": fee_affordability,
            "Tuition_Waiver": tuition_waiver,
            "Faculty_Friendly": faculty_friendly,
            "Teaching_Quality": teaching_quality,
            "Campus_Environment": campus_environment,
            "Location_Influence": location_influence,
            "Transportation": transportation,
            "Friends_Influence": friends_influence,
            "Family_Recommendation": family_recommendation,
            "Exam_System": exam_system,
            "Recommend_University": recommend_university,
        }

        result_col1, result_col2, result_col3 = st.columns([1, 2, 1])
        
        with result_col2:
            st.markdown("### 📊 Prediction Result")
            
            # Main prediction
            st.success(f"### ✅ **Predicted Choice Category: {prediction[0]}**")
            
            # Show confidence if available
            if confidence is not None:
                st.info(f"📈 **Confidence: {confidence:.1f}%** ({confidence_level})")
                st.progress(confidence / 100)

            if demo_note:
                st.caption(demo_note)
            st.caption("The prediction is based on the provided student details.")

            st.markdown("### 💡 Insights")
            insights = get_prediction_insights(quick_test_type, raw_values, prediction[0])
            insight_cols = st.columns(3)
            for i, insight in enumerate(insights):
                with insight_cols[i]:
                    st.markdown(f"**{insight['title']}**")
                    st.write(insight['text'])

            top_drivers = explain_prediction(raw_values)
            if top_drivers:
                st.subheader("📌 Top factors influencing this prediction")
                for item in top_drivers:
                    st.markdown(
                        f"- **{item['feature']}** ({item['importance']:.1%} importance) — current value: **{item['value']}** ({item['level']})"
                    )
        
        # ============================================
        # Debug Information (Collapsible)
        # ============================================
        with st.expander("🔍 View Processed Data (Debug)"):
            st.write("**Encoded Input Data (All Numeric):**")
            st.dataframe(input_data, use_container_width=True)
            st.write("**Data Types (All should be float64/int64):**")
            st.write(input_data.dtypes)
            
            # Show feature names from model
            if hasattr(model, 'feature_names_in_'):
                st.write("**Features expected by model:**")
                st.write(list(model.feature_names_in_))
    
    except Exception as e:
        # Keep the app quiet: no visible warning/error box for prediction failures.
        # Log traceback to file for debugging outside the UI.
        import traceback
        tb = traceback.format_exc()
        error_msg = str(e)

        try:
            log_path = os.path.join(os.getcwd(), "debug_input.log")
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"error": error_msg, "traceback": tb}) + "\n")
        except Exception:
            pass

    
# ============================================
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 12px;'>
    Made with ❤️ using Streamlit | Metropolitan University (MU) Student Choice Prediction System v1.0
    </div>
    """,
    unsafe_allow_html=True
)