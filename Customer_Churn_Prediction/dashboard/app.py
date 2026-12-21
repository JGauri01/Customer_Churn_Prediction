
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ChurnInsight",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==================================================
# 2. LOAD MODEL AND DATA
# ==================================================

path = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_model():

    model = joblib.load(
        path / "models/customer_churn_model.pkl"
    )

    threshold = joblib.load(
        path / "models/threshold.pkl"
    )

    return model, threshold


@st.cache_data
def load_data():

    df = pd.read_csv(
        path / "dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    return df


try:

    model, threshold = load_model()
    df = load_data()

except Exception as error:

    st.error("Unable to load the model or dataset.")
    st.write("Please check the models and dataset folders.")

    with st.expander("Technical error details"):
        st.write(str(error))

    st.stop()


clean_df = df.dropna().copy()

feature_columns = clean_df.drop(
    ["customerID", "Churn"], axis=1
).columns.tolist()

# ==================================================
# 3. CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>
.stApp { background: #f0fdfa; color: #134e4a; }
.block-container { padding-top: 3rem; padding-bottom: 2rem; }
.brand { background: linear-gradient(110deg,#123f40,#0f766e);
    border-radius: 16px; padding: 26px 32px; margin-bottom: 12px; }
.brand-name { color: white !important; font-size: 42px;
    font-weight: 800; line-height: 1.15; }
.brand-subtitle { color: #ccfbf1 !important; font-size: 19px; margin-top: 8px; }
.brand-note { color: #ffffff !important; font-size: 15px; margin-top: 12px; }
[data-testid="stMetric"] { background: white; padding: 20px;
    border-radius: 12px; border: 1px solid #cce5e2; }
[data-testid="stExpander"] { background: white; border-radius: 10px; }
.stButton button, .stFormSubmitButton button, .stDownloadButton button {
    min-height: 48px; border-radius: 10px; font-weight: 600; }
/* Navigation buttons only */
[class*="st-key-nav_"] button { min-height: 76px; width: 100%;
    border-radius: 12px; padding: 12px; }
[class*="st-key-nav_"] button p { font-size: 18px; font-weight: 700; }
[class*="st-key-nav_"] button[kind="secondary"] {
    background: white; color: #134e4a; border: 1px solid #8bbdb7; }
[class*="st-key-nav_"] button[kind="primary"] {
    background: #0f766e; color: white; border: 1px solid #0f766e; }
[class*="st-key-nav_"] button:hover { border: 2px solid #0f766e;
    box-shadow: 0 3px 10px #134e4a22; }
</style>
""", unsafe_allow_html=True)

# ==================================================
# 4. REUSABLE FUNCTIONS
# ==================================================

# Identify customer risk

def get_risk(score):

    if score < threshold / 2:
        return "Low Risk"

    elif score < threshold:
        return "Medium Risk"

    else:
        return "High Risk"


# Generate retention recommendations

def get_recommendations(customer, risk):

    actions = []

    if risk == "High Risk":

        actions.append(
            "Contact the customer soon and understand "
            "their concerns."
        )

    elif risk == "Medium Risk":

        actions.append(
            "Monitor customer satisfaction and "
            "offer assistance."
        )

    if customer["Contract"] == "Month-to-month":

        actions.append(
            "Discuss the benefits of longer-term plans."
        )

    if customer["tenure"] < 12:

        actions.append(
            "Provide additional onboarding and support."
        )

    if customer["MonthlyCharges"] > 80:

        actions.append(
            "Review whether a more affordable plan "
            "would suit the customer."
        )

    if customer["TechSupport"] == "No":

        actions.append(
            "Offer technical support assistance."
        )

    if customer["OnlineSecurity"] == "No":

        actions.append(
            "Explain available online security benefits."
        )

    if not actions:

        actions.append(
            "Maintain service quality and customer "
            "satisfaction."
        )

    return actions


# Draw circular risk indicator

def risk_chart(score, risk):

    colors = {
        "Low Risk": "#16a34a",
        "Medium Risk": "#f59e0b",
        "High Risk": "#dc2626"
    }

    fig, ax = plt.subplots(figsize=(4, 3))

    fig.patch.set_facecolor("#f0fdfa")

    ax.pie(
        [score * 100, 100 - score * 100],
        colors=[colors[risk], "#dce7e7"],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.20}
    )

    ax.text(
        0, 0.1,
        f"{score * 100:.1f}%",
        ha="center",
        fontsize=26,
        fontweight="bold",
        color="#134e4a"
    )

    ax.text(
        0, -0.2,
        "Risk Score",
        ha="center",
        fontsize=11
    )

    st.pyplot(fig)
    plt.close(fig)


# Create customer portfolio report

def create_report(_model, threshold, data):

    report = data.copy()

    features = report.drop(
        ["customerID", "Churn"], axis=1
    )

    report["Risk_Score"] = (
        _model.predict_proba(features)[:, 1]
    )

    def classify(score):

        if score < threshold / 2:
            return "Low Risk"

        elif score < threshold:
            return "Medium Risk"

        else:
            return "High Risk"

    report["Risk_Category"] = (
        report["Risk_Score"].apply(classify)
    )

    report["Recommended_Actions"] = report.apply(
        lambda row: "; ".join(
            get_recommendations(
                row, row["Risk_Category"]
            )
        ),
        axis=1
    )

    report["Risk_Score_Percent"] = (
        report["Risk_Score"] * 100
    ).round(2)

    return report

# ==================================================
# 5. HEADER AND TOP NAVIGATION
# ==================================================

# Compact branded header (no indented HTML blocks)
st.markdown(
    '<div class="brand">'
    '<div class="brand-name">ChurnInsight</div>'
    '<div class="brand-subtitle">Customer Retention Intelligence System</div>'
    '<div class="brand-note">Identify risks. Understand customers. Improve retention.</div>'
    '</div>',
    unsafe_allow_html=True
)

st.caption("WORKSPACE  /  Choose a page below")

# Store selected page

if "current_page" not in st.session_state:

    st.session_state.current_page = "Home"


# Navigation options

menu = {
    "🏠 Home": "Home",
    "👤 Risk Check": "Customer Risk Check",
    "📊 Customer Overview": "Customer Overview",
    "📄 Reports": "Reports",
    "ℹ️ About the Model": "About the Model"
}


# Create five equal navigation buttons

columns = st.columns(5)

for column, (label, destination) in zip(
    columns, menu.items()
):

    with column:

        selected = (
            st.session_state.current_page == destination
        )

        if st.button(
            label,
            key="nav_" + destination.replace(" ", "_"),
            use_container_width=True,
            type="primary" if selected else "secondary"
        ):

            st.session_state.current_page = destination

            st.rerun()


page = st.session_state.current_page

st.divider()
# ==================================================
# 6. HOME PAGE
# ==================================================

if page == "Home":

    st.title("Welcome to ChurnInsight")

    st.write("Your customer retention workspace. Review customer trends and take informed action.")

    total = len(df)

    retained = (df["Churn"] == "No").sum()

    lost = (df["Churn"] == "Yes").sum()

    loss_rate = lost / total * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")

    c2.metric("Customers Retained", f"{retained:,}")

    c3.metric("Customers Lost", f"{lost:,}")

    c4.metric("Customer Loss Rate", f"{loss_rate:.2f}%")

    st.caption("Historical statistics from the IBM dataset.")

    st.divider()

    st.subheader("How to use this application")

    a, b, c = st.columns(3)

    with a:

        st.markdown("### 01. Select Customer")

        st.write(
            "Enter customer details or select an "
            "existing customer from the dataset."
        )

    with b:

        st.markdown("### 02. Check Risk")

        st.write(
            "Identify whether the customer has low, "
            "medium or high risk of leaving."
        )

    with c:

        st.markdown("### 03. Take Action")

        st.write(
            "Follow the suggested actions to improve "
            "customer satisfaction."
        )

    st.divider()

    if st.button("Get Started — Check Customer Risk", type="primary", use_container_width=True):
        st.session_state.current_page = "Customer Risk Check"
        st.rerun()

# ==================================================
# 7. CUSTOMER RISK CHECK
# ==================================================

elif page == "Customer Risk Check":

    st.title("Customer Risk Check")
    st.caption("Choose a customer, check their risk, then review the suggested actions.")

    st.write(
        "Find out whether a customer may discontinue "
        "their subscription."
    )

    method = st.radio(
        "How would you like to select a customer?",
        [
            "Enter details manually",
            "Search existing customer",
            "Try a sample customer"
        ]
    )

    customer = None
    submitted = False
    customer_id = "Manual Entry"

    # ----------------------------------------------
    # EXISTING CUSTOMER
    # ----------------------------------------------

    if method == "Search existing customer":

        customer_id = st.selectbox(
            "Search or select Customer ID",
            clean_df.loc[clean_df["Churn"] == "No", "customerID"].tolist()
        )

        customer = clean_df[
            clean_df["customerID"] == customer_id
        ][feature_columns].iloc[0].to_dict()

        st.caption("Historical dataset customers recorded as retained; not live accounts.")
        st.write("Customer account summary")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Months with Company",
            customer["tenure"]
        )

        c2.metric(
            "Monthly Bill",
            f"${customer['MonthlyCharges']:.2f}"
        )

        c3.metric(
            "Contract",
            customer["Contract"]
        )

        submitted = st.button("Check Customer Risk")

    # ----------------------------------------------
    # SAMPLE CUSTOMER
    # ----------------------------------------------

    elif method == "Try a sample customer":

        customer_id = "Sample Customer"

        customer = {

            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 3,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 95.0,
            "TotalCharges": 285.0

        }

        st.info(
            "A sample customer with a monthly "
            "subscription and limited support services."
        )

        submitted = st.button("Analyze Sample Customer")

    # ----------------------------------------------
    # MANUAL CUSTOMER ENTRY
    # ----------------------------------------------

    else:

        with st.form("customer_form"):

            with st.expander(
                "1. Personal Information",
                expanded=True
            ):

                a, b = st.columns(2)

                gender = a.selectbox(
                    "Gender", ["Female", "Male"]
                )

                senior = b.selectbox(
                    "Is the customer a senior citizen?",
                    ["No", "Yes"]
                )

                partner = a.selectbox(
                    "Has a partner?", ["No", "Yes"]
                )

                dependents = b.selectbox(
                    "Has dependents?", ["No", "Yes"]
                )

            with st.expander("2. Account Information"):

                a, b = st.columns(2)

                tenure = a.number_input(
                    "Months with the company",
                    1, 72, 12,
                    help="Number of months the customer "
                         "has used the service."
                )

                contract = b.selectbox(
                    "Subscription contract",
                    [
                        "Month-to-month",
                        "One year",
                        "Two year"
                    ]
                )

                phone = a.selectbox(
                    "Uses phone service?",
                    ["Yes", "No"]
                )

                lines = b.selectbox(
                    "Uses multiple phone lines?",
                    ["No", "Yes"]
                )

                internet = a.selectbox(
                    "Internet connection",
                    ["DSL", "Fiber optic", "No"]
                )

            with st.expander("3. Additional Services"):

                a, b = st.columns(2)

                security = a.selectbox(
                    "Online security", ["No", "Yes"]
                )

                backup = b.selectbox(
                    "Online backup", ["No", "Yes"]
                )

                protection = a.selectbox(
                    "Device protection", ["No", "Yes"]
                )

                support = b.selectbox(
                    "Technical support", ["No", "Yes"]
                )

                tv = a.selectbox(
                    "Streaming TV", ["No", "Yes"]
                )

                movies = b.selectbox(
                    "Streaming movies", ["No", "Yes"]
                )

            with st.expander("4. Billing Information"):

                a, b = st.columns(2)

                paperless = a.selectbox(
                    "Paperless billing",
                    ["Yes", "No"]
                )

                payment = b.selectbox(
                    "Payment method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )

                monthly = a.number_input(
                    "Monthly bill ($)",
                    0.0, 150.0, 70.0
                )

                total = b.number_input(
                    "Total amount paid so far ($)",
                    0.0, 10000.0, 840.0,
                    help="Total amount paid during "
                         "the customer's subscription."
                )

            submitted = st.form_submit_button(
                "Check Customer Risk"
            )

        # Correct incompatible service selections

        if phone == "No":

            lines = "No phone service"

        if internet == "No":

            security = "No internet service"
            backup = "No internet service"
            protection = "No internet service"
            support = "No internet service"
            tv = "No internet service"
            movies = "No internet service"

        customer = {

            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total

        }

    # ----------------------------------------------
    # PREDICTION
    # ----------------------------------------------

    if submitted:

        st.session_state.pop("assessment", None)

        if customer["MonthlyCharges"] <= 0:

            st.error("Please enter a valid monthly bill.")

        elif customer["TotalCharges"] <= 0:

            st.error("Please enter a valid total amount.")

        else:

            customer_data = pd.DataFrame([customer])

            customer_data = customer_data[feature_columns]

            score = model.predict_proba(
                customer_data
            )[0][1]

            risk = get_risk(score)

            actions = get_recommendations(
                customer, risk
            )

            # Store latest result

            st.session_state["assessment"] = {

                "customer_id": customer_id,
                "customer": customer,
                "score": score,
                "risk": risk,
                "actions": actions

            }

            st.success("Customer assessment completed.")

    # ----------------------------------------------
    # DISPLAY SAVED ASSESSMENT
    # ----------------------------------------------

    if "assessment" in st.session_state:
        previous = st.session_state["assessment"]
        if previous["customer_id"] != customer_id or previous["customer"] != customer:
            st.session_state.pop("assessment", None)

    if "assessment" in st.session_state:

        result = st.session_state["assessment"]

        score = result["score"]
        risk = result["risk"]
        actions = result["actions"]

        st.divider()

        st.subheader("Latest Customer Assessment")

        st.caption(
            f"Customer: {result['customer_id']}"
        )

        left, right = st.columns([1, 1.3])

        with left:

            risk_chart(score, risk)

        with right:

            if risk == "High Risk":

                st.error("HIGH RISK")

                st.write(
                    "This customer may discontinue "
                    "their subscription. Consider "
                    "contacting them soon."
                )

            elif risk == "Medium Risk":

                st.warning("MEDIUM RISK")

                st.write(
                    "Monitor customer satisfaction "
                    "and offer assistance."
                )

            else:

                st.success("LOW RISK")

                st.write(
                    "Continue providing good service "
                    "and maintaining satisfaction."
                )

            st.subheader("What should you do next?")

            for i, action in enumerate(actions, 1):

                st.write(f"{i}. {action}")

        st.caption(
            "The risk score is a model estimate, "
            "not a guaranteed probability of leaving. "
            "Recommendations are rule-based suggestions."
        )

        # Individual customer report

        individual_report = pd.DataFrame([{

            "Customer": result["customer_id"],
            "Risk Score (%)": round(score * 100, 2),
            "Risk Category": risk,
            "Recommended Actions": "; ".join(actions)

        }])

        st.download_button(
            "Download Customer Assessment",
            individual_report.to_csv(index=False),
            file_name="customer_assessment.csv",
            mime="text/csv"
        )

        if st.button("Clear Assessment"):

            del st.session_state["assessment"]

            st.rerun()

# ==================================================
# 8. CUSTOMER OVERVIEW
# ==================================================

elif page == "Customer Overview":

    st.title("Customer Overview")

    st.write(
        "Understand historical customer behavior "
        "and identify retention opportunities."
    )

    total = len(df)

    retained = (df["Churn"] == "No").sum()

    lost = (df["Churn"] == "Yes").sum()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Customers", f"{total:,}")

    c2.metric("Customers Retained", f"{retained:,}")

    c3.metric(
        "Customer Loss Rate",
        f"{lost / total * 100:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    # Customer distribution

    with left:

        st.subheader("Customer Distribution")

        fig, ax = plt.subplots(figsize=(5, 4))

        fig.patch.set_facecolor("#f0fdfa")

        ax.pie(
            [retained, lost],
            labels=["Retained", "Lost"],
            autopct="%1.1f%%",
            colors=["#0f766e", "#f87171"],
            startangle=90,
            wedgeprops={"width": 0.4}
        )

        st.pyplot(fig)
        plt.close(fig)

    # Customer loss by contract

    with right:

        st.subheader("Customer Loss by Contract")

        contract_rate = (
            df["Churn"].eq("Yes")
            .groupby(df["Contract"])
            .mean() * 100
        )

        fig, ax = plt.subplots(figsize=(5, 4))

        fig.patch.set_facecolor("#f0fdfa")
        ax.set_facecolor("#f0fdfa")

        contract_rate.plot(
            kind="barh",
            color="#0f766e",
            ax=ax
        )

        ax.set_xlabel("Customer Loss Rate (%)")

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    # Business insight

    highest_contract = contract_rate.idxmax()

    st.info(
        f"Business Insight: {highest_contract} customers "
        f"have the highest historical loss rate "
        f"({contract_rate.max():.1f}%)."
    )

    st.divider()

    # Customer loss by internet service

    st.subheader("Customer Loss by Internet Service")

    internet_rate = (
        df["Churn"].eq("Yes")
        .groupby(df["InternetService"])
        .mean() * 100
    )

    fig, ax = plt.subplots(figsize=(7, 3))

    fig.patch.set_facecolor("#f0fdfa")
    ax.set_facecolor("#f0fdfa")

    internet_rate.plot(
        kind="barh",
        color="#14b8a6",
        ax=ax
    )

    ax.set_xlabel("Customer Loss Rate (%)")

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        f"Business Insight: {internet_rate.idxmax()} "
        "has the highest observed customer loss rate "
        "among internet service categories."
    )

    st.caption(
        "These historical patterns show associations, "
        "not proof that a service causes customer loss."
    )

# ==================================================
# 9. REPORTS PAGE
# ==================================================

elif page == "Reports":

    st.title("Customer Retention Reports")

    st.write(
        "Identify customers who may need additional "
        "attention and download their assessments."
    )

    with st.spinner("Preparing customer report..."):

        report = create_report(
            model, threshold, clean_df
        )

    # Only customers historically recorded as retained

    active_report = report[
        report["Churn"] == "No"
    ].copy()

    risk_counts = (
        active_report["Risk_Category"].value_counts()
    )

    a, b, c = st.columns(3)

    a.metric(
        "Low Risk",
        risk_counts.get("Low Risk", 0)
    )

    b.metric(
        "Medium Risk",
        risk_counts.get("Medium Risk", 0)
    )

    c.metric(
        "High Risk",
        risk_counts.get("High Risk", 0)
    )

    st.divider()

    # Filter customer reports

    selected_risk = st.selectbox(
        "Filter customers by risk",
        [
            "All Customers",
            "High Risk",
            "Medium Risk",
            "Low Risk"
        ]
    )

    filtered = active_report.copy()

    if selected_risk != "All Customers":

        filtered = filtered[
            filtered["Risk_Category"] == selected_risk
        ]

    filtered = filtered.sort_values(
        "Risk_Score",
        ascending=False
    )

    display_report = filtered[[
        "customerID",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Risk_Score_Percent",
        "Risk_Category",
        "Recommended_Actions"
    ]].rename(columns={

        "customerID": "Customer ID",
        "tenure": "Months with Company",
        "MonthlyCharges": "Monthly Bill ($)",
        "Risk_Score_Percent": "Risk Score (%)",
        "Risk_Category": "Risk Level",
        "Recommended_Actions": "Recommended Actions"

    })

    st.write(
        f"Matching customers: {len(display_report):,}"
    )

    st.dataframe(
        display_report,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Customer Retention Report",
        display_report.to_csv(index=False),
        file_name="customer_retention_report.csv",
        mime="text/csv"
    )

    st.caption(
        "Demonstration using customers historically "
        "recorded as retained in the IBM dataset. "
        "This is not live customer data or an "
        "independent model evaluation."
    )

# ==================================================
# 10. ABOUT THE MODEL
# ==================================================

elif page == "About the Model":

    st.title("About the Model")

    st.subheader("Project Objective")

    st.write(
        "Identify customers at risk of leaving, "
        "understand customer behavior and support "
        "retention decisions using machine learning."
    )

    st.subheader("Technical Information")

    st.table(pd.DataFrame({

        "Component": [

            "Dataset",
            "Final Algorithm",
            "Model Comparison",
            "Preprocessing",
            "Class Imbalance",
            "Threshold Selection",
            "Explainability",
            "Application"

        ],

        "Details": [

            "IBM Telco Customer Churn",
            "Logistic Regression",
            "Logistic Regression and Random Forest",
            "Standard Scaling and One-Hot Encoding",
            "Balanced Logistic Regression evaluated",
            "Validation-based F1 Score",
            "SHAP analysis in Jupyter Notebook",
            "Streamlit"

        ]

    }))

    st.metric(
        "Selected Decision Threshold",
        f"{threshold:.2f}"
    )

    st.subheader("Risk Classification")

    st.write(
        f"Low Risk: Score below {threshold / 2:.2f}"
    )

    st.write(
        f"Medium Risk: Score from "
        f"{threshold / 2:.2f} to below {threshold:.2f}"
    )

    st.write(
        f"High Risk: Score of {threshold:.2f} or above"
    )

    st.subheader("Model Limitations")

    st.write("""
    - Predictions depend on the quality of customer data.
    - Risk scores do not guarantee future customer behavior.
    - Risk categories are defined using project thresholds.
    - Recommendations are rule-based, not causal findings.
    - The dataset is historical and not connected to a
      live customer management system.
    - Demographic inputs should be reviewed for fairness
      before real-world deployment.
    - Final decisions should involve human judgment.
    """)

    st.info(
        "Detailed model evaluation, confusion matrices "
        "and SHAP explanations are available in the "
        "project's Jupyter Notebook."
    )

# ==================================================
# 11. FOOTER
# ==================================================

st.divider()

st.caption(
    "ChurnInsight | Customer Churn Prediction | "
    "Data Science Project"
)
