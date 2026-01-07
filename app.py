import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Cross Validation App", layout="wide")

st.title("🎓 Student Performance – Cross Validation Project")

# --------------------------------
# File upload
# --------------------------------
uploaded_file = st.file_uploader(
    "📂 Upload student_performance.csv",
    type=["csv"]
)

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    # --------------------------------
    # Handle missing values
    # --------------------------------
    df = df.dropna()

    # --------------------------------
    # Encode categorical columns
    # --------------------------------
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col])

    st.subheader("🔢 Processed Dataset")
    st.dataframe(df.head())

    # --------------------------------
    # Feature & Target split
    # --------------------------------
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # --------------------------------
    # Scaling
    # --------------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --------------------------------
    # Sidebar – Cross Validation settings
    # --------------------------------
    st.sidebar.header("⚙️ Cross Validation Settings")

    k = st.sidebar.slider(
        "Number of Folds (K)",
        min_value=2,
        max_value=10,
        value=5
    )

    # --------------------------------
    # Model
    # --------------------------------
    model = LogisticRegression(max_iter=1000)

    kfold = KFold(
        n_splits=k,
        shuffle=True,
        random_state=42
    )

    # --------------------------------
    # Cross Validation
    # --------------------------------
    scores = cross_val_score(
        model,
        X_scaled,
        y,
        cv=kfold,
        scoring="accuracy"
    )

    # --------------------------------
    # Results
    # --------------------------------
    st.subheader("📌 Cross Validation Results")

    st.write("Accuracy for each fold:")
    st.write(scores)

    st.success(f"✅ Mean Accuracy: {scores.mean():.4f}")
    st.info(f"📉 Standard Deviation: {scores.std():.4f}")

    # --------------------------------
    # Visualization
    # --------------------------------
    st.subheader("📈 Accuracy per Fold")

    fig, ax = plt.subplots()
    ax.plot(range(1, k + 1), scores, marker="o")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Accuracy")
    ax.set_title("Cross Validation Accuracy")
    ax.set_ylim(0, 1)
    ax.grid(True)

    st.pyplot(fig)

    # --------------------------------
    # Train-Test Split Comparison
    # --------------------------------
    st.subheader("🧪 Train-Test Split Comparison")

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    st.write(f"Train-Test Accuracy: **{acc:.4f}**")

else:
    st.info("👆 Please upload the student_performance.csv file to start")
