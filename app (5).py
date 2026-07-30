"""
Interactive demo for the two ML Mini Projects:
1. Student Performance Predictor (Linear Regression)
2. Flower Classifier (k-Nearest Neighbors)

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier

st.set_page_config(page_title="ML Mini Projects — Interactive Demo", page_icon="🧠", layout="wide")

st.title("🧠 ML Mini Projects — Interactive Demo")
st.caption(
    "Two supervised learning mini-projects from my AI & ML internship, made interactive — "
    "adjust the inputs and watch the model respond live."
)

tab1, tab2 = st.tabs(["🎓 Student Score Predictor", "🌸 Flower Classifier"])

# ============================================================
# TAB 1 — Student Performance Predictor (Linear Regression)
# ============================================================
with tab1:
    st.header("🎓 Student Performance Predictor")
    st.write("Predicts an exam score from hours studied, using Linear Regression.")

    # Sample dataset consistent with the original project (Hours vs. Score)
    hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
    scores = np.array([34, 39, 48, 53, 62, 66, 76, 80, 90, 93])

    model = LinearRegression()
    model.fit(hours, scores)
    slope = float(model.coef_[0])
    intercept = float(model.intercept_)
    correlation = float(np.corrcoef(hours.flatten(), scores)[0, 1])

    hours_slider = st.slider("📚 Hours Studied", 0.0, 10.0, 4.5, 0.1)
    predicted_score = float(model.predict([[hours_slider]])[0])

    col1, col2 = st.columns([2, 1])

    with col1:
        line_x = np.linspace(0, 10, 100)
        line_y = slope * line_x + intercept

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hours.flatten(), y=scores, mode="markers", name="Actual Data",
            marker=dict(size=11, color="#1F3864"),
        ))
        fig.add_trace(go.Scatter(
            x=line_x, y=line_y, mode="lines", name="Regression Line",
            line=dict(color="#FF6B6B", width=3),
        ))
        fig.add_trace(go.Scatter(
            x=[hours_slider], y=[predicted_score], mode="markers", name="Your Prediction",
            marker=dict(size=18, color="#2ECC71", symbol="star", line=dict(width=1, color="black")),
        ))
        fig.update_layout(
            xaxis_title="Hours Studied", yaxis_title="Exam Score",
            height=460, legend=dict(orientation="h", y=-0.2),
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.metric("Predicted Score", f"{predicted_score:.1f}")
        st.write(f"**Equation:**  Score = {slope:.2f} × Hours + {intercept:.2f}")
        st.write(f"**Correlation:**  {correlation:.3f}")
        st.info("Drag the slider on the left to see the model predict a new score instantly.")

# ============================================================
# TAB 2 — Flower Classifier (k-NN)
# ============================================================
with tab2:
    st.header("🌸 Flower Classifier")
    st.write("Classifies an iris flower into a species using k-Nearest Neighbors (k=3).")

    iris = load_iris()
    X = iris.data
    y = iris.target
    target_names = iris.target_names

    full_model = KNeighborsClassifier(n_neighbors=3)
    full_model.fit(X, y)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Adjust Measurements")
        sepal_length = st.slider("Sepal Length (cm)", float(X[:, 0].min()), float(X[:, 0].max()), float(X[:, 0].mean()))
        sepal_width = st.slider("Sepal Width (cm)", float(X[:, 1].min()), float(X[:, 1].max()), float(X[:, 1].mean()))
        petal_length = st.slider("Petal Length (cm)", float(X[:, 2].min()), float(X[:, 2].max()), float(X[:, 2].mean()))
        petal_width = st.slider("Petal Width (cm)", float(X[:, 3].min()), float(X[:, 3].max()), float(X[:, 3].mean()))

        user_point = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = int(full_model.predict(user_point)[0])
        proba = full_model.predict_proba(user_point)[0]

        st.metric("Predicted Species", target_names[prediction].capitalize())
        st.write("**Confidence:**")
        for i, name in enumerate(target_names):
            st.progress(float(proba[i]), text=f"{name.capitalize()}: {proba[i] * 100:.0f}%")

    with col2:
        # 2D decision boundary (petal length & width) purely for visualization
        X2 = X[:, 2:4]
        boundary_model = KNeighborsClassifier(n_neighbors=3)
        boundary_model.fit(X2, y)

        x_min, x_max = X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5
        y_min, y_max = X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
        Z = boundary_model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        fig = go.Figure()
        fig.add_trace(go.Contour(
            x=np.linspace(x_min, x_max, 200), y=np.linspace(y_min, y_max, 200), z=Z,
            showscale=False, opacity=0.25,
            colorscale=[[0, "#FFB6C1"], [0.5, "#AEE1FF"], [1, "#C5F2C5"]],
            contours=dict(coloring="fill"),
            line=dict(width=0),
        ))

        colors = ["#E74C3C", "#3498DB", "#27AE60"]
        for i, name in enumerate(target_names):
            mask = y == i
            fig.add_trace(go.Scatter(
                x=X2[mask, 0], y=X2[mask, 1], mode="markers", name=name.capitalize(),
                marker=dict(size=9, color=colors[i]),
            ))

        fig.add_trace(go.Scatter(
            x=[petal_length], y=[petal_width], mode="markers", name="Your Flower",
            marker=dict(size=20, color="black", symbol="star", line=dict(width=1, color="white")),
        ))

        fig.update_layout(
            xaxis_title="Petal Length (cm)", yaxis_title="Petal Width (cm)",
            height=520, legend=dict(orientation="h", y=-0.15),
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Background shading shows the k-NN decision regions (based on petal length & width). "
            "Your flower is marked with a black star."
        )

st.divider()
st.caption("Built by Arushi Garg · AI & Machine Learning Internship Mini Projects")
