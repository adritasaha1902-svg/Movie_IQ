import ast
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(page_title="MovieIQ", page_icon="🎬", layout="wide")
st.title("🎬 MovieIQ — Movie Success Explorer")
st.caption("Explore movie trends and estimate success using a model trained on the supplied dataset.")

DATA_PATH = Path(__file__).with_name("movies.csv")
REQUIRED = {"budget", "revenue", "popularity", "runtime", "vote_average", "title", "genres"}

@st.cache_data
def load_data(path, modified):
    data = pd.read_csv(path)
    missing = REQUIRED - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    for col in ["budget", "revenue", "popularity", "runtime", "vote_average"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["budget", "revenue", "popularity", "runtime", "vote_average"])
    data = data[(data["budget"] > 0) & (data["revenue"] > 0)].copy()
    data["success"] = (data["revenue"] > data["budget"]).astype(int)
    def parse_genres(value):
        if isinstance(value, list):
            parsed = value
        elif pd.isna(value):
            return []
        else:
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError, TypeError):
                try:
                    parsed = json.loads(value)
                except (ValueError, TypeError):
                    return []
        if not isinstance(parsed, list):
            return []
        names = []
        for item in parsed:
            if isinstance(item, dict) and item.get("name"):
                names.append(str(item["name"]))
            elif isinstance(item, str):
                names.append(item)
        return names
    data["genres_list"] = data["genres"].apply(parse_genres)
    data["primary_genre"] = data["genres_list"].apply(lambda x: x[0] if x else "Unknown")
    return data

@st.cache_resource
def train_model(data):
    features = ["budget", "popularity", "runtime", "vote_average", "primary_genre"]
    X = data[features].copy()
    y = data["success"]
    numeric = ["budget", "popularity", "runtime", "vote_average"]
    categorical = ["primary_genre"]
    prep = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("genre", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    model = Pipeline([
        ("prep", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        )),
    ])
    if y.nunique() < 2 or len(data) < 20:
        raise ValueError("The cleaned dataset needs at least 20 rows and both success classes.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    return model, accuracy_score(y_test, predictions), classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )

if not DATA_PATH.exists():
    st.error("Could not find movies.csv. Place movies.csv in the same folder as MovieIQ.py.")
    st.stop()

try:
    df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if df.empty:
    st.error("No usable rows remain after removing missing or non-positive budget/revenue values.")
    st.stop()

try:
    model, model_accuracy, model_report = train_model(df)
except Exception as exc:
    st.error(f"Could not train the prediction model: {exc}")
    st.stop()

# Sidebar filters
st.sidebar.header("Explore the dataset")
genres = sorted({g for values in df["genres_list"] for g in values})
genre_options = ["All genres"] + genres
selected_genre = st.sidebar.selectbox("Filter by genre", genre_options)
min_vote = float(df["vote_average"].min())
max_vote = float(df["vote_average"].max())
vote_floor = st.sidebar.slider(
    "Minimum vote average",
    min_value=min_vote,
    max_value=max_vote,
    value=min_vote,
    step=max((max_vote - min_vote) / 100, 0.01),
)
filtered = df[df["vote_average"] >= vote_floor].copy()
if selected_genre != "All genres":
    filtered = filtered[filtered["genres_list"].apply(lambda values: selected_genre in values)]

st.subheader("Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Movies in filtered view", f"{len(filtered):,}")
c2.metric("Success rate", f"{filtered['success'].mean() * 100:.1f}%" if len(filtered) else "—")
c3.metric("Average budget", f"{filtered['budget'].mean():,.0f}" if len(filtered) else "—")
c4.metric("Average revenue", f"{filtered['revenue'].mean():,.0f}" if len(filtered) else "—")

if filtered.empty:
    st.warning("No movies match these filters. Adjust the genre or minimum vote average.")
    chart_data = filtered
else:
    chart_data = filtered

st.subheader("1. Budget vs. revenue")
if len(chart_data):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(data=chart_data, x="budget", y="revenue", hue="success",
                    palette={0: "#d97757", 1: "#26867b"}, alpha=0.7, ax=ax)
    ax.set_title("Budget vs. Revenue (filtered movies)")
    ax.set_xlabel("Budget")
    ax.set_ylabel("Revenue")
    st.pyplot(fig)
    plt.close(fig)
    corr = chart_data["budget"].corr(chart_data["revenue"])
    st.write(f"Budget–revenue Pearson correlation in this filtered view: **{corr:.3f}**.")

st.subheader("2. Genre trends")
if len(chart_data):
    genre_rows = chart_data.explode("genres_list").dropna(subset=["genres_list"])
    if not genre_rows.empty:
        counts = genre_rows["genres_list"].value_counts()
        rates = genre_rows.groupby("genres_list")["success"].mean().mul(100).sort_values(ascending=False)
        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(7, 5))
            counts.head(12).sort_values().plot(kind="barh", ax=ax)
            ax.set_title("Most common genres (top 12)")
            ax.set_xlabel("Movie-genre appearances")
            st.pyplot(fig)
            plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(7, 5))
            rates.sort_values().tail(12).plot(kind="barh", ax=ax)
            ax.set_title("Highest genre success rates (top 12)")
            ax.set_xlabel("Successful movies (%)")
            ax.set_xlim(0, 100)
            st.pyplot(fig)
            plt.close(fig)
        st.caption("Movies with multiple genres appear once in each relevant genre. Success rate is the share with revenue greater than budget.")

st.subheader("3. Numeric features by success")
if len(chart_data):
    feature = st.selectbox("Choose a numeric feature", ["popularity", "runtime", "vote_average"])
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=chart_data, x="success", y=feature, ax=ax)
    ax.set_xticklabels(["Unsuccessful (0)", "Successful (1)"])
    ax.set_title(f"{feature} by success group")
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(chart_data.groupby("success")[["popularity", "runtime", "vote_average"]].mean().rename(
        index={0: "Unsuccessful", 1: "Successful"}).round(2))

st.subheader("4. Numeric correlation heatmap")
if len(chart_data) > 1:
    numeric = chart_data[["budget", "revenue", "popularity", "runtime", "vote_average", "success"]]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
    ax.set_title("Correlation heatmap")
    st.pyplot(fig)
    plt.close(fig)
    st.info("Revenue is used to define the target (revenue > budget). Do not include revenue as a model input: that would cause target leakage.")

st.subheader("5. Statistical test results")
st.markdown("**T-test (Welch):** H₀: mean popularity is equal for successful and unsuccessful movies.")
success_pop = df.loc[df["success"] == 1, "popularity"]
failure_pop = df.loc[df["success"] == 0, "popularity"]
if len(success_pop) > 1 and len(failure_pop) > 1:
    t_stat, t_p = ttest_ind(success_pop, failure_pop, equal_var=False)
    st.write(f"Successful mean popularity: **{success_pop.mean():.2f}** · Unsuccessful mean: **{failure_pop.mean():.2f}**")
    st.write(f"Welch t-statistic: **{t_stat:.4f}** · p-value: **{t_p:.6g}**")
    st.write("Conclusion at α = 0.05: " + ("Reject H₀; evidence of a difference." if t_p < 0.05 else "Fail to reject H₀; insufficient evidence of a difference."))
st.markdown("**Chi-square test:** H₀: primary genre and success are independent.")
genre_test = df[df["primary_genre"] != "Unknown"]
table = pd.crosstab(genre_test["primary_genre"], genre_test["success"])
if table.shape[0] >= 2 and table.shape[1] == 2:
    chi2, chi_p, dof, expected = chi2_contingency(table)
    st.write(f"Chi-square: **{chi2:.4f}** · degrees of freedom: **{dof}** · p-value: **{chi_p:.6g}**")
    st.write("Conclusion at α = 0.05: " + ("Reject H₀; evidence of an association." if chi_p < 0.05 else "Fail to reject H₀; insufficient evidence of an association."))
    if (expected < 5).any():
        st.warning("Some expected cell counts are below 5; consider combining rare genres.")
else:
    st.warning("Not enough primary-genre categories or success classes for the Chi-Square test.")
st.caption("Statistical tests use the full cleaned dataset, not the sidebar-filtered subset.")

st.subheader("6. Predict a movie's success")
st.write("Enter the movie details below. The model predicts success using budget, popularity, runtime, vote average, and primary genre. Revenue is intentionally excluded because it defines the target.")
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        budget = st.number_input("Budget", min_value=1.0, value=float(df["budget"].median()), step=100000.0)
        popularity = st.number_input("Popularity", min_value=0.0, value=float(df["popularity"].median()), step=0.1)
        runtime = st.number_input("Runtime (minutes)", min_value=1.0, value=float(df["runtime"].median()), step=1.0)
    with col2:
        vote_average = st.slider("Vote average", 0.0, 10.0, float(np.clip(df["vote_average"].median(), 0, 10)), 0.1)
        prediction_genre = st.selectbox("Primary genre", genres if genres else ["Unknown"])
    submitted = st.form_submit_button("Predict movie success")

if submitted:
    movie = pd.DataFrame([{
        "budget": budget,
        "popularity": popularity,
        "runtime": runtime,
        "vote_average": vote_average,
        "primary_genre": prediction_genre
    }])
    prediction = int(model.predict(movie)[0])
    probabilities = model.predict_proba(movie)[0]
    success_probability = float(probabilities[list(model.classes_).index(1)])
    if prediction == 1:
        st.success(f"Prediction: SUCCESS (estimated model probability: {success_probability:.1%})")
    else:
        st.warning(f"Prediction: NOT SUCCESS (estimated model probability of success: {success_probability:.1%})")
    st.caption("This is a statistical estimate from historical data, not a guarantee of a movie's actual performance.")

with st.expander("Model information"):
    st.write(f"Random Forest test-set accuracy: **{model_accuracy:.1%}**")
    st.json(model_report)
    st.caption("The model is trained when the app starts using an 80/20 stratified train/test split. Accuracy alone may be misleading if the success classes are imbalanced.")
