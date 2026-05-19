import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
import statsmodels.api as sm
import plotly.express as px

# Setari pagina
st.set_page_config(page_title="Analiză Filme TMDB", layout="wide")

# Design
st.markdown("""
    <style>
    .stApp {
        background-color: #FFB6C1;
    }

    .main-title {
        color: #450523;
        text-align: center;
        font-size: 40px;
        font-weight: bold;
    }

    div[data-testid="stMetricValue"] {
        background-color: rgba(69, 5, 35, 0.1);
    }

    .stAlert {
        background-color: rgba(69, 5, 35, 0.1); 
        color: #450523;
        border: 1px solid #450523;
    }

    .stAlert p {
        color: #450523;
    }
    </style>
""", unsafe_allow_html=True)


# Incarcare date
@st.cache_data
def load_data():
    df = pd.read_csv('tmdb_5000_movies.csv')
    return df

@st.cache_data
def prepare_data(df_initial):
    df = df_initial.copy()

    df["runtime"] = df["runtime"].fillna(df["runtime"].median())
    df["release_date"] = df["release_date"].fillna("Necunoscut")

    df["budget"] = df["budget"].fillna(0)
    df["revenue"] = df["revenue"].fillna(0)
    df["vote_average"] = df["vote_average"].fillna(df["vote_average"].median())
    df["vote_count"] = df["vote_count"].fillna(0)

    df["profit"] = df["revenue"] - df["budget"]

    df["release_year"] = pd.to_datetime(
        df["release_date"],
        errors="coerce"
    ).dt.year

    df["release_year"] = df["release_year"].fillna(0).astype(int)

    return df


df_initial = load_data()
df = prepare_data(df_initial)

# Titlu
st.markdown("<h1 class='main-title'>Analiza filmelor TMDB</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align: center; color: #450523; font-weight: bold;'>Tema: Studiu privind dinamica pieței de film și strategii de extindere utilizând Python și SAS</p>",
    unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigați la:")
option = st.sidebar.radio("", [
    "Set de date",
    "Statistici descriptive",
    "Prelucrări avansate",
    "Vizualizare Outliers",
    "Analiză Geografică"
])

# Sectiunea 1 - Setul de date
if option == "Set de date":
    st.write("### Vizualizare Date Inițiale")
    st.dataframe(df_initial.head(20), use_container_width=True)

    st.write("### Informații Set de Date")
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"Număr de rânduri: {df_initial.shape[0]}")
    with col2:
        st.info(f"Număr de coloane: {df_initial.shape[1]}")

# Sectiunea 2 - Statistici
elif option == "Statistici descriptive":
    st.write("### Statistici Generale")
    st.write(df_initial.describe())

    st.write("### Valori lipsă")
    st.write(df.isnull().sum())

    st.write("### Date după tratarea valorilor lipsă")
    st.dataframe(df.head(20), use_container_width=True)

    st.write("### Grupare după limba originală")
    grupare_limba = df.groupby("original_language").agg({
        "budget": "mean",
        "revenue": "mean",
        "profit": "mean",
        "vote_average": "mean",
        "id": "count"
    }).rename(columns={"id": "numar_filme"}).sort_values("numar_filme", ascending=False)

    st.dataframe(grupare_limba.head(10), use_container_width=True)

    st.info("Interpretare: limbile cu mai multe filme în dataset pot indica piețe cinematografice mai active. Bugetul, venitul și profitul mediu ajută la compararea performanței economice a filmelor.")

# Sectiunea 3 -  Prelucrari
elif option == "Prelucrări avansate":

    st.write("### Codificare și Scalare Date")

    df_ml = df.copy()

    encoder = LabelEncoder()

    df_ml["language_encoded"] = encoder.fit_transform(
        df_ml["original_language"]
    )

    features = df_ml[[
        "budget",
        "revenue",
        "vote_average",
        "runtime",
        "language_encoded"
    ]]

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(features)

    st.write("### Date scalate")
    st.dataframe(
        pd.DataFrame(
            scaled_features,
            columns=features.columns
        ).head(20),
        use_container_width=True
    )



    st.write("### Clusterizare KMeans")

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    df_ml["cluster"] = kmeans.fit_predict(scaled_features)

    st.write("### Număr filme pe cluster")
    st.write(df_ml["cluster"].value_counts())



    fig, ax = plt.subplots()

    scatter = ax.scatter(
        df_ml["budget"],
        df_ml["revenue"],
        c=df_ml["cluster"]
    )

    ax.set_xlabel("Budget")
    ax.set_ylabel("Revenue")
    ax.set_title("Clusterizare filme")

    st.pyplot(fig)



    st.write("### Regresie multiplă cu Statsmodels")

    X = df_ml[[
        "budget",
        "runtime",
        "vote_average"
    ]]

    y = df_ml["revenue"]

    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit()

    st.write("### Indicatori principali ai regresiei")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("R-squared", round(model.rsquared, 3))
        st.metric("Adj R-squared", round(model.rsquared_adj, 3))

    with col2:
        st.metric("F-statistic", round(model.fvalue, 2))
        st.metric("Prob(F-statistic)", round(model.f_pvalue, 5))

    coef_df = pd.DataFrame({
        "Variabila": model.params.index,
        "Coeficient": model.params.values,
        "P-value": model.pvalues.values
    })

    st.write("### Coeficienții regresiei")
    st.dataframe(coef_df, use_container_width=True)

    st.info(
        "Interpretare: bugetul și ratingul filmelor influențează pozitiv veniturile. "
        "Variabila runtime are influență mai redusă deoarece valoarea p este mai mare."
    )

    with st.expander("Vezi raportul complet Statsmodels"):
        st.code(model.summary().as_text())



    st.info(
        "Interpretare: clusterizarea grupează filmele în categorii similare "
        "în funcție de buget, venituri și ratinguri. Regresia multiplă "
        "analizează influența bugetului, duratei și ratingului asupra veniturilor."
    )

# Sectiunea 4 - Outliers
elif option == "Vizualizare Outliers":
    st.write("### Analiza valorilor extreme")

    coloana = st.selectbox(
        "Alege variabila pentru analiza outlierilor:",
        ["budget", "revenue", "profit", "runtime", "vote_average"]
    )

    st.write(f"### Boxplot pentru {coloana}")

    fig, ax = plt.subplots()
    ax.boxplot(df[coloana].dropna(), vert=False)
    ax.set_title(f"Boxplot pentru {coloana}")
    ax.set_xlabel(coloana)
    st.pyplot(fig)

    q1 = df[coloana].quantile(0.25)
    q3 = df[coloana].quantile(0.75)
    iqr = q3 - q1

    limita_inferioara = q1 - 1.5 * iqr
    limita_superioara = q3 + 1.5 * iqr

    outliers = df[
        (df[coloana] < limita_inferioara) |
        (df[coloana] > limita_superioara)
    ]

    st.write("### Număr valori extreme")
    st.metric("Outliers identificați", outliers.shape[0])

    st.write("### Exemple de filme cu valori extreme")
    st.dataframe(
        outliers[["title", "budget", "revenue", "profit", "runtime", "vote_average"]].head(20),
        use_container_width=True
    )

    st.info(
        "Interpretare: valorile extreme pot reprezenta filme cu bugete foarte mari, "
        "venituri excepționale sau performanțe financiare neobișnuite. Acestea sunt importante "
        "pentru analiza pieței, deoarece pot influența media și concluziile economice."
    )

# Sectiunea 5 - Geopandas
elif option == "Analiză Geografică":
    st.write("### Analiză geografică după limba originală")

    country_map = {
        "en": "United States",
        "fr": "France",
        "es": "Spain",
        "de": "Germany",
        "it": "Italy",
        "ja": "Japan",
        "ko": "South Korea",
        "zh": "China",
        "hi": "India",
        "ru": "Russia",
        "pt": "Portugal"
    }

    geo_df = df.copy()
    geo_df["country"] = geo_df["original_language"].map(country_map)
    geo_df = geo_df.dropna(subset=["country"])

    geo_summary = geo_df.groupby("country").agg({
        "id": "count",
        "budget": "mean",
        "revenue": "mean",
        "profit": "mean",
        "vote_average": "mean"
    }).rename(columns={"id": "numar_filme"}).reset_index()

    st.write("### Indicatori agregați pe țări")
    st.dataframe(geo_summary, use_container_width=True)

    fig = px.choropleth(
        geo_summary,
        locations="country",
        locationmode="country names",
        color="numar_filme",
        hover_name="country",
        hover_data=["budget", "revenue", "profit", "vote_average"],
        title="Distribuția filmelor în funcție de țara asociată limbii originale"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Interpretare: analiza geografică arată distribuția aproximativă a filmelor "
        "în funcție de limba originală. Țările cu un număr mai mare de filme pot indica "
        "piețe cinematografice mai dezvoltate sau mai bine reprezentate în setul de date."
    )