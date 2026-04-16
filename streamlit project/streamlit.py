import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Advanced Mini EDA Tool", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    h1 {
        text-align: center;
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📊 Advanced Mini EDA Dashboard")

# Sidebar
st.sidebar.header("Navigation")
menu = st.sidebar.radio("Go to", 
                        ["Overview", "Dataset Info", "Distribution Plot", "Correlation Heatmap"])

uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    if menu == "Overview":
        st.subheader("Dataset Preview")
        st.dataframe(df)

        st.subheader("Summary Statistics")
        st.write(df.describe())

    elif menu == "Dataset Info":
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Data Types")
            st.write(df.dtypes)

        with col2:
            st.subheader("Missing Values")
            st.write(df.isnull().sum())

    elif menu == "Distribution Plot":
        numeric_columns = df.select_dtypes(include=['number']).columns

        if len(numeric_columns) > 0:
            selected_column = st.selectbox("Select column", numeric_columns)

            fig, ax = plt.subplots()
            sns.histplot(df[selected_column], kde=True, ax=ax)
            st.pyplot(fig)
        else:
            st.warning("No numeric columns found.")

    elif menu == "Correlation Heatmap":
        numeric_columns = df.select_dtypes(include=['number']).columns

        if len(numeric_columns) > 1:
            corr = df[numeric_columns].corr()
            fig, ax = plt.subplots(figsize=(8,6))
            sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)
        else:
            st.warning("Not enough numeric columns.")

else:
    st.info("Upload a CSV file from the sidebar to begin.")