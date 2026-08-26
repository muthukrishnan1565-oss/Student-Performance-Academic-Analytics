import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import requests
from bs4 import BeautifulSoup

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Performance & Academic Analytics",
    page_icon="assets/naac.jpg",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.08);
}

h1 {
    color: #1f2937;
}

h2 {
    color: #374151;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TITLE
# ============================================================

st.title("assets/naac.jpg Student Performance & Academic Analytics")

st.write(
    "An AI-powered analytics platform for analysing academic performance, "
    "attendance, demographics and study patterns."
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Control Panel")

uploaded_file = st.sidebar.file_uploader(
    "Upload Student Dataset",
    type=["csv", "xlsx"]
)


# ============================================================
# SAMPLE DATA GENERATOR
# ============================================================

def generate_sample_data(number_of_students=500):

    np.random.seed(42)

    departments = [
        "AI & DS",
        "CSE",
        "ECE",
        "EEE",
        "IT",
        "Mechanical"
    ]

    genders = ["Male", "Female"]

    data = []

    for i in range(number_of_students):

        attendance = np.random.randint(50, 101)
        study_hours = round(np.random.uniform(1, 8), 1)
        assignment_score = np.random.randint(40, 101)
        internal_mark = np.random.randint(35, 101)

        performance = (
            attendance * 0.25
            + study_hours * 5
            + assignment_score * 0.20
            + internal_mark * 0.30
        )

        performance = min(100, max(0, performance))

        if performance >= 75:
            grade = "A"
        elif performance >= 60:
            grade = "B"
        elif performance >= 50:
            grade = "C"
        elif performance >= 40:
            grade = "D"
        else:
            grade = "F"

        pass_fail = "Pass" if performance >= 40 else "Fail"

        data.append({
            "Student_ID": f"STU{i+1:04d}",
            "Department": np.random.choice(departments),
            "Gender": np.random.choice(genders),
            "Attendance": attendance,
            "Study_Hours": study_hours,
            "Assignment_Score": assignment_score,
            "Internal_Mark": internal_mark,
            "Performance": round(performance, 2),
            "Grade": grade,
            "Result": pass_fail
        })

    return pd.DataFrame(data)


# ============================================================
# LOAD DATA
# ============================================================

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

    except Exception as e:

        st.error(f"Unable to read file: {e}")
        st.stop()

else:

    st.info(
        "No dataset uploaded. A sample student dataset is being used."
    )

    df = generate_sample_data()


# ============================================================
# DATA CLEANING
# ============================================================

st.header(" Data Cleaning")

original_rows = len(df)

# Remove duplicate rows
df = df.drop_duplicates()

# Convert column names
df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
    .str.replace("-", "_")
)

# Fill numerical missing values
numeric_columns = df.select_dtypes(
    include=np.number
).columns

for column in numeric_columns:

    df[column] = df[column].fillna(
        df[column].median()
    )

# Fill text missing values
text_columns = df.select_dtypes(
    exclude=np.number
).columns

for column in text_columns:

    df[column] = df[column].fillna("Unknown")

cleaned_rows = len(df)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Original Records",
    original_rows
)

col2.metric(
    "Cleaned Records",
    cleaned_rows
)

col3.metric(
    "Duplicates Removed",
    original_rows - cleaned_rows
)


# ============================================================
# DATA PREVIEW
# ============================================================

st.header("📋 Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)


# ============================================================
# DATASET INFORMATION
# ============================================================

with st.expander("🔎 Dataset Information"):

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Students",
        len(df)
    )

    col2.metric(
        "Columns",
        len(df.columns)
    )

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.write("### Column Names")

    st.write(list(df.columns))


# ============================================================
# DASHBOARD
# ============================================================

st.header("📊 Academic Dashboard")


def find_column(possible_names):

    for name in possible_names:

        if name in df.columns:
            return name

    return None


attendance_col = find_column([
    "Attendance",
    "attendance",
    "Attendance_Percentage"
])

performance_col = find_column([
    "Performance",
    "performance",
    "Overall_Performance",
    "Average_Mark"
])

department_col = find_column([
    "Department",
    "department",
    "Dept"
])

result_col = find_column([
    "Result",
    "result",
    "Pass_Fail"
])

grade_col = find_column([
    "Grade",
    "grade",
    "Grade_Category"
])


# ============================================================
# KPI CARDS
# ============================================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "👨‍🎓 Total Students",
    len(df)
)

if attendance_col:

    c2.metric(
        "📅 Average Attendance",
        f"{df[attendance_col].mean():.2f}%"
    )

else:

    c2.metric(
        "📅 Average Attendance",
        "N/A"
    )


if performance_col:

    c3.metric(
        "📚 Average Performance",
        f"{df[performance_col].mean():.2f}"
    )

else:

    c3.metric(
        "📚 Average Performance",
        "N/A"
    )


if result_col:

    pass_percentage = (
        df[result_col]
        .astype(str)
        .str.lower()
        .eq("pass")
        .mean()
        * 100
    )

    c4.metric(
        "✅ Pass Percentage",
        f"{pass_percentage:.2f}%"
    )

else:

    c4.metric(
        "✅ Pass Percentage",
        "N/A"
    )


# ============================================================
# VISUALISATIONS
# ============================================================

st.subheader("📈 Visual Analytics")

if department_col and performance_col:

    department_average = (
        df.groupby(department_col)[performance_col]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        department_average,
        x=department_col,
        y=performance_col,
        title="Average Performance by Department",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


col1, col2 = st.columns(2)


with col1:

    if attendance_col:

        fig = px.histogram(
            df,
            x=attendance_col,
            nbins=20,
            title="Attendance Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


with col2:

    if grade_col:

        grade_count = (
            df[grade_col]
            .value_counts()
            .reset_index()
        )

        grade_count.columns = [
            "Grade",
            "Students"
        ]

        fig = px.pie(
            grade_count,
            names="Grade",
            values="Students",
            title="Grade Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# ATTENDANCE VS PERFORMANCE
# ============================================================

if attendance_col and performance_col:

    st.subheader("📊 Attendance vs Academic Performance")

    fig = px.scatter(
        df,
        x=attendance_col,
        y=performance_col,
        hover_data=df.columns,
        title="Attendance vs Performance"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# FACTORS INFLUENCING PERFORMANCE
# ============================================================

st.header("🔍 Factors Influencing Student Performance")

if performance_col:

    numerical_data = df.select_dtypes(
        include=np.number
    )

    correlations = (
        numerical_data
        .corr()[performance_col]
        .drop(performance_col)
        .sort_values(
            key=abs,
            ascending=False
        )
    )

    correlation_df = correlations.reset_index()

    correlation_df.columns = [
        "Factor",
        "Correlation"
    ]

    st.dataframe(
        correlation_df,
        use_container_width=True
    )

    fig = px.bar(
        correlation_df,
        x="Factor",
        y="Correlation",
        title="Factors Correlated With Performance"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# MACHINE LEARNING
# ============================================================

st.header("🤖 Machine Learning Prediction")

st.write(
    "Select a target column and train a machine learning model."
)

available_targets = list(df.columns)

target_column = st.selectbox(
    "Select Prediction Target",
    available_targets
)

feature_columns = st.multiselect(
    "Select Input Features",
    [
        column
        for column in df.columns
        if column != target_column
        and pd.api.types.is_numeric_dtype(df[column])
    ]
)


if st.button("🚀 Train Machine Learning Model"):

    if len(feature_columns) < 1:

        st.warning(
            "Please select at least one numerical feature."
        )

    else:

        model_data = df[
            feature_columns + [target_column]
        ].dropna()

        X = model_data[feature_columns]
        y = model_data[target_column]

        # Classification
        if (
            y.dtype == "object"
            or str(y.dtype).startswith("category")
        ):

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )

            model.fit(
                X_train,
                y_train
            )

            predictions = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            st.success(
                f"Model Accuracy: {accuracy * 100:.2f}%"
            )

            importance = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": model.feature_importances_
            }).sort_values(
                "Importance",
                ascending=False
            )

            fig = px.bar(
                importance,
                x="Feature",
                y="Importance",
                title="Feature Importance"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # Regression
        else:

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            model = RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )

            model.fit(
                X_train,
                y_train
            )

            predictions = model.predict(X_test)

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            st.success(
                f"Mean Absolute Error: {mae:.2f}"
            )

            importance = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": model.feature_importances_
            }).sort_values(
                "Importance",
                ascending=False
            )

            fig = px.bar(
                importance,
                x="Feature",
                y="Importance",
                title="Feature Importance"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ============================================================
# NATURAL LANGUAGE ANALYTICS
# ============================================================

st.header("🧠 Ask the Academic Analytics AI")

st.write(
    "Ask questions about your student dataset using normal language."
)

question = st.text_input(
    "Example: Which department has the highest average performance?"
)


if st.button("🔎 Ask AI"):

    if question.strip() == "":

        st.warning("Please enter a question.")

    else:

        q = question.lower()

        # Highest department performance
        if (
            "department" in q
            and "highest" in q
            and performance_col
            and department_col
        ):

            result = (
                df.groupby(department_col)[performance_col]
                .mean()
                .sort_values(ascending=False)
            )

            best_department = result.index[0]
            best_score = result.iloc[0]

            st.success(
                f"🏆 {best_department} has the highest average "
                f"performance with {best_score:.2f}."
            )

            st.dataframe(
                result.reset_index(),
                use_container_width=True
            )

        # Lowest department performance
        elif (
            "department" in q
            and "lowest" in q
            and performance_col
            and department_col
        ):

            result = (
                df.groupby(department_col)[performance_col]
                .mean()
                .sort_values()
            )

            department = result.index[0]
            score = result.iloc[0]

            st.warning(
                f"{department} has the lowest average "
                f"performance with {score:.2f}."
            )

        # Attendance question
        elif (
            "attendance" in q
            and performance_col
            and attendance_col
        ):

            correlation = df[
                [attendance_col, performance_col]
            ].corr().iloc[0, 1]

            if correlation > 0:

                message = (
                    "There is a positive relationship between "
                    "attendance and academic performance."
                )

            else:

                message = (
                    "The dataset shows a weak or negative "
                    "relationship between attendance and performance."
                )

            st.info(message)

            st.write(
                f"Correlation: {correlation:.2f}"
            )

        # Low attendance
        elif (
            "low attendance" in q
            and attendance_col
            and performance_col
        ):

            low_attendance = df[
                df[attendance_col] < 60
            ]

            if len(low_attendance) > 0:

                avg_performance = (
                    low_attendance[performance_col]
                    .mean()
                )

                st.warning(
                    f"Students with attendance below 60% "
                    f"have an average performance of "
                    f"{avg_performance:.2f}."
                )

                st.dataframe(
                    low_attendance,
                    use_container_width=True
                )

            else:

                st.info(
                    "No students with attendance below 60%."
                )

        # General performance
        elif (
            "average performance" in q
            and performance_col
        ):

            average = df[performance_col].mean()

            st.success(
                f"The overall average academic performance is "
                f"{average:.2f}."
            )

        else:

            st.info(
                "Try questions such as:\n\n"
                "- Which department has the highest average performance?\n"
                "- Which department has the lowest performance?\n"
                "- What is the average performance?\n"
                "- What is the relationship between attendance and performance?\n"
                "- Predict the performance of students with low attendance?"
            )


# ============================================================
# DOWNLOAD CLEANED DATA
# ============================================================

st.header("📥 Download Cleaned Dataset")

csv_data = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Cleaned CSV",
    data=csv_data,
    file_name="cleaned_student_dataset.csv",
    mime="text/csv"
)


# ============================================================
# OPTIONAL WEB CRAWLING
# ============================================================

st.header("🌐 Optional Web Data Collection")

st.write(
    "You can collect basic text/table information from a public webpage."
)

url = st.text_input(
    "Enter a public webpage URL"
)


if st.button("🌐 Crawl Website"):

    if url:

        try:

            response = requests.get(
                url,
                timeout=10,
                headers={
                    "User-Agent": "Mozilla/5.0"
                }
            )

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            title = soup.title.string if soup.title else "No title"

            st.success(
                f"Website Title: {title}"
            )

            paragraphs = soup.find_all("p")

            for paragraph in paragraphs[:10]:

                text = paragraph.get_text(
                    strip=True
                )

                if text:

                    st.write(text)

        except Exception as e:

            st.error(
                f"Unable to access website: {e}"
            )

    else:

        st.warning(
            "Please enter a URL."
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Student Performance & Academic Analytics | "
    "Artificial Intelligence & Data Science Project"
)