"""Digital Life and Happiness - a classification app built with Streamlit."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split

# ---------------------------------------------------------------- settings
DATA_PATH = Path(__file__).parent / "data" / "digital_addiction_happiness.csv"
SOURCE_URL = "https://doi.org/10.17632/6hhdxszm56.2"
RANDOM_STATE = 42

# The file uses short Turkish column names. These are their English meanings.
NAMES = {
    "Mutluluk": "Happiness score",
    "Fomo": "Fear of missing out",
    "Nevrotik": "Neuroticism",
    "Disdon": "Extraversion",
    "Acikfikir": "Openness",
    "Yumbas": "Agreeableness",
    "Durust": "Conscientiousness",
    "Mobba": "Smartphone addiction",
    "Oyba": "Gaming addiction",
    "Sosvirtol": "Social media: tolerance",
    "Sosvirco": "Social media: communication",
    "Sosvirpro": "Social media: problem",
    "Sosvirinfo": "Social media: information",
    "Target": "Target in the file",
}
SCORE = "Happiness score"
GAMING = "Gaming addiction"
EXTRAVERSION = "Extraversion"
PERSONALITY = ["Extraversion", "Conscientiousness", "Agreeableness", "Openness", "Neuroticism"]
DIGITAL = ["Fear of missing out", "Smartphone addiction", GAMING, "Social media: tolerance",
           "Social media: communication", "Social media: problem", "Social media: information"]
FEATURES = PERSONALITY + DIGITAL
PHONE_AND_SOCIAL = [name for name in DIGITAL if name.startswith(("Smartphone", "Social media"))]

TARGET = "Group"
CLASSES = ["Less happy", "Happier"]
COLORS = {"Less happy": "#D1495B", "Happier": "#2E86AB"}


# ------------------------------------------------------- data and model
@st.cache_data
def load_raw():
    return pd.read_csv(DATA_PATH).rename(columns=NAMES)


def label(score, cutoff):
    return pd.Series(np.where(score >= cutoff, "Happier", "Less happy"), index=score.index, name=TARGET)


@st.cache_data
def prepare(raw):
    """Remove duplicates, split, and learn the happiness cut-off from the training set only."""
    clean = raw.drop_duplicates()
    train_rows, test_rows = train_test_split(clean, test_size=0.2, random_state=RANDOM_STATE)
    cutoff = train_rows[SCORE].median()
    df = clean[FEATURES].assign(**{TARGET: label(clean[SCORE], cutoff)})
    return df, df.loc[train_rows.index], df.loc[test_rows.index], cutoff


@st.cache_resource
def train(train_df, test_df):
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=RANDOM_STATE)
    # cross-validation looks at the training set only
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, train_df[FEATURES], train_df[TARGET], cv=folds)
    model.fit(train_df[FEATURES], train_df[TARGET])

    actual, predicted = test_df[TARGET], model.predict(test_df[FEATURES])
    accuracy = accuracy_score(actual, predicted)
    return model, {
        "accuracy": accuracy,
        "error": 1 - accuracy,
        "recall": recall_score(actual, predicted, pos_label="Less happy"),
        "baseline": actual.value_counts(normalize=True).max(),
        "confusion": confusion_matrix(actual, predicted, labels=CLASSES),
        "cv": cv_scores.mean(),
    }


def to_levels(data):
    """Turn scores into groups with fixed limits, so nothing is learned from the data."""
    levels = pd.DataFrame(index=data.index)
    for column in data.columns:
        if column == GAMING:  # 0 is outside the 1-5 answer scale, so it gets its own group
            levels[column] = pd.cut(data[column], [-1, 0, 2.5, 5], labels=["No score", "Lower", "Higher"])
        else:
            levels[column] = pd.cut(data[column], [0, 2.5, 3.5, 5], labels=["Low", "Medium", "High"])
    return levels


def chi_squared_table(data, target):
    levels = to_levels(data)
    rows = []
    for column in levels.columns:
        counts = pd.crosstab(levels[column], target)
        chi2, p_value, dof, expected = chi2_contingency(counts, correction=False)
        # the target has 2 classes, so Cramer's V = sqrt(chi2 / n)
        rows.append([column, chi2, p_value, np.sqrt(chi2 / len(data)), expected.min()])
    table = pd.DataFrame(rows, columns=["Variable", "Chi-squared", "p-value", "Cramer's V",
                                        "Smallest expected count"])
    return table.sort_values("Cramer's V", ascending=False, ignore_index=True)


# ------------------------------------------------------------- helpers
def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def bar_chart(table, value, title):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(table, x=value, y="Variable", color="#2E86AB", ax=ax)
    ax.set(title=title, xlabel=value, ylabel="")
    show(fig)


def show_metrics():
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{results['accuracy']:.1%}")
    b.metric("Error rate", f"{results['error']:.1%}")
    c.metric("Recall", f"{results['recall']:.1%}", help="Share of the 'Less happy' students found")


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Digital Life and Happiness", page_icon="📱", layout="wide")
raw = load_raw()
df, train_df, test_df, cutoff = prepare(raw)
model, results = train(train_df, test_df)

st.title("📱 Digital Life and Happiness")
st.write("Can personality and digital habits tell us whether a student is in the happier or the "
         "less happy half of the group?")

with st.sidebar:
    st.header("Model performance")
    st.caption(f"Random Forest, measured on {len(test_df)} unseen test students")
    st.metric("Accuracy", f"{results['accuracy']:.1%}")
    st.metric("Error rate (1 - accuracy)", f"{results['error']:.1%}")
    st.metric("Recall (less happy students found)", f"{results['recall']:.1%}")
    st.info(f"Always choosing the larger class would be right for {results['baseline']:.1%} "
            "of the test students.")
    st.caption("This is a course project, not a psychological test or a diagnosis.")

tabs = st.tabs(["1 Data Overview", "2 Visualization", "3 Pre-processing",
                "4 Feature Importance", "5 Model", "6 Prediction"])

# --------------------------------------------------------------- Tab 1
with tabs[0]:
    left, right = st.columns([3, 2])
    with left:
        st.header("The problem")
        st.write(
            "Phones, games and social media are part of every student's day, and people often ask "
            "if they make us less happy. University counselling units could use this kind of model "
            "to plan digital wellbeing activities. It should not be used to label one person.")
        st.subheader("Why I chose this topic")
        st.write(
            "I am living in dormitory. And ı have lots of friends who have a phone addict. There are "
            "lots of student in my room. İn my observation, Everyone might say social media addict "
            "affect happines more than personalty type.")
        st.subheader("Dataset")
        st.markdown(
            f"**Digital Addiction Research Dataset**, Mendeley Data, version 2: "
            f"[{SOURCE_URL}]({SOURCE_URL})  \n"
            "Creators: H. Sarıca Keçeci, E. Kahya-Özyirmidokuz, L. Özbakır (2023). "
            "License: CC BY 4.0.  \n"
            "It was collected in Türkiye in a TÜBİTAK 1003 project. The file has no names or "
            "student numbers.")
        st.markdown(
            "- **Each row** is one undergraduate student.\n"
            f"- **Target:** `{TARGET}`, *Happier* or *Less happy*.\n"
            f"- **Predictors:** {len(FEATURES)} numeric test scores: {len(PERSONALITY)} personality "
            f"traits and {len(DIGITAL)} scores about digital habits.\n"
            "- **Tests:** Oxford Happiness Questionnaire, Five Factor Personality Scale, Fear of "
            "Missing Out Scale, Smartphone Addiction Scale and Social Media Addiction Scale.")
    with right:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(df, x=TARGET, order=CLASSES, hue=TARGET, palette=COLORS, legend=False, ax=ax)
        for bars in ax.containers:
            ax.bar_label(bars)
        ax.set(title="Class distribution of the target", xlabel="", ylabel="Number of students")
        ax.margins(y=0.1)
        show(fig)
        st.write("The two classes are almost equal, so accuracy is a fair measure here.")

    st.subheader("How the target was built")
    file_counts = raw["Target in the file"].value_counts()
    st.write(
        f"The file already has a target column, but {file_counts[1]} of {len(raw)} students are in "
        "one class. The source page says it was split at the median, but the values show a limit "
        "of about 2.5. With that column, a model that always gives the same answer would reach "
        f"{file_counts[1] / len(raw):.0%} accuracy.")
    st.write(
        f"So a new target was made from the happiness score: **{cutoff:.2f} or more is Happier**, "
        "below that is Less happy. This limit is the median of the training students. The "
        "happiness score and the old target are not used as predictors, because they contain the "
        "answer. 'Less happy' only means below the middle of this group, not unhappy.")

    st.subheader("Preview")
    st.write(f"Original file: **{raw.shape[0]} rows x {raw.shape[1]} columns**. After cleaning: "
             f"**{df.shape[0]} rows, {len(FEATURES)} predictors and 1 target**.")
    st.dataframe(df.head(10))
    st.caption("The file has short Turkish column names and no codebook, so the English names are "
               "our reading of them, e.g. Disdon (dışa dönüklük) = Extraversion. The gaming score "
               "is in the file but is not mentioned on the source page.")

    left, right = st.columns([2, 3])
    with left:
        st.subheader("Data types")
        st.dataframe(pd.DataFrame({"Type": df.dtypes.astype(str)}), height="content")
    with right:
        st.subheader("Summary")
        st.dataframe(df[FEATURES].describe().T.round(2), height="content")

# --------------------------------------------------------------- Tab 2
with tabs[1]:
    st.header("How do the two groups differ?")

    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(df, x=TARGET, y=EXTRAVERSION, order=CLASSES, hue=TARGET,
                    palette=COLORS, legend=False, ax=ax)
        ax.set(title="Extraversion by group", xlabel="", ylabel="Extraversion (1-5)")
        show(fig)
    with right:
        st.subheader("Box plot: extraversion")
        medians = df.groupby(TARGET)[EXTRAVERSION].median()
        st.write(
            f"The median is {medians['Happier']:.1f} for happier students and "
            f"{medians['Less happy']:.1f} for less happy students. The whole blue box is higher, so "
            "outgoing students are more often in the happier group. The boxes still overlap, so "
            "this variable helps but cannot separate the classes alone.")
        st.write(
            "**My comment:** there are 4 extreme value in my boxblot. they are not outgoing but they "
            "are also in the happier group. and it come to my words. not certain but clue")

    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df, x=GAMING, hue=TARGET, hue_order=CLASSES, palette=COLORS,
                     bins=np.arange(0, 5.5, 0.5), multiple="dodge", ax=ax)
        ax.set(title="Gaming addiction score by group", xlabel="Gaming addiction score",
               ylabel="Number of students")
        show(fig)
    with right:
        st.subheader("Histogram: gaming addiction")
        no_game = df[GAMING] == 0
        high_game = df[GAMING] > 2.5
        st.write(
            f"More than half of the students ({no_game.sum()}) have a score of 0, so the "
            "distribution is right-skewed. "
            f"{(df.loc[no_game, TARGET] == 'Happier').mean():.0%} of them are in the happier group, "
            f"but only {(df.loc[high_game, TARGET] == 'Happier').mean():.0%} of the students with a "
            "score above 2.5. The score can help the model, but it does not prove that games make "
            "people less happy.")

    left, right = st.columns([3, 2])
    with right:
        st.subheader("Scatter plot: choose two variables")
        x_axis = st.selectbox("Horizontal axis", FEATURES, index=FEATURES.index(EXTRAVERSION))
        y_axis = st.selectbox("Vertical axis", FEATURES, index=FEATURES.index("Conscientiousness"))
        st.write(
            "Each point is one student. With extraversion and conscientiousness, there are more "
            "happier students at the top right, where both scores are high. The colours are mixed "
            "almost everywhere, so this is a difficult classification problem.")
        if (x_axis, y_axis) != (EXTRAVERSION, "Conscientiousness"):
            st.caption("The text is about the default pair of variables.")
    with left:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(x=df[x_axis].to_numpy(), y=df[y_axis].to_numpy(), hue=df[TARGET].to_numpy(),
                        hue_order=CLASSES, palette=COLORS, alpha=0.5, s=28, ax=ax)
        ax.set(title="Two scores by group", xlabel=x_axis, ylabel=y_axis)
        ax.legend(title=TARGET)
        show(fig)

# --------------------------------------------------------------- Tab 3
with tabs[2]:
    st.header("Preparing the data")

    st.subheader("1. Missing values and duplicates")
    duplicates = raw[raw.duplicated(keep=False)]
    left, right = st.columns([2, 3])
    with left:
        st.dataframe(pd.DataFrame({
            "Before": [len(raw), int(raw.isna().sum().sum()), int(raw.duplicated().sum())],
            "After": [len(df), int(df.isna().sum().sum()), len(raw) - len(raw.drop_duplicates()) -
                      int(raw.duplicated().sum())],
        }, index=["Rows", "Missing values", "Repeated rows"]))
    with right:
        st.write(
            f"There are **no missing values**, so no imputation is needed. "
            f"{len(duplicates)} rows form {len(duplicates) // 2} identical pairs. The same answers "
            "in all 14 columns are very unlikely from two different students, so one row of each "
            "pair was removed. If a copy were in both the training and the test set, the test would "
            "be too easy.")

    st.subheader("2. Correlation analysis")
    left, right = st.columns([3, 2])
    corr = df[FEATURES].corr()
    with left:
        fig, ax = plt.subplots(figsize=(8, 6.5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                    annot_kws={"size": 7}, ax=ax)
        ax.set_title("Correlation of the predictors")
        show(fig)
    with right:
        st.write("**Before:** raw scores")
        st.dataframe(df[FEATURES].head(3))
        st.write(
            "**After:** the heatmap shows one clear block. The smartphone score and the social "
            "media scores rise together. The highest value is "
            f"{corr.loc['Social media: communication', 'Social media: problem']:.2f}, between "
            "social media communication and problem. Personality traits are only weakly related.")
        st.write(
            "**Decision:** all variables were kept. No pair is close to 1, and Random Forest still "
            "predicts well with related variables. They can share their importance, which matters "
            "in Tab 4.")

    st.subheader("3. Discretization")
    left, right = st.columns(2)
    shown = [EXTRAVERSION, GAMING]
    with left:
        st.write("**Before**")
        st.dataframe(df[shown].head(6))
    with right:
        st.write("**After**")
        st.dataframe(to_levels(df[shown]).head(6))
    st.write(
        "The chi-squared test in Tab 4 needs groups. Scores up to 2.5 are Low, up to 3.5 Medium and "
        "above that High. These limits come from the 1-5 answer scale and not from the data, so "
        "there is no leakage. A gaming score of 0 is outside that scale. It probably means that "
        "the student does not play, so it has its own group. The model uses the exact scores.")

    st.subheader("4. Scale check")
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(df[FEATURES].agg(["min", "max", "mean", "std"]).T.round(2), height="content")
    with right:
        st.write("Almost all scores go from about 1 to 5. Only gaming starts at 0. The scales are "
                 "already similar.")
        st.success("**Decision: no normalization.** The model is a Random Forest. Its trees split on "
                   "one variable at a time, so the scale does not matter. For kNN, scaling would "
                   "still be a good idea, because it uses distances.")

# --------------------------------------------------------------- Tab 4
with tabs[3]:
    st.header("Which variables matter most?")
    st.write(f"Both techniques use **only the {len(train_df)} training students**. Random Forest "
             "importance fits numeric scores and looks at all variables together. The chi-squared "
             "test looks at each grouped variable alone, so it is a good second opinion.")

    st.subheader("Random Forest importance")
    importance = (pd.DataFrame({"Variable": FEATURES, "Importance": model.feature_importances_})
                  .sort_values("Importance", ascending=False, ignore_index=True))
    left, right = st.columns([2, 3])
    left.dataframe(importance.style.format({"Importance": "{:.3f}"}), height="content")
    with right:
        bar_chart(importance, "Importance", "Random Forest importance (training set)")

    st.subheader("Chi-squared test")
    chi_table = chi_squared_table(train_df[FEATURES], train_df[TARGET])
    st.dataframe(chi_table.style.format({
        "Chi-squared": "{:.1f}", "p-value": "{:.2g}", "Cramer's V": "{:.3f}",
        "Smallest expected count": "{:.1f}"}), height="content")
    left, right = st.columns([3, 2])
    with left:
        bar_chart(chi_table, "Cramer's V", "Relationship with the target (training set)")
    right.write("Cramer's V turns chi-squared into a value from 0 (no relationship) to 1. When the "
               "smallest expected count is below 5, the p-value is only approximate.")

    st.subheader("Interpretation")
    st.markdown(
        "- Extraversion is first in both methods. The box plot in Tab 2 showed the same thing.\n"
        "- Conscientiousness, agreeableness and gaming are also in the top five of both methods, in "
        "a different order.\n"
        "- The smartphone and social media scores are weak. In the chi-squared test their p-values "
        "are above 0.05, so there is no clear relationship with the target.\n"
        "- The methods disagree about fear of missing out: it is fourth in Random Forest, almost equal "
        "to gaming, but not significant in chi-squared. Random Forest can give some importance to a numeric variable "
        "by chance, because it has many possible split points.\n"
        "- In this data, personality says more about happiness than phone use. This does not show "
        "what causes happiness.")
    st.subheader("My opinion")
    st.write(
        "Yes. Result is satisfied me. Because either sad or happy people use phone in this years. "
        "Phone is part of our life. İt can not show us which user is happier.")
    st.write("All 12 variables were kept, because the list is short and choosing features again and "
             "again on a small dataset can overfit.")

# --------------------------------------------------------------- Tab 5
with tabs[4]:
    st.header("Random Forest classifier")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Why Random Forest?")
        st.write(
            "It does not need scaling, it can use combinations of scores, and it gives the feature "
            "importance for Tab 4. kNN uses distances, so weak variables would count as much as the "
            "useful ones.")
        st.subheader("How it was trained")
        st.markdown(
            f"- **Split:** 80% training ({len(train_df)} students), 20% test ({len(test_df)} "
            "students), `random_state=42`.\n"
            f"- **No leakage:** the happiness limit ({cutoff:.2f}) is the median of the training set "
            "and is used unchanged for the test set. Importance and chi-squared also use the "
            "training set only.\n"
            "- **Normalization:** not needed (see Tab 3). There is also no imputation or encoding, "
            "so no other step learns from the data.\n"
            "- **Settings:** 300 trees, and at least 3 students in each leaf to reduce overfitting. "
            "They were not changed after seeing the test result.")
    with right:
        st.subheader("Test results")
        show_metrics()
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(results["confusion"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
        ax.set(title="Confusion matrix (test set)", xlabel="Predicted", ylabel="Actual")
        show(fig)

    found, missed = results["confusion"][0]
    st.subheader("How good is it?")
    st.write(
        f"The model is right for {results['accuracy']:.1%} of the test students. Always choosing the "
        f"larger class gives {results['baseline']:.1%}, so the model is better than guessing, but "
        f"not strong. It found {found} of {found + missed} less happy students.")
    st.write(
        f"Cross-validation inside the training set gave a higher average, {results['cv']:.1%}. The "
        f"test set has only {len(test_df)} students, so one student changes the accuracy by about "
        "1 point and the result depends on who is in it. The test result is the one to report, "
        "because the model has never seen those students.")
    st.warning(
        "Limitations: all scores come from students' own answers, the group is small, and happiness "
        "also depends on things that are not in the data, such as health, money and family. "
        "A prediction for one person is often wrong.")
    st.write("**What could make it better?** ı think Screen time is crutical thing in this "
             "situation. because there are differences between 2 hours user and 9 hours user.")

# --------------------------------------------------------------- Tab 6
with tabs[5]:
    st.header("Try the model")
    st.write("Enter average test scores from 1 (low) to 5 (high). The starting values are the medians "
             "of the training students.")
    form_column, result_column = st.columns([3, 2])
    medians = train_df[FEATURES].median()
    with form_column, st.form("prediction"):
        answers = {}
        left, right = st.columns(2)
        with left:
            st.write("**Personality**")
            for name in PERSONALITY:
                answers[name] = st.slider(name, 1.0, 5.0, round(float(medians[name]), 1), 0.1)
        with right:
            st.write("**Digital habits**")
            plays = st.selectbox("Plays digital games", ["No", "Yes"])
            game_score = st.slider("Gaming addiction (used only if Yes)", 1.0, 5.0, 2.0, 0.1)
            for name in DIGITAL:
                if name != GAMING:
                    answers[name] = st.slider(name, 1.0, 5.0, round(float(medians[name]), 1), 0.1)
        submitted = st.form_submit_button("Predict", type="primary")

    with result_column:
        st.subheader("Result")
        if submitted:
            answers[GAMING] = game_score if plays == "Yes" else 0.0  # same coding as in the data
            student = pd.DataFrame([answers])[FEATURES]
            prediction = model.predict(student)[0]
            probability = dict(zip(model.classes_, model.predict_proba(student)[0]))
            if prediction == "Happier":
                st.success("### Prediction: Happier group")
            else:
                st.warning("### Prediction: Less happy group")
            for name in CLASSES:
                st.progress(float(probability[name]), text=f"{name}: {probability[name]:.0%}")
            st.caption("The percentages are the average vote of the trees.")
        else:
            st.write("Fill in the form and click **Predict**.")
        st.divider()
        st.write("**How reliable is this?** (test set)")
        show_metrics()
        st.caption(f"About {results['error'] * 10:.0f} of 10 predictions are wrong. This is not a "
                   "diagnosis. If you feel low for a long time, please talk to your university's "
                   "counselling unit or a doctor.")

    st.subheader("Example tests")
    examples = {
        "All scores at the median, no games": {},
        "Extraversion = 1": {EXTRAVERSION: 1.0},
        "Extraversion = 5": {EXTRAVERSION: 5.0},
        "Conscientiousness = 1": {"Conscientiousness": 1.0},
        "Conscientiousness = 5": {"Conscientiousness": 5.0},
        "Smartphone and all social media scores = 1": dict.fromkeys(PHONE_AND_SOCIAL, 1.0),
        "Smartphone and all social media scores = 5": dict.fromkeys(PHONE_AND_SOCIAL, 5.0),
        "Gaming addiction = 4.5": {GAMING: 4.5},
    }
    start = medians.round(1).to_dict() | {GAMING: 0.0}
    tests = pd.DataFrame([start | change for change in examples.values()])[FEATURES]
    happier = model.predict_proba(tests)[:, list(model.classes_).index("Happier")]
    st.dataframe(pd.DataFrame({
        "Changed value": list(examples), "Prediction": model.predict(tests),
        "Happier": [f"{value:.0%}" for value in happier]}), hide_index=True)
    st.write(
        "Each row changes only the scores in the first column. The other scores stay at the median.")
    st.write(
        "**My comment:** Phone and Social media addiction did not change any result. this is our "
        "unexpected result.anyone would not say that right now. Because there is a norm in public. "
        '"Who is more spend time with one . that shows he/she sad".extraversion and '
        "responsiblities affected lots of thing. they are our main variables. they provide us clue "
        "but not exact result.")
