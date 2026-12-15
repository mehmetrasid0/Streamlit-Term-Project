# Digital Life and Happiness

- **Name:** Mehmet Raşid Ünlüel
- **Student number:** 0515230018
- **Course:** Programming for Data Science, Term Project
- **App:** https://app-term-project-ygc7bth7uofvdtnkfjdb6n.streamlit.app/

This Streamlit app predicts if a university student is in the happier or the less happy half of a group. It uses personality scores and scores about phone, game and social media use. You can look at the data, see which variables are important, and try the model with your own values.

This is a course project, not a psychological test or a diagnosis.

## Dataset

**Digital Addiction Research Dataset**, Mendeley Data, version 2
https://doi.org/10.17632/6hhdxszm56.2 (license: CC BY 4.0)

- It has answers from 497 undergraduate students in Türkiye. It was collected in a TÜBİTAK 1003 project. Each row is one student.
- There are 12 numeric predictors: 5 personality scores and 7 scores about digital habits.
- The original Excel file was saved as CSV. The values were not changed.
- The app removes 2 repeated rows, so 495 students are left.

**About the target:** The file has its own target column, but 459 of 497 students are in the same class. The app does not use it. It makes two almost equal groups from the happiness score. The limit is the median of the training students (3.45). The happiness score itself is not a predictor.

## Results

The model is a Random Forest. 80% of the data (396 students) is for training and 20% (99 students) is for testing.

| Measure | Value |
|---|---|
| Accuracy | 62.6% |
| Error rate | 37.4% |
| Recall for Less happy | 56.2% |
| Always choosing the larger class | 51.5% |

The model is better than guessing, but it is not strong. Cross-validation inside the training set gave about 75%, but the test result is the one to report. The test set is small, so the result can change with a different split.

## How to run it

It was tested with Python 3.12.

    pip install -r requirements.txt
    streamlit run app.py

## References

- Sarıca Keçeci, H., Kahya-Özyirmidokuz, E., & Özbakır, L. (2023). *Digital Addiction Research Dataset* (Version 2) [Dataset]. Mendeley Data. https://doi.org/10.17632/6hhdxszm56.2
- Streamlit documentation: https://docs.streamlit.io
- scikit-learn documentation: https://scikit-learn.org/stable/

## AI Use Statement

- **Tool:** Claude (Claude Code, Anthropic).
- **What it did:** It searched for datasets, planned the project, and wrote the code in `app.py`, the other explanations in the app and this README.
- **What I did:** I chose the area (psychological tests done in Türkiye) and approved this dataset from the suggestions. I wrote the texts under "Why I chose this topic", "My opinion", "What could make it better?" and "My comment" myself.
- **How the output was checked:** Claude ran the app, tested the prediction form with different inputs, and looked at every tab.
- **My own checks:** I deployed the app, read the results of the example tests that Claude ran, and wrote my comments about them.
