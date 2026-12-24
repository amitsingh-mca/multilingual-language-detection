# 🌐 Multilingual Language Detection (NLP)

A machine learning project that predicts the language of a given text. It supports **22 languages**, using `CountVectorizer` for features, `Multinomial Naive Bayes` for classification and `Streamlit` for the web app.

## Features
- Detects 22 languages from typed text
- Shows character count, word count and matched features
- Loads the saved model, so the app does not retrain

## Supported languages
Arabic, Chinese, Dutch, English, Estonian, French, Hindi, Indonesian, Japanese, Korean, Latin, Persian, Portuguese, Pushto, Romanian, Russian, Spanish, Swedish, Tamil, Thai, Turkish, Urdu

(The dataset and model use the label spelling `Portugese`.)

## Dataset
`language.csv` has two columns, `Text` and `language`: 22,000 rows, 1,000 per language. After removing duplicate texts, 21,858 rows remain.

## Workflow
1. Load and explore the data
2. Strip whitespace, remove empty and duplicate texts
3. Stratified 67:33 train-test split (`random_state=42`): 14,644 train, 7,214 test
4. Convert text to word counts with `CountVectorizer` (209,941 features), fitted on training data only
5. Train `MultinomialNB`
6. Evaluate, then save the model and vectorizer with `joblib`

## Results
| Metric | Score |
|---|---|
| Test accuracy | 95.69% |
| Train accuracy | 98.40% |
| Macro F1 | 0.957 |

Arabic has an F1-score of 1.00. The weakest classes are Japanese (0.74), Chinese (0.80) and English (0.81).

### Extra check with handwritten samples
`test_languages.py` holds 3 sentences and 3 short phrases per language.

| Input type | Correct |
|---|---|
| Full sentences | 63 / 66 |
| Short phrases | 48 / 66 |

## Known limitations
- **Japanese and Chinese:** the default tokenizer relies on spaces and punctuation to separate words, which these scripts do not use between words. Japanese test recall is only 59.4%.
- **Unknown words:** if no word matches the vocabulary, the model still returns a label (Chinese in our tests), even for input such as `12345`.
- **Short text** is less reliable than full sentences.
- The model always picks one of the 22 languages.

## Future improvements
- Use character n-grams. In an experiment on the same split, `CountVectorizer(analyzer='char', ngram_range=(1, 3))` reached **97.84%** accuracy, 98.5% Japanese recall and 62/66 on short phrases. The saved model does not use this yet.
- Show a warning when no features match
- Show prediction probabilities

## Project structure
```
├── app.py                # Streamlit app
├── project_file.ipynb    # Training and evaluation notebook
├── language.csv          # Dataset
├── language_model.pkl    # Trained model
├── vectorizer.pkl        # Fitted vectorizer
├── test_languages.py     # Sample sentences for manual testing
└── requirements.txt      # Dependencies
```

## How to run
```bash
git clone https://github.com/amitsingh-mca/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
pip install scikit-learn==1.10.0   # version used to save the model
streamlit run app.py
```

## Tech stack
Python, Pandas, NumPy, Matplotlib, scikit-learn, Joblib, Streamlit

## Author
**Amit Singh**, MCA student
- GitHub: [amitsingh-mca](https://github.com/amitsingh-mca)
- Email: amitsingh14082002@gmail.com
- LinkedIn: [Amit Singh](https://www.linkedin.com/in/amit-singh-81b5a02a4)
