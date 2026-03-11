# Comments Classification

Machine learning model that classifies user comments as **toxic or non-toxic** using the Wikishop dataset.  
The best model (Logistic Regression) achieves **F1 = 0.79** on the test set, exceeding the 0.75 threshold.

## Problem Statement

### Business Context
Classify user comments from an online store as positive or negative to enable automated content moderation and improve user experience.

### ML Objective
Given a labeled dataset of user comments from the Wikishop online store, train a classification model to distinguish toxic comments from non-toxic ones. The model's F1 score must be at least 0.75.

### Approach
Use TF-IDF text vectorization with a custom Scikit-Learn preprocessing pipeline, then compare Naive Bayes, Logistic Regression, and CatBoost classifiers via GridSearchCV.


## Project Structure

```
comments_class/
├── data/                           # Data files (not included in repo)
│   └── toxic_comments.csv          # Labeled user comments
├── main_comments_class.ipynb       # Main analysis notebook
├── requirements.txt                # Python dependencies
├── .gitignore
└── README.md
```


## Libraries

| Library | Purpose |
|---------|---------|
| **Pandas** | Data manipulation |
| **NumPy** | Numerical computations |
| **Matplotlib** | Data visualization |
| **Scikit-Learn** | ML pipelines, TF-IDF, models, metrics |
| **SciPy** | Statistical utilities |
| **CatBoost** | Gradient boosting classifier |
| **NLTK** | Text preprocessing (tokenization, lemmatization, stop words) |


## Data

The dataset is used for educational purposes only.

### Download Links

**Toxic Comments Dataset:**
- Hosted at: `https://code.s3.yandex.net/datasets/toxic_comments.csv`
- The notebook automatically downloads the data if it is not found locally
- ~159,000 labeled user comments

Place downloaded data into the `./data` directory (or let the notebook download it automatically).

### Dataset Structure

| Column | Description |
|--------|-------------|
| `text` | Text content of the user comment |
| `toxic` | Binary label: 1 = toxic, 0 = non-toxic |

### Class Distribution

| Class | Share |
|-------|-------|
| Non-toxic (toxic=0) | ~89.8% |
| Toxic (toxic=1) | ~10.2% |


## Quick Start

1. Clone the repository
   ```bash
   git clone https://github.com/iuliia-kuznetsova/comments_class.git
   cd comments_class
   ```

2. Create virtual environment
   ```bash
   python -m venv venv_comments
   ```

3. Activate virtual environment
   
   Linux/Mac:
   ```bash
   source venv_comments/bin/activate
   ```
   
   Windows:
   ```bash
   .\venv_comments\Scripts\activate
   ```

4. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

5. Run the notebook
   - Open `main_comments_class.ipynb`
   - Select `venv_comments` as the kernel
   - Run all cells


## Approach

1. **Data Loading & Exploration**
   - Load ~159,000 labeled comments (text + toxic flag)
   - Analyze class distribution — significant imbalance (~10% toxic)

2. **Text Preprocessing**
   - Custom Scikit-Learn `TextPreprocessing` transformer class
   - Remove non-alphabetic characters, convert to lowercase
   - Tokenize, remove English stop words, lemmatize (WordNet)
   - Store cleaned text in a new `text_preprocessed` column

3. **Feature Extraction**
   - TF-IDF vectorization with tunable `max_df` and `ngram_range`

4. **Model Training & Selection**
   - **Complement Naive Bayes** — baseline model
   - **Logistic Regression** — linear model with regularization tuning
   - **CatBoost Classifier** — gradient boosting model
   - All models trained via `GridSearchCV` (3-fold CV, F1 scoring)
   - Stratified train/test split (80%/20%)

5. **Evaluation**
   - Compare models by F1, precision, recall, and confusion matrix
   - Select the best model based on F1 and recall for the toxic class


## Results

| Model | Validation F1 | Test F1 | Precision | Recall |
|-------|--------------|---------|-----------|--------|
| Complement Naive Bayes | 0.60 | 0.62 | 0.80 | 0.50 |
| **Logistic Regression** | **0.78** | **0.79** | **0.82** | **0.77** |
| CatBoost Classifier | 0.81 | 0.76 | 0.91 | 0.65 |

**Best model: Logistic Regression** — selected for its superior recall (0.77), meaning it better identifies toxic comments. While CatBoost achieved higher precision, its lower recall means more toxic comments go undetected, which is worse for the moderation use case.


## Further Improvements

The project is done for educational purposes. For further development, these steps may be considered:
- Address class imbalance with oversampling (SMOTE), class weights, or threshold tuning;
- Experiment with word embeddings (Word2Vec, FastText) instead of TF-IDF;
- Try transformer-based models (BERT) for richer text representation;
- Expand hyperparameter search space and use RandomizedSearchCV for faster exploration;
- Implement ensemble methods combining multiple classifiers.


## Author

**Iuliia Kuznetsova**  
January 2024
