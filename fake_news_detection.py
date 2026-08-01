# %% [markdown]
# # Project: Fake News Detection Using NLP
# **Goal:** Build a Natural Language Processing (NLP) model to classify news articles as fake or real.
# **Methodology:** Text cleaning and preprocessing, TF-IDF vectorization, and training classification models (Logistic Regression and Support Vector Classifier).

# %%
# Import necessary libraries
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.stem import PorterStemmer

# Set aesthetics
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# %% [markdown]
# ## 1. Load the Dataset
# We use a standard public dataset `fake_or_real_news.csv` hosted on GitHub.
# In case of network errors, we will fallback to generating synthetic news articles (with distinct vocabularies for real and fake articles) to make the code run seamlessly.

# %%
DATA_URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"

def load_news_data():
    try:
        print("Attempting to download Fake News dataset from GitHub raw source...")
        df = pd.read_csv(DATA_URL)
        print(f"Successfully loaded dataset with shape: {df.shape}")
        # Keep only necessary columns
        df = df[['title', 'text', 'label']]
        return df
    except Exception as e:
        print(f"Could not download dataset: {e}")
        print("Generating a synthetic fallback dataset for demonstration...")
        
        # Lists of real and fake keywords/headlines
        real_titles = [
            "Congress passes new infrastructure investment bill",
            "Scientists discover water ice deposits on Mars surface",
            "Local library hosts free technology workshop for seniors",
            "Global markets rally amid positive economic forecast",
            "Health officials approve new vaccine for seasonal flu",
            "State university opens state-of-the-art research lab",
            "City council votes to expand public transit network",
            "New study links Mediterranean diet to heart health",
            "Archaeologists uncover ancient city ruins in Greece",
            "Renewable energy production hits record high this year"
        ]
        
        fake_titles = [
            "SHOCKING: Magic water cures cancer instantly, doctors furious",
            "Area 51 files leaked: Aliens have been running the Senate since 1980",
            "Billionaire secret society plans to replace coffee with mind-control serum",
            "Breaking: NASA admits moon landing was filmed in a Hollywood basement",
            "This simple vegetable will make you immortal - big pharma hates it",
            "Celebrity clone escaped from secret laboratory, sources say",
            "Government to install tracking chips in all toothbrushes by next month",
            "Mysterious giant sea monster captured near Florida coast",
            "Secret pyramid discovered under the ice of Antarctica",
            "Ancient scroll reveals the end of the world is scheduled for next Tuesday"
        ]
        
        real_bodies = [
            "The legislature has officially approved the bill after weeks of negotiations. The new law aims to modernize roads, bridges, and public transit systems across the nation. Funding will be allocated to state and local governments over the next five years. Economic analysts predict the project will create thousands of jobs.",
            "A team of international scientists has confirmed the presence of large water ice reservoirs beneath the Martian surface. Using advanced radar equipment on the latest orbital probe, the researchers mapped the sub-surface layers. This discovery has profound implications for future crewed missions to Mars.",
            "The community library will host a series of digital literacy workshops starting this Saturday. Designed specifically for senior citizens, the classes will cover basic computer operations, internet security, and staying connected with family. Registration is free and open to all local residents."
        ]
        
        fake_bodies = [
            "You will not believe this shocking revelation that the mainstream media is completely hiding! Independent researchers have discovered a secret formula that heals all human diseases within seconds. Doctors and pharmaceutical companies are panicking and trying to ban this simple water treatment.",
            "Top secret documents from a classified base have been leaked online today. Whistleblowers claim that extraterrestrial beings have negotiated a treaty with politicians and are actively drafting government policies behind closed doors. Share this before it gets deleted by the authorities!",
            "Insiders warn that a shadow government is executing a new plan to put micro-transmitters in everyday beverages. According to leaked schematics, the technology uses sound waves to influence decision-making processes. Stay safe and avoid all commercially prepared drinks."
        ]
        
        # Build synthetic dataset
        np.random.seed(42)
        n_samples = 400
        data_list = []
        for _ in range(n_samples):
            is_real = np.random.choice([True, False])
            if is_real:
                title = np.random.choice(real_titles) + " " + str(np.random.randint(100, 999))
                text = np.random.choice(real_bodies) + " Additionally, the official reports confirmed that the situation remains under control and standard procedures are being followed by local authorities."
                label = "REAL"
            else:
                title = np.random.choice(fake_titles) + "!!!"
                text = np.random.choice(fake_bodies) + " OMG!! The truth is out there, do not trust the official lies! Wake up people! Share this warning with everyone you know immediately!"
                label = "FAKE"
            data_list.append({'title': title, 'text': text, 'label': label})
            
        return pd.DataFrame(data_list)

df = load_news_data()

# %% [markdown]
# ## 2. Text Preprocessing
# To prepare text for machine learning, we need to clean it. 
# We implement a robust preprocessing function that:
# 1. Combines `title` and `text` into a single text block.
# 2. Converts text to lowercase.
# 3. Removes punctuation, digits, and special characters.
# 4. Removes English stopwords (with a hardcoded fallback to ensure offline reliability).
# 5. Applies stemming using Porter Stemmer to reduce words to their root form (e.g., "running", "runs" -> "run").

# %%
# Define a standard fallback list of English stopwords in case nltk download is unavailable
FALLBACK_STOPWORDS = set([
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
])

try:
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
except Exception:
    print("NLTK Stopwords download failed or unavailable. Using robust fallback list.")
    stop_words = FALLBACK_STOPWORDS

stemmer = PorterStemmer()

def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    # 1. Lowercase
    text = text.lower()
    # 2. Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    # 3. Tokenize by whitespace
    words = text.split()
    # 4. Remove stopwords and apply Porter Stemming
    cleaned_words = [stemmer.stem(word) for word in words if word not in stop_words]
    # 5. Join back into string
    return " ".join(cleaned_words)

# %%
print("Preprocessing dataset (combining title & text, cleaning, removing stopwords, and stemming)...")
# Combine Title and Text
df['combined_text'] = df['title'].fillna('') + " " + df['text'].fillna('')

# Apply preprocessing
df['cleaned_text'] = df['combined_text'].apply(preprocess_text)
print("Preprocessing complete!")

# Map target label to binary: FAKE = 1, REAL = 0
df['target'] = df['label'].map({'FAKE': 1, 'REAL': 0})

# Check class balance
class_distribution = df['target'].value_counts()
print("\nClass Distribution:")
print(class_distribution)

# %% [markdown]
# ## 3. Feature Extraction (TF-IDF Vectorization)
# TF-IDF (Term Frequency-Inverse Document Frequency) measures how important a word is to a document relative to the entire dataset. 
# We'll use scikit-learn's `TfidfVectorizer` to extract the top 5,000 unigrams and bigrams.

# %%
# Split features and labels
X = df['cleaned_text']
y = df['target']

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining articles: {X_train.shape[0]}")
print(f"Testing articles: {X_test.shape[0]}")

# Initialize TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# Fit on training data and transform both sets
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print(f"TF-IDF Feature matrix shape: {X_train_vectorized.shape}")

# %% [markdown]
# ## 4. Model Training & Comparison
# We will train two popular and highly performant classification models for NLP:
# 1. **Logistic Regression** (baseline, fast, highly interpretable)
# 2. **Linear Support Vector Classifier (SVM)** (typically very effective for high-dimensional text data)

# %%
# 1. Logistic Regression
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_vectorized, y_train)
y_pred_lr = lr_model.predict(X_test)

# 2. Linear SVM
svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_vectorized, y_train)
y_pred_svm = svm_model.predict(X_test)

# %% [markdown]
# ## 5. Model Evaluation
# We evaluate accuracy and review the precision, recall, and F1-score for both models.

# %%
print("\n" + "="*50)
print("LOGISTIC REGRESSION RESULTS:")
print("="*50)
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr) * 100:.2f}%")
print(classification_report(y_test, y_pred_lr, target_names=['REAL', 'FAKE']))

print("\n" + "="*50)
print("LINEAR SVM RESULTS:")
print("="*50)
print(f"Accuracy: {accuracy_score(y_test, y_pred_svm) * 100:.2f}%")
print(classification_report(y_test, y_pred_svm, target_names=['REAL', 'FAKE']))

# %% [markdown]
# ## 6. Visualizing Performance
# We will save the Confusion Matrices for both models.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression Confusion Matrix
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Purples', ax=axes[0],
            xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'])
axes[0].set_title('Logistic Regression Confusion Matrix')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# Linear SVM Confusion Matrix
cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
            xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'])
axes[1].set_title('Linear SVM Confusion Matrix')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('nlp_confusion_matrices.png', dpi=300)
plt.close()

print("\nEvaluation visualizations saved as 'nlp_confusion_matrices.png'.")

# %% [markdown]
# ## 7. Real-Time Prediction Sandbox
# Let's test the models with custom news headlines!

# %%
def predict_headline(headline):
    # Preprocess the sample headline
    cleaned_headline = preprocess_text(headline)
    # Vectorize
    vectorized_headline = vectorizer.transform([cleaned_headline])
    # Predict
    pred_lr = lr_model.predict(vectorized_headline)[0]
    pred_svm = svm_model.predict(vectorized_headline)[0]
    
    # Map predictions to labels
    label_map = {0: 'REAL', 1: 'FAKE'}
    
    print(f"\nHeadline: '{headline}'")
    print(f" -> Logistic Regression Prediction: {label_map[pred_lr]}")
    print(f" -> Linear SVM Prediction: {label_map[pred_svm]}")

# Test with a realistic and a sensational fake headline
predict_headline("Global inflation rates ease down to 2.4% following central bank rate cuts")
predict_headline("SHOCKING: Secret potion containing space rocks discovered to make you read minds instantly")
