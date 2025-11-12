## Ce travaille réalisée par AITLBIZ Kaoutar 
## Etudiante MASTER MDSIE
## ENS Marrakech

-------


## TP — Classification binaire avec NLP
**Objectif global**

Mettre en place une chaîne complète de traitement du texte pour classer automatiquement des messages selon deux catégories (ex. spam vs ham, positif vs négatif, fake vs real).
Le projet combine : prétraitement NLP, vectorisation, et modèles de machine learning.

## Partie 1 — Choix du jeu de données
**Objectif**

Sélectionner un jeu de données binaire contenant du texte étiqueté selon deux classes.

**Exemple de dataset Kaggle**

➡️ Spam-Ham Classifier Dataset



## Description des colonnes du dataset :

| Colonne   | Description |
|:----------|:-------------|
| **Message** | Texte du SMS ou de l’e-mail |
| **Category** | Label : `ham` = message normal, `spam` = message indésirable |




**AFFICHAGE**



<img width="739" height="190" alt="image" src="https://github.com/user-attachments/assets/824941c0-f355-450a-bc17-0608ac714a84" />

```python
import pandas as pd
df = pd.read_csv("spam.csv")
print(df.head())
print(df.shape)
```


**AFFICHAGE**



<img width="336" height="161" alt="image" src="https://github.com/user-attachments/assets/f8b7b0fc-fa0b-44b4-847c-b87eb7991402" />



--------






## Partie 2 — Prétraitement du texte
**Objectif**

Nettoyer et normaliser les textes avant vectorisation.

**Étapes de traitement**

Conversion en minuscules

Suppression de la ponctuation, chiffres et caractères spéciaux

Suppression des stopwords

Tokenisation des phrases en mots

Lemmatisation (réduction à la forme de base)

**Exemple de code**

```python
import re, nltk, spacy
from nltk.corpus import stopwords
nltk.download('stopwords')
nltk.download('punkt')
nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['Message'].apply(clean_text)
```






------





## Partie 3 — Vectorisation du texte
**Objectif**

Transformer les textes en vecteurs numériques exploitables par les modèles ML.

**Outils utilisés**

CountVectorizer → Bag of Words

TfidfVectorizer → Pondération par fréquence et rareté

**Exemple de code**

```python
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['Category'].map({'ham':0, 'spam':1}).values
```




-----





## Partie 4 — Séparation des données
**Objectif**

Diviser le jeu de données en :

80 % pour l’entraînement

20 % pour le test

**Exemple de code**

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```
**AFFICHAGE**



<img width="594" height="102" alt="image" src="https://github.com/user-attachments/assets/8b908a5c-a527-4282-b168-d640283b1ce0" />



-------




## Partie 5 — Entraînement des modèles
**Objectif**

Tester plusieurs modèles de classification.

**Algorithmes utilisés**

Naive Bayes

Logistic Regression

Random Forest

**Exemple de code**

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

models = {
    "NaiveBayes": MultinomialNB(),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=100)
}

for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"{name}: {scores.mean():.3f} ± {scores.std():.3f}")
```

**AFFICHAGE**


<img width="629" height="115" alt="image" src="https://github.com/user-attachments/assets/25c20c73-540a-4a10-9d90-e6d208557f61" />


--------



## Partie 6 — Évaluation du modèle
**Objectif**

Mesurer les performances sur l’ensemble de test.

**Exemple de code**


```python
from sklearn.metrics import classification_report, accuracy_score

best_model = LogisticRegression(max_iter=1000)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
```

**AFFICHAGE**


<img width="744" height="319" alt="image" src="https://github.com/user-attachments/assets/3953f663-e246-4e70-a3f6-63d0b1ae6b0a" />




---------


## 📘 Résumé du pipeline NLP

| Étape | Action | Bibliothèque |
|:------|:--------|:--------------|
| **1** | Importer le dataset | pandas |
| **2** | Nettoyer et normaliser le texte | re, nltk, spaCy |
| **3** | Vectoriser le texte (BoW, TF-IDF) | scikit-learn |
| **4** | Diviser les données train/test | scikit-learn |
| **5** | Entraîner plusieurs modèles | scikit-learn |
| **6** | Évaluer les performances | scikit-learn |



---------

## Conclusion

Ce TP montre comment transformer un texte brut en vecteurs numériques et entraîner un modèle capable de prédire une classe textuelle (ex. spam ou non).
Les étapes de prétraitement (nettoyage, tokenisation, lemmatisation) sont essentielles pour améliorer les performances.
