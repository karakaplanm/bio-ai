from Bio import Entrez
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

# Download required tokenizer
nltk.download("punkt")

# Set your email for Entrez API usage
Entrez.email = "student@example.com"

def search_pubmed(query, max_results=40):
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
    record = Entrez.read(handle)
    handle.close()
    return record["IdList"]

def fetch_abstracts(pmids):
    if not pmids:
        return []

    handle = Entrez.efetch(
        db="pubmed",
        id=",".join(pmids),
        rettype="abstract",
        retmode="text"
    )

    data = handle.read()
    handle.close()

    abstracts = [a.strip() for a in data.split("\n\n") if a.strip()]
    return abstracts


print("Retrieving epigenetics abstracts from PubMed...")

cancer_query = "epigenetics AND DNA methylation AND cancer"
noncancer_query = "epigenetics AND DNA methylation NOT cancer"

cancer_pmids = search_pubmed(cancer_query)
noncancer_pmids = search_pubmed(noncancer_query)

cancer_abstracts = fetch_abstracts(cancer_pmids)
noncancer_abstracts = fetch_abstracts(noncancer_pmids)

texts = cancer_abstracts + noncancer_abstracts
labels = [1] * len(cancer_abstracts) + [0] * len(noncancer_abstracts)

print(f"Total abstracts collected: {len(texts)}")

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(texts)

X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2)

model = MultinomialNB()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nClassification Performance:")
print(classification_report(y_test, predictions))
