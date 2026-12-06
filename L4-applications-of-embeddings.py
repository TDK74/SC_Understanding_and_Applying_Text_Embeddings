import pickle
import time
import matplotlib.pyplot as plt
import mplcursors
import numpy as np
import pandas as pd
import vertexai

from google.cloud import bigquery
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from vertexai.language_models import TextEmbeddingModel
from utils import authenticate, clusters_2D, encode_text_to_embedding_batched


# %%
credentials, PROJECT_ID = authenticate()

# %%
REGION = 'us-central1'

# %%
vertexai.init(project = PROJECT_ID,
              location = REGION,
              credentials = credentials)

# %%
def run_bq_query(sql):
    bq_client = bigquery.Client(project = PROJECT_ID,
                                credentials = credentials)

    job_config = bigquery.QueryJobConfig(dry_run = True,
                                         use_query_cache = False)
    bq_client.query(sql, job_config = job_config)

    job_config = bigquery.QueryJobConfig()
    client_result = bq_client.query(sql,
                                    job_config = job_config)

    job_id = client_result.job_id

    df = client_result.result().to_arrow().to_pandas()
    print(f"Finished job_id: {job_id}")

    return df

# %%
language_list = ["python", "html", "r", "css"]

# %%
so_df = pd.DataFrame()

for language in language_list:

    print(f"generating {language} dataframe")

    query = f"""
    SELECT
        CONCAT(q.title, q.body) as input_text,
        a.body AS output_text
    FROM
        `bigquery-public-data.stackoverflow.posts_questions` q
    JOIN
        `bigquery-public-data.stackoverflow.posts_answers` a
    ON
        q.accepted_answer_id = a.id
    WHERE
        q.accepted_answer_id IS NOT NULL AND
        REGEXP_CONTAINS(q.tags, "{language}") AND
        a.creation_date >= "2020-01-01"
    LIMIT
        500
    """


    language_df = run_bq_query(query)
    language_df["category"] = language
    so_df = pd.concat([so_df, language_df],
                      ignore_index = True)

# %%
so_df = pd.read_csv('so_database_app.csv')

# %%
so_df

# %%
model = TextEmbeddingModel.from_pretrained(
    "textembedding-gecko@001")

# %%
def generate_batches(sentences, batch_size = 5):
    for i in range(0, len(sentences), batch_size):
        yield sentences[i : i + batch_size]

# %%
so_questions = so_df[0 : 200].input_text.tolist()
batches = generate_batches(sentences = so_questions)

# %%
batch = next(batches)
len(batch)

# %%
def encode_texts_to_embeddings(sentences):
    try:
        embeddings = model.get_embeddings(sentences)
        return [embedding.values for embedding in embeddings]

    except Exception:
        return [None for _ in range(len(sentences))]

# %%
batch_embeddings = encode_texts_to_embeddings(batch)

# %%
f"{len(batch_embeddings)} embeddings of size \
{len(batch_embeddings[0])}"

# %%
so_questions = so_df.input_text.tolist()
question_embeddings = encode_text_to_embedding_batched(
                            sentences=so_questions,
                            api_calls_per_second = 20/60,
                            batch_size = 5)

# %%
so_df = pd.read_csv('so_database_app.csv')
so_questions = so_df.input_text.tolist()
so_df.head()

# %%
with open('question_embeddings_app.pkl', 'rb') as file:
    question_embeddings = pickle.load(file)

# %%
print("Shape: " + str(question_embeddings.shape))
print(question_embeddings)

# %%
clustering_dataset = question_embeddings[ : 1000]

# %%
n_clusters = 2
kmeans = KMeans(n_clusters = n_clusters,
                random_state = 0,
                n_init = 'auto').fit(clustering_dataset)

# %%
kmeans_labels = kmeans.labels_

# %%
PCA_model = PCA(n_components = 2)
PCA_model.fit(clustering_dataset)
new_values = PCA_model.transform(clustering_dataset)

# %%
clusters_2D(x_values = new_values[ : , 0], y_values = new_values[ : , 1],
            labels = so_df[ : 1000], kmeans_labels = kmeans_labels)

# %%
input_text = """I am making cookies but don't
                remember the correct ingredient proportions.
                I have been unable to find
                anything on the web."""

# %%
emb = model.get_embeddings([input_text])[0].values

# %%
embeddings_l = question_embeddings.tolist()
embeddings_l.append(emb)

# %%
embeddings_array = np.array(embeddings_l)

# %%
print("Shape: " + str(embeddings_array.shape))
print(embeddings_array)

# %%
so_df = pd.read_csv('so_database_app.csv')
new_row = pd.Series([input_text, None, "baking"],
                    index=so_df.columns)
so_df.loc[len(so_df) + 1] = new_row
so_df.tail()

# %%
clf = IsolationForest(contamination = 0.005,
                      random_state = 2)

# %%
preds = clf.fit_predict(embeddings_array)

print(f"{len(preds)} predictions. Set of possible values: {set(preds)}")

# %%
so_df.loc[preds == -1]

# %%
so_df = so_df.drop(so_df.index[-1])

# %%
so_df

# %%
so_df = pd.read_csv('so_database_app.csv')
X = question_embeddings
X.shape

# %%
y = so_df['category'].values
y.shape

# %%
X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size = 0.2,
                                                    random_state = 2)

# %%
clf = RandomForestClassifier(n_estimators = 200)

# %%
clf.fit(X_train, y_train)

# %%
y_pred = clf.predict(X_test)

# %%
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# %%
i = 2
label = so_df.loc[i, 'category']
question = so_df.loc[i, 'input_text']

question_embedding = model.get_embeddings([question])[0].values
pred = clf.predict([question_embedding])

print(f"For question {i}, the prediction is `{pred[0]}`")
print(f"The actual label is `{label}`")
print("The question text is:")
print("-" * 50)
print(question)
