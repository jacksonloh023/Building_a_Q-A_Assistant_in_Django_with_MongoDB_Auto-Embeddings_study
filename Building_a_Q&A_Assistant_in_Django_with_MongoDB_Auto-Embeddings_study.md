# Build a Q&A assistant with Django and MongoDB auto-embeddings

This independent write-up is intended for personal study and non-commercial use only.

Based on Afi Gbadago’s DataCamp tutorial, published November 17, 2026. I read the public DataCamp edition on November 29, 2026. [Original tutorial](https://www.datacamp.com/tutorial/mongodb-auto-embeddings)

## 1. What problem does this solve?

A library visitor asks, “How can I reserve a quiet space?” The handbook says “Book a silent study room online.” A keyword search can miss the page because the visitor used different words. **Semantic search** ranks text by how closely it relates to the meaning of a question. An **embedding** is a list of numbers, also called a vector, that an embedding model produces from text. Searching nearby vectors can surface a relevant passage even when its wording differs from the question.

**Django** is a Python web framework. It receives the question and presents results. **MongoDB Atlas** is MongoDB’s managed database service. A **vector search index** is a structure built to find nearby vectors efficiently. With **automated embedding**, Atlas generates the vectors for a chosen text field, updates them in the background, and embeds each question at search time. This saves you from writing and maintaining a separate process for those jobs. [MongoDB Automated Embedding](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/)

| Start with | When it fits |
| --- | --- |
| Semantic search | People ask about policies in everyday language and need the relevant passage or source. |
| Exact lookup or a filter | The input is a known ID, date, or other field that must match exactly. |
| A direct calculation or database query | The question asks for a count, total, or other result that needs structured data and precise rules. |

A result can be related and still leave the question unanswered. When a source lacks the relevant fact, show that gap. For documents that change often, account for the time between saving text and making it searchable by its new meaning.

## 2. Follow a document and a question through the system

The article builds **retrieval**, the step that finds the passages. **Retrieval-augmented generation (RAG)** adds a second step that sends those passages and the question to a **large language model (LLM)** to write an answer. The article’s runnable command prints ranked records. The lab below adds a small answer stub, a deterministic replacement for a real model call. [DataCamp tutorial](https://www.datacamp.com/tutorial/mongodb-auto-embeddings) · [OpenAI retrieval guide](https://developers.openai.com/api/docs/guides/retrieval#synthesizing-responses)

| Step | Input | Output |
| --- | --- | --- |
| 1. Ingest, or load, the documents | Source ID, title, text, and source reference | A record in a MongoDB **collection**, a group of related records. Django’s **object-relational mapper (ORM)** lets Python code save records through a model class. Use a stable key so rerunning an import updates the matching record. |
| 2. Create and populate a vector index | Collection, field (`passage`), index type (`autoEmbed`), and model (`voyage-4-lite`) | An index Atlas builds in the background. Once queryable, it can be used to retrieve indexed passages. |
| 3. Submit a question | Plain text, the index and field names, and a result limit | Atlas embeds the question with the index’s model. The `$vectorSearch` stage ranks candidate records. |
| 4. Return evidence | Ranked records | A list of document keys, titles, excerpts, source references, and similarity scores. A similarity score measures how close a match is in the search. Read the passage to verify that it answers the question. |
| 5. Optionally compose an answer | Question and retrieved passages | An answer with references, or a message that the passages provide insufficient evidence. |
| 6. Update a passage | The same record key and revised text | The database write completes first. Atlas refreshes the embedding asynchronously, meaning that work continues after the write returns. Search rankings may change once the index catches up. |

In Gbadago’s project, the embedded field is `abstract`. The importer reads records from the Federal Register API in pages, strips markup out of abstracts, skips empty ones, and uses each official document number as the stable key. [DataCamp tutorial](https://www.datacamp.com/tutorial/mongodb-auto-embeddings)

The `$project` stage selects the fields Django receives from MongoDB. Keeping the source reference in that list lets the reader trace a hit back to its origin. [MongoDB automated embedding mechanics](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/overview/) · [Vector index configuration](https://www.mongodb.com/docs/vector-search/indexes/vector-search-type/)

```mermaid
flowchart TD
    sourceDocs["Source documents and edits"] --> ingest["Django loads records"]
    ingest --> documents[("MongoDB collection")]
    documents --> embedDocs["Atlas embeds passages in the background"]
    embedDocs --> vectorIndex[("Vector search index")]
    question["User question"] --> djangoView["Django sends question text"]
    djangoView --> embedQuery["Atlas embeds the question"]
    embedQuery --> rank["Atlas ranks matches"]
    vectorIndex --> rank
    rank --> hits["Passages, scores, and sources"]
    hits -.-> answer["Optional answer with sources"]
    question -.-> answer
```

## 3. Work through a local example

The sample handbook is fictional. It contains a quiet-room booking page, a projector booking page, and a printing page. The script uses only the Python standard library and runs entirely offline. It stubs both parts that would otherwise call models. `toy_embedding()` maps hand-picked words to three binary features, and `mock_answer()` copies the strongest passage and its source. The local score counts shared features. Atlas uses its own scoring and a trained embedding model.

The reproducibility pin is **Python 3.12.11** with zero third-party packages. If you need that interpreter, `uv python install 3.12.11` installs a prebuilt copy when you have [uv](https://docs.astral.sh/uv/guides/install-python/). That one-time download requires internet access. You can then use `uv run --offline --no-project --python 3.12.11` in place of `python` in the local commands. [Python 3.12.11 release](https://www.python.org/downloads/release/python-31211/)

In PowerShell, create the lab folder and open the new file. Paste the Python block below into `library_qa.py` and save it.

```powershell
python --version
New-Item -ItemType Directory -Path library-qa-lab -Force | Out-Null
Set-Location library-qa-lab
notepad .\library_qa.py
```

```python
# library_qa.py
import argparse
import re


PASSAGES = (
    {
        "key": "ROOM-01",
        "title": "Study rooms",
        "passage": "Book a silent study room online up to seven days ahead.",
        "source": "Library handbook, study rooms",
    },
    {
        "key": "MEDIA-01",
        "title": "Projector loans",
        "passage": "Book a projector at the media desk.",
        "source": "Library handbook, media loans",
    },
    {
        "key": "PRINT-01",
        "title": "Printing",
        "passage": "Use the printer beside the help desk.",
        "source": "Library handbook, printing",
    },
)

FEATURE_WORDS = (
    {"book", "reserve"},     # booking
    {"quiet", "silent"},    # quiet
    {"print", "printer"},   # printing
)


def toy_embedding(text):
    words = set(re.findall(r"[a-z]+", text.lower()))
    return tuple(int(bool(words & synonyms)) for synonyms in FEATURE_WORDS)


def build_index(records):
    return [(record, toy_embedding(record["passage"])) for record in records]


def search(question, index):
    query_vector = toy_embedding(question)
    hits = []
    for record, vector in index:
        score = sum(query_bit * bit for query_bit, bit in zip(query_vector, vector))
        if score > 0:
            hits.append({**record, "score": score})
    return sorted(hits, key=lambda hit: (-hit["score"], hit["key"]))


def mock_answer(hits):
    if not hits:
        return "No supporting passage found."
    best = hits[0]
    return f"{best['passage']} [{best['key']}, {best['source']}]"


def main():
    parser = argparse.ArgumentParser(description="Search a fictional library handbook.")
    parser.add_argument("question")
    question = parser.parse_args().question
    hits = search(question, build_index(PASSAGES))
    print("Query vector:", toy_embedding(question))
    print("Hits:", ", ".join(f"{hit['key']}={hit['score']}" for hit in hits) or "(none)")
    print("Answer:", mock_answer(hits))


if __name__ == "__main__":
    main()
```

Run the script from the lab folder. The same command works in PowerShell and other shells with `python` on the path.

```sh
python library_qa.py "How can I reserve a quiet space?"
```

```text
Query vector: (1, 1, 0)
Hits: ROOM-01=2, MEDIA-01=1
Answer: Book a silent study room online up to seven days ahead. [ROOM-01, Library handbook, study rooms]
```

Read the vector from left to right as booking, quiet, and printing. The question activates booking (`reserve`) and quiet (`quiet`), so it gets `(1, 1, 0)`. `ROOM-01` activates the same features via `book` and `silent`. Multiply the matching positions and add them to get `1×1 + 1×1 + 0×0 = 2`. `MEDIA-01` shares only booking and scores `1`. `PRINT-01` shares zero features, so it drops out. The stub then copies the top passage and appends its source.

## 4. Evidence

| Label | What was checked | Result |
| --- | --- | --- |
| Author reported | Import and Atlas re-index demonstration | Gbadago shows 100 imported Federal Register records. After a text edit and background refresh, document `2026-16515` moved from rank 10 to rank 5 for the same query. [DataCamp tutorial](https://www.datacamp.com/tutorial/mongodb-auto-embeddings) |
| I ran this | Normal retrieval and source attribution on Python 3.12.11 | `ROOM-01=2` ranked first, ahead of `MEDIA-01=1`. The answer stub reproduced the top passage and cited `ROOM-01`. |
| I ran this | Unrecognized wording, alias fix, and the two exercise variants | The edge query returned zero hits initially. Adding the alias recovered `ROOM-01`. The printing query returned `PRINT-01`, and editing the booking window changed the cited text while preserving the rank. |
| I ran this | Atlas request shape and view logic with Python stubs | A blank query returned a stubbed `400`. A valid query sent the expected index, field and question to a fake collection and returned its source. |
| Not tested | Live Django-to-Atlas request, Federal Register ingestion, and indexing or refresh on Atlas | The hosted path needs a MongoDB Atlas deployment. The local lab makes zero network requests. |
| Not tested | Real answer generation | The example uses `mock_answer()` in place of an LLM. |

## 5. Diagnose a misleading no-match result

Try wording that the local vocabulary has never seen.

```sh
python library_qa.py "Which areas are hushed?"
```

```text
Query vector: (0, 0, 0)
Hits: (none)
Answer: No supporting passage found.
```

The handbook contains a relevant quiet-room page. The all-zero vector shows that the stub failed to recognize `hushed`. Run “Which areas are quiet?” as a comparison. Then add `"hushed"` to the set `{"quiet", "silent"}` in `FEATURE_WORDS` and rerun the original query. It now yields `(0, 1, 0)` and `ROOM-01=1`. You can revert the alias change to repeat the exercise later.

With Atlas, collect a few alternative ways people ask each important question and record which source should appear near the top. If retrieval misses one, check the indexed field first. Is the relevant wording in that passage? Was the record recently edited? Use a query for a known passage to help distinguish an indexing problem from a ranking problem.

## 6. Build the same retrieval path in Django and Atlas

This optional build reuses the fictional data. It requires an Atlas deployment with Automated Embedding, a database user with write access to `library_qa` to seed the records, and your IP on the Atlas access list. The Atlas connection string includes credentials. Keep it in your terminal session and out of source files. Check your Atlas organization’s embedding allowance before starting. Indexing and queries consume it, and free tiers have rate limits. [MongoDB Django setup](https://www.mongodb.com/docs/languages/python/django-mongodb/v6.0/get-started/) · [Atlas embedding billing](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/billing/)

### Create the Django project

Run these commands in PowerShell from the lab directory with a native Windows Python 3.12.11. If you installed it with `uv`, you can use `uv venv --python 3.12.11 --seed .venv` for the virtual environment line. The three direct package versions are pinned. Django and its MongoDB backend use the same major and minor version (`6.0`). That combination requires Python 3.12 or later. [Django package](https://pypi.org/project/Django/6.0.10/) · [MongoDB backend package](https://pypi.org/project/django-mongodb-backend/6.0.4/) · [PyMongo package](https://pypi.org/project/pymongo/4.20.2/)

```powershell
New-Item -ItemType Directory -Path atlas-app | Out-Null
Copy-Item .\library_qa.py .\atlas-app\
Set-Location atlas-app
python -m venv .venv
$labPython = '.\.venv\Scripts\python.exe'
& $labPython -m pip install Django==6.0.10 django-mongodb-backend==6.0.4 pymongo==4.20.2
& $labPython -m django startproject library_site .
& $labPython -m django startapp handbook
$env:DJANGO_SECRET_KEY = & $labPython -c 'import secrets; print(secrets.token_urlsafe(48))'
$env:MONGODB_URI = [System.Net.NetworkCredential]::new('', (Read-Host -AsSecureString 'Atlas connection string')).Password
```

Replace `library_site/settings.py` with these development settings. The backend stores each Django model instance as a MongoDB record, and `ObjectIdAutoField` gives each record a MongoDB object ID.

```python
# library_site/settings.py
import os

SECRET_KEY = os.environ["DJANGO_SECRET_KEY"]
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]
ROOT_URLCONF = "library_site.urls"
INSTALLED_APPS = ["django_mongodb_backend", "handbook"]
DEFAULT_AUTO_FIELD = "django_mongodb_backend.fields.ObjectIdAutoField"

DATABASES = {
    "default": {
        "ENGINE": "django_mongodb_backend",
        "HOST": os.environ["MONGODB_URI"],
        "NAME": "library_qa",
    }
}
```

Replace `handbook/models.py` with the model. Its unique `key` keeps the room, media, and printing records distinct across repeated imports.

```python
# handbook/models.py
from django.db import models


class HandbookPassage(models.Model):
    key = models.CharField(max_length=24, unique=True)
    title = models.CharField(max_length=100)
    passage = models.TextField()
    source = models.CharField(max_length=150)

    class Meta:
        db_table = "handbook_passages"
```

Replace `library_site/urls.py` so `/search/` routes to a **view**, the Django function that handles the request and returns a response.

```python
# library_site/urls.py
from django.urls import path

from handbook.views import search_handbook

urlpatterns = [path("search/", search_handbook)]
```

Replace `handbook/views.py` with the view and retrieval code. **PyMongo** is the Python driver that sends the search to MongoDB. An aggregation **pipeline** is an ordered list of database stages. The first stage receives the question as text. The second keeps the fields shown in the search response. `numCandidates` bounds the pool considered in the approximate vector search, and `limit` caps the returned list. [MongoDB Automated Embedding query syntax](https://www.mongodb.com/docs/vector-search/crud-embeddings/automated-embedding/overview/) · [Django response objects](https://docs.djangoproject.com/en/6.0/ref/request-response/#jsonresponse-objects)

```python
# handbook/views.py
from functools import cache

from django.conf import settings
from django.http import JsonResponse
from django.views.decorators.http import require_GET
from pymongo import MongoClient

from .models import HandbookPassage


@cache
def handbook_collection():
    config = settings.DATABASES["default"]
    client = MongoClient(config["HOST"], serverSelectionTimeoutMS=5000)
    return client[config["NAME"]][HandbookPassage._meta.db_table]


def atlas_pipeline(question):
    return [
        {"$vectorSearch": {
            "index": "library_passages",
            "path": "passage",
            "query": question,
            "numCandidates": 60,
            "limit": 3,
        }},
        {"$project": {
            "_id": 0,
            "key": 1,
            "title": 1,
            "passage": 1,
            "source": 1,
            "score": {"$meta": "vectorSearchScore"},
        }},
    ]


@require_GET
def search_handbook(request):
    question = request.GET.get("q", "").strip()
    if not question:
        return JsonResponse({"error": "Provide a question in q."}, status=400)
    hits = list(handbook_collection().aggregate(atlas_pipeline(question)))
    return JsonResponse({"question": question, "hits": hits})
```

### Load and index the three records

Create `seed_library.py` next to `manage.py`. This imports the three sample passages through the ORM. A **migration** applies Django’s model changes to the database structure, including the unique key. The migration and the seed both run against Atlas.

```python
# seed_library.py
from handbook.models import HandbookPassage
from library_qa import PASSAGES


def seed():
    for record in PASSAGES:
        fields = {name: record[name] for name in ("title", "passage", "source")}
        HandbookPassage.objects.update_or_create(key=record["key"], defaults=fields)
    print(f"Handbook passages: {HandbookPassage.objects.count()}")
```

```powershell
& $labPython manage.py makemigrations handbook
& $labPython manage.py migrate
& $labPython manage.py shell -c 'from seed_library import seed; seed()'
```

In a fresh database, expect `Handbook passages: 3`. In Atlas, create a **Vector Search** index with **Automated Embedding** on `library_qa.handbook_passages`. Name it `library_passages`, enter this index definition in the JSON editor, and wait for the index to become queryable. [MongoDB index setup](https://www.mongodb.com/docs/vector-search/indexes/vector-search-type/) · [Index status reference](https://www.mongodb.com/docs/manual/reference/operator/aggregation/listsearchindexes/)

```json
{
  "fields": [
    {
      "type": "autoEmbed",
      "modality": "text",
      "path": "passage",
      "model": "voyage-4-lite"
    }
  ]
}
```

### Make a search request

Start Django from the same PowerShell session. The development server listens on your machine.

```powershell
& $labPython manage.py runserver 127.0.0.1:8000
```

In a second PowerShell session, send a question. The query string in the address uses `+` for spaces.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/search/?q=How+can+I+reserve+a+quiet+space' | ConvertTo-Json -Depth 5
```

Read `hits` in the JSON response and look for the `ROOM-01` passage and its source. Compare the actual rank and Atlas score with your expectation for that question. To try the refresh step, change `seven` to `three` in `library_qa.py`, run the seed command again, and check the passage after indexing catches up. Compare the returned wording and record ID before and after the edit.

## 7. How Codex can help you build and use it

Open the project folder in Codex. It can read the project files, explain the request path, help you edit the model or view, and run local checks with the tools you grant it. To make your project rules available on later tasks, add a root `AGENTS.md` with instructions such as “Run the offline handbook lab, check source IDs, and ask before making paid API calls.” Codex reads that guidance as project context. [Codex local repository workflow](https://learn.chatgpt.com/docs/codex/cli#work-against-your-local-repository) · [Codex project instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md#how-codex-discovers-guidance)

Try this prompt in the project folder after saving `library_qa.py`.

> Run the booking example and the hushed example. Explain how the question becomes a ranked list, point me to the code that chooses the source, and show the smallest change that makes the hushed query find the quiet-room page.

Updating a handbook page refreshes the evidence available to search. A model can read the retrieved passages as context for the current answer. **Fine-tuning** is a separate training process that adjusts a model’s parameters using training examples. Creating a MongoDB index does not train Codex. [OpenAI retrieval guide](https://developers.openai.com/api/docs/guides/retrieval#synthesizing-responses) · [OpenAI fine-tuning guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)

If you want Codex to look up live passages during a task, you can expose a search-only `search_handbook(question)` tool over **Model Context Protocol (MCP)**, a standard for connecting assistants to tools. Configure that connection in Codex and make the tool return record keys, excerpts, and source references. Use a database account with read-only access for this tool and enforce any document permissions in the service. Then you can ask Codex to look up policy wording and cite the source while it works on a change. [Codex MCP configuration](https://learn.chatgpt.com/docs/extend/mcp?surface=app#connect-codex-to-an-mcp-server)

## 8. Exercises and another use case

### Exercise 1. Predict a new result

Before running `python library_qa.py "Where can I print?"`, predict its vector, the first record, and its score.

<details>
<summary>Answer</summary>

`print` sets the third feature, so the question becomes `(0, 0, 1)`. `PRINT-01` contains `printer`, which sets the same feature. It is the only hit and scores `1`. The answer cites the handbook printing page.

</details>

### Exercise 2. Change a fact while keeping the record key

In `ROOM-01` replace `seven days` with `three days`. Run the original booking query again. Predict which parts of the output will change, and what extra step occurs in Atlas after the same record is saved.

<details>
<summary>Answer</summary>

The answer now says `three days`. `ROOM-01` stays first with a score of `2` because both feature words (`book` and `silent`) are still present. The local script rebuilds its index each time it runs. Atlas schedules the embedding refresh in the background when the indexed text changes.

</details>

### Practical use case. Search a team’s onboarding handbook

An employee asks, “Where do I request a new laptop?” even though the relevant page is named “Hardware provisioning.” Index one short passage per topic and store its source link, last-reviewed date, and audience. For a first trial, write a small set of everyday questions and record the source each should find. Where handbooks serve different teams, apply access checks before handing a passage to the answer model.

## 9. Sources and reuse

Sources accessed November 29, 2026.

- **Article and companion code.** Afi Gbadago wrote the DataCamp tutorial. I found no reuse license visible in its companion repository. The code and library data in this guide are original. [DataCamp tutorial](https://www.datacamp.com/tutorial/mongodb-auto-embeddings) · [Companion GitHub repository](https://github.com/mongodb-developer/django-mongodb-regulations-qa)
- **Article dataset.** The tutorial uses the public U.S. Federal Register API. Under 1 CFR § 2.6, material in regular and special editions of the Federal Register may be freely reproduced. This guide uses fictional handbook data. [Federal Register API documentation](https://www.federalregister.gov/developers/documentation/api/v1) · [Reproduction rule](https://www.ecfr.gov/current/title-1/chapter-I/subchapter-A/part-2/section-2.6)
- **Diagram.** The Markdown flowchart uses Mermaid syntax. [Mermaid flowchart documentation](https://mermaid.js.org/syntax/flowchart.html)
