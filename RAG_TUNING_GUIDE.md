# RAG Tuning Guide

This guide explains how to use this repository to build a local document index,
measure retrieval and answer quality, and compare RAG configurations. The aim
is to improve measured performance on your own representative questions rather
than tune by intuition alone.

## What You Can Tune Today

The current evaluation CLI supports:

- Retrieval mode: `dense`, `keyword` (SQLite FTS5), or `hybrid` (dense plus
  keyword results fused with reciprocal rank fusion).
- Final result count: `--top-k`.
- Hybrid candidate count and fusion constant: `--candidate-k` and `--rrf-k`.
- Embedding and generation model IDs.
- Ingestion chunk size and overlap, through the ingestion CLI.
- Human review of generated answers.

The evaluation CLI does **not** currently expose reranking, query rewriting,
generation temperature, or generation-token limits as experiment parameters.
Do not treat these as CLI tuning options until they are added to the evaluation
path.

## 1. Set Up the Environment

Install the project's dependencies:

```bash
uv sync --dev --extra all
```

Create `.env` from `.env.example`, then configure an OpenRouter API key and
models available to your account:

```dotenv
OPENROUTER_API_KEY=your_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
EMBEDDING_MODEL=openai/text-embedding-3-small
GENERATION_MODEL=provider/model-slug
LOCAL_STORE_DIR=data/local
MLFLOW_TRACKING_URI=sqlite:///mlflow.db
```

Keep `.env` and private documents out of version control. Production embedding
and generation calls go through OpenRouter. They may incur provider usage or
charges. The optional `hash` embedding provider is for local smoke tests only;
it is not a semantic embedding model and should not be used to judge RAG quality.

## 2. Ingest and Index Documents

Put supported documents (PDF, DOCX, HTML, Markdown, or text) under a local input
directory, for example `data/raw/`. Then ingest them:

```bash
uv run --env-file .env python scripts/ingest_documents.py \
  --input data/raw/ \
  --chunk-size 512 \
  --chunk-overlap 64 \
  --batch-size 32
```

The command reports indexed documents/chunks, skipped unchanged documents, and
per-document failures as JSON. It uses `LOCAL_STORE_DIR` or defaults to
`data/local/`. Repeating ingestion with the same source content skips documents
whose content hashes are already indexed.

To compare **chunking** or **embedding model** variants, use a different local
store directory for each variant and use that same directory for the matching
evaluation run. The index tracks its embedding model and rejects incompatible
models. A new store is also important when changing chunk size or overlap:
unchanged source content can otherwise be skipped even though the desired chunk
configuration changed.

Example: build a separate index for another chunk configuration:

```bash
LOCAL_STORE_DIR=data/local/chunks-256 \
uv run --env-file .env python scripts/ingest_documents.py \
  --input data/raw/ \
  --chunk-size 256 \
  --chunk-overlap 32
```

## 3. Build a Small, Useful Evaluation Dataset

Create a JSON Lines file such as `tests/evaluation/questions.jsonl`, with one
JSON object per line. Use realistic questions from your users, including
different question types, difficulty levels, and questions that the documents
cannot answer.

Example:

```json
{"question_id":"Q-001","question":"How is access controlled?","expected_answer":"Access is restricted by role.","relevant_chunk_ids":["PUT-A-REAL-CHUNK-ID-HERE"],"relevant_document_ids":["PUT-A-REAL-DOCUMENT-ID-HERE"],"answerable":true,"difficulty":"easy","question_type":"factual"}
{"question_id":"Q-002","question":"Which office opened on Mars?","answerable":false,"difficulty":"easy","question_type":"unanswerable"}
```

For an answerable question:

- Include `expected_answer`.
- Include at least one `relevant_chunk_ids` or `relevant_document_ids` value.
- Prefer chunk IDs when you know the exact supporting passage. If both are
  supplied, chunk IDs are used for ranking and citation metrics.

For an unanswerable question, set `"answerable": false` and leave out relevant
IDs. This lets the evaluation check whether the system abstains rather than
inventing an answer.

The store assigns IDs to documents and chunks. To inspect them locally, query
the SQLite database created by the index:

```bash
uv run python - <<'PY'
import sqlite3

connection = sqlite3.connect("data/local/knowledge.sqlite3")
for row in connection.execute(
    """
    SELECT d.document_id, d.source_path, c.chunk_id, c.page_number, c.text
    FROM documents AS d
    JOIN chunks AS c ON c.document_id = d.document_id
    ORDER BY d.source_path, c.chunk_id
    """
):
    print(row)
connection.close()
PY
```

Use the IDs and evidence to label each question carefully. Chunk IDs include the
document content version, so update the labels if you replace or change the
source documents. Do not put confidential source text or sensitive questions in
a benchmark that will be committed.

Start with a manageable set of examples, then grow it as you find missed cases.
Keep the dataset and its labels fixed while comparing runs; increment
`--dataset-version` when you intentionally change the questions or relevance
labels.

## 4. Run Retrieval-Only Baselines

Start with retrieval-only runs to compare whether the right evidence is being
found, without calling the generation model:

```bash
uv run --env-file .env --extra experimentation --extra storage --extra openrouter \
  scripts/run_evaluation.py \
  --dataset tests/evaluation/questions.jsonl \
  --dataset-version gold-v1 \
  --run-name dense-top-5 \
  --retrieval-mode dense \
  --top-k 5 \
  --retrieval-only
```

Compare keyword search:

```bash
uv run --env-file .env --extra experimentation --extra storage --extra openrouter \
  scripts/run_evaluation.py \
  --dataset tests/evaluation/questions.jsonl \
  --dataset-version gold-v1 \
  --run-name keyword-top-5 \
  --retrieval-mode keyword \
  --top-k 5 \
  --retrieval-only
```

And hybrid search:

```bash
uv run --env-file .env --extra experimentation --extra storage --extra openrouter \
  scripts/run_evaluation.py \
  --dataset tests/evaluation/questions.jsonl \
  --dataset-version gold-v1 \
  --run-name hybrid-top-5 \
  --retrieval-mode hybrid \
  --top-k 5 \
  --candidate-k 50 \
  --rrf-k 60 \
  --retrieval-only
```

`--retrieval-only` disables answer generation, but the evaluation still needs to
open the configured index. Use the same `LOCAL_STORE_DIR` and embedding model
used to create that index.

## 5. Compare and Interpret Results

The evaluation prints aggregate JSON metrics and logs runs to local MLflow by
default (`sqlite:///mlflow.db`). View them with:

```bash
uv run --extra experimentation mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Metrics include:

- `retrieval/recall_at_K`: fraction of labeled relevant evidence retrieved in
  the first K results.
- `retrieval/precision_at_K`: fraction of the first K results labeled relevant.
- `retrieval/mrr`: rewards finding the first relevant result near the top.
- `retrieval/ndcg_at_K`: ranking quality that gives higher credit to relevant
  results near the top.
- `latency/retrieval_seconds`: average retrieval time.

For generated answers, the evaluator additionally records answer-token F1,
citation precision/coverage, invalid citations, abstention correctness, and
generation latency. Token F1 is only lexical overlap with the reference answer;
it is not a semantic correctness or faithfulness judge. Use human review for
those qualities.

Look at per-question and cohort results, not just a single aggregate score.
Low recall suggests retrieval or chunking needs attention. Good retrieval
metrics but poor citations or answers suggest generation/context issues.
Unanswerable questions that do not abstain are a warning even if the average
answer score looks good.

## 6. Run End-to-End Answer Evaluation

Once retrieval is working, remove `--retrieval-only` and choose a generation
model:

```bash
uv run --env-file .env --extra experimentation --extra storage --extra openrouter \
  --extra generation scripts/run_evaluation.py \
  --dataset tests/evaluation/questions.jsonl \
  --dataset-version gold-v1 \
  --run-name hybrid-model-a \
  --retrieval-mode hybrid \
  --top-k 5 \
  --candidate-k 50 \
  --rrf-k 60 \
  --embedding-model openai/text-embedding-3-small \
  --generation-model provider/model-slug
```

The local index must have been built using the same embedding model. This
end-to-end run calls the generation model for answerable and unanswerable
examples; consider provider usage when choosing dataset size and repeating runs.

For interactive, human-scored review:

```bash
uv run --env-file .env --extra experimentation --extra storage --extra openrouter \
  --extra generation scripts/run_evaluation.py \
  --dataset tests/evaluation/questions.jsonl \
  --dataset-version gold-v1 \
  --run-name hybrid-human-review \
  --retrieval-mode hybrid \
  --top-k 5 \
  --human-review
```

The reviewer can score correctness, faithfulness, answer relevance, and citation
precision from 0 to 1. MLflow stores aggregate metrics and configuration, not
raw questions, answers, prompts, or retrieved passages.

## 7. A Disciplined Tuning Loop

1. Establish a baseline with a fixed dataset and record its version.
2. Change one variable at a time (for example, `top-k`, retrieval mode, chunk
   size, or model) so you can attribute changes in results.
3. Use a separate store when changing chunking or embedding model; re-ingest the
   same corpus into it.
4. Compare retrieval metrics first, then evaluate generation and manually
   inspect weak examples.
5. Keep changes only when they improve the important metrics without unacceptable
   regressions in latency, citations, or abstention.
6. Re-run the best configuration on a held-out set of questions before relying
   on it.

Keep notes on the dataset version, store/configuration, model IDs, run name, and
the metrics that informed a change. Do not choose a configuration solely
because it performs best on a small benchmark; add more representative examples
and validate with real users.

## Troubleshooting

- **Embedding model mismatch:** Rebuild a fresh store using the model passed to
  `--embedding-model`, or evaluate with the model used to build the store.
- **Chunk settings seem ignored:** The ingestion command skips unchanged
  content. Use a new `LOCAL_STORE_DIR` for the new chunk configuration.
- **Answerable evaluation record rejected:** Add `expected_answer` and at least
  one relevant chunk or document ID.
- **No retrieval metric appears:** Add relevant IDs to answerable records;
  ranking metrics cannot be computed without relevance labels.
- **Provider/key error:** Confirm `.env` contains a valid `OPENROUTER_API_KEY`
  and that the selected model is available to your OpenRouter account.

## References

- [Project setup and architecture](./README.md)
- [Ingestion command](./scripts/ingest_documents.py)
- [Evaluation command](./scripts/run_evaluation.py)
- [Evaluation dataset schema](./src/knowledge_assistant/evaluation/datasets.py)
- [Evaluation metrics](./src/knowledge_assistant/evaluation/metrics.py)
