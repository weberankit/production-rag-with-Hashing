# REAL-WORLD PRODUCTION RAG  WITH Hashing based to update chunks and modify metadata



### Recursive Chunking + OpenAI + Qdrant (Node.js + Docker)

Working pipeline that shows:

1. **Recursive chunking** with LangChain's `RecursiveCharacterTextSplitter`
   (tries `\n\n` → `\n` → ` ` → `""`, so paragraphs/sentences stay intact instead of being blindly cut every N tokens).

2. **Embeddings** via the OpenAI API.

3. **Hashing** hashing the chunk.

4. **Updating** only update changed chunk.

5. **Metadata changed** if metadata change then no need to embed, just change that part.

6. **Storage + similarity search** via Qdrant, running in Docker.



---

# What we are doing

## Recursive Chunking

Documents are first split into smaller chunks using recursive chunking before generating embeddings.

This improves retrieval accuracy because embedding an entire large document can dilute important details. By embedding smaller, meaningful chunks (paragraphs, sentences, etc.), the system can retrieve the exact section relevant to a user's query instead of returning a large document with mixed topics.

Wrong, it can mismatch.

Generally we do:

```js
new RecursiveCharacterTextSplitter({
  chunkSize: 500,
  chunkOverlap: 50,
})
```

No, it misses context also.

So the approach is to use this:

```js
new RecursiveCharacterTextSplitter({
  chunkSize: CHUNK_SIZE,
  chunkOverlap: CHUNK_OVERLAP,
  separators: ["\n\n", "\n", " ", ""],
});
```

Uses LangChain's `RecursiveCharacterTextSplitter` to split documents into manageable chunks while preserving context through overlap.

The splitter recursively prefers paragraph, line, and word boundaries before falling back to character-level splitting, producing high-quality chunks for embedding and retrieval.

---

# NOW COMING TO THE MAIN PART: HASHING AND UPDATING CHUNKS

## Run 1: `node src/ingest.js` (very first time)

There's no notebook (`registry.json`) yet.

So for every document, the program says:

> "never seen this before"

It cuts the text into pieces, sends every piece to OpenAI, saves the results into Qdrant, and writes a fresh notebook entry for each document.

The notebook entry looks like this (simplified):

```js
doc-001: {
  metadataHash: "abc123...",      // a fingerprint of price/status/tags
  chunks: [
    { hash: "xxx111...", id: "vector-id-1" },
    { hash: "yyy222...", id: "vector-id-2" }
  ]
}
```

A "fingerprint" here just means:

Take the exact text, run it through a math function (SHA-256), and get back a unique string.

* Same text in → same fingerprint out, every single time.
* Different text in → a totally different fingerprint.

---

## Run 2: You change the price, run `node src/ingest.js` again

### How it knows

It reads the notebook, sees `doc-001` already exists, and does two separate checks.

### 1. Check the chunk texts

It re-cuts the document into pieces again, fingerprints each piece, and compares those fingerprints to the ones written in the notebook.

Since you didn't touch any sentences, the fingerprints come out identical.

The program reads this as:

> "these pieces are word-for-word the same as before — no point asking OpenAI again."

### 2. Check the metadata separately

Price, status, tags, etc. get their own separate fingerprint (not mixed in with the text).

This fingerprint did change because the price number is different.

### How it does the update

Since the actual sentences didn't change, there's no new meaning to learn — so no OpenAI call.

Instead it just tells Qdrant:

> "keep the same saved piece, but update the little label/info card attached to it"

using a feature called `setPayload`.

Think of it like updating a sticky note on a folder without re-reading what's inside the folder.

Then it writes the new metadata fingerprint into the notebook, so next time it knows the price is now known and saved.

---

## Run 3: You also change the actual product description text, run `node src/ingest.js` again

### How it knows

Same two checks happen.

This time, when it re-cuts the document and fingerprints the new pieces, one piece's fingerprint comes out different from what's written in the notebook because the actual words changed, even slightly.

### How it does the update

1. It looks at the notebook, finds the old fingerprint for that spot, and deletes the old saved piece from Qdrant (since it no longer matches anything in the current document).

2. It takes the new piece of text — only that one — and sends just that piece to OpenAI to be understood (embedded).

3. It saves the new result into Qdrant under a brand-new fingerprint-based ID.

4. It writes the new fingerprint into the notebook so it's remembered going forward.

Any other pieces that didn't change keep their old fingerprint match and get skipped entirely, exactly like before.

---

## The core trick

The program never trusts:

> "did I see this document before"

It always re-checks by comparing fresh fingerprints against the old fingerprints stored in `registry.json`, and only does expensive work (an OpenAI call) for the pieces whose fingerprint actually changed.

---

# Project Structure

```text
rag-qdrant-app/
├── data/
│   └── documents.json    # mock documents w/ metadata (orderId, category, price, status...)
├── src/
│   ├── lib.js            # OpenAI + Qdrant clients, payload indexes, filter builder
│   ├── ingest.js         # chunk -> embed -> upsert (with metadata payload)
│   └── query.js          # embed query -> filtered search -> print matches
├── Dockerfile
├── docker-compose.yml
├── package.json
└── .env.example
```

---

# 1. Setup

```bash
cp .env.example .env

# edit .env and set OPENAI_API_KEY=sk-...
```

### `.env` fields

| Variable                   | Purpose                                      |
| -------------------------- | -------------------------------------------- |
| OPENAI_API_KEY             | your OpenAI key                              |
| OPENAI_EMBEDDING_MODEL     | default `text-embedding-3-small` (1536 dims) |
| QDRANT_URL                 | `http://qdrant:6333` inside Docker network   |
| QDRANT_COLLECTION          | collection name, default `docs_demo`         |
| CHUNK_SIZE / CHUNK_OVERLAP | recursive splitter settings (chars)          |

---

# 2. Start Qdrant + Run Ingest

I am here running the Qdrant in Docker and Node.js on my local machine.

So:

```txt
QDRANT_URL=http://localhost:6333

# 3. Run

```bash
node src/ingest.js
# data embedding

node src/query.js "what is retrieval augmented generation?"
# searching
```