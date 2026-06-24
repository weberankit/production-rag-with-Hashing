import "dotenv/config";
import OpenAI from "openai";
import { QdrantClient } from "@qdrant/js-client-rest";

export const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

export const EMBEDDING_MODEL =
  process.env.OPENAI_EMBEDDING_MODEL || "text-embedding-3-small";

// text-embedding-3-small -> 1536 dims, text-embedding-3-large -> 3072 dims
export const EMBEDDING_DIMENSIONS =
  EMBEDDING_MODEL === "text-embedding-3-large" ? 3072 : 1536;

export const qdrant = new QdrantClient({
  url: process.env.QDRANT_URL || "http://localhost:6333",
});

export const COLLECTION = process.env.QDRANT_COLLECTION || "docs_demo";

/**
 * Embed a single string with OpenAI.
 */
export async function embedText(text) {
  const res = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: text,
  });
  return res.data[0].embedding;
}

/**
 * Embed an array of strings in one batched API call.
 */
export async function embedBatch(texts) {
  const res = await openai.embeddings.create({
    model: EMBEDDING_MODEL,
    input: texts,
  });
  // OpenAI returns embeddings in the same order as input
  return res.data.map((d) => d.embedding);
}

/**
 * Make sure the Qdrant collection exists with the right vector size.
 */
export async function ensureCollection() {
  const collections = await qdrant.getCollections();
  const exists = collections.collections.some((c) => c.name === COLLECTION);

  if (!exists) {
    console.log(`Creating Qdrant collection "${COLLECTION}"...`);
    await qdrant.createCollection(COLLECTION, {
      vectors: {
        size: EMBEDDING_DIMENSIONS,
        distance: "Cosine",
      },
    });
  } else {
    console.log(`Collection "${COLLECTION}" already exists.`);
  }
}

/**
 * Fields we expect to filter on, and their Qdrant field type.
 * Creating a payload index on these makes `qdrant.search(..., { filter })`
 * fast and lets you use exact-match / range filters instead of scanning
 * every point's payload.
 *   - keyword: exact string match (category, status, orderId, etc.)
 *   - float:   range queries (price)
 *   - integer: range queries (e.g. a numeric chunkIndex if you filter on it)
 */
const FILTERABLE_FIELDS = {
  type: "keyword",
  category: "keyword",
  subcategory: "keyword",
  productId: "keyword",
  orderId: "keyword",
  customerId: "keyword",
  status: "keyword",
  tags: "keyword", // works for array fields too -> matches if any element equals value
  price: "float",
  createdAt: "keyword", // ISO date strings; use "datetime" type if you need real range queries on dates
};

/**
 * Create payload indexes for every field in FILTERABLE_FIELDS.
 * Safe to call repeatedly -- Qdrant no-ops if the index already exists.
 */
export async function ensurePayloadIndexes() {
  for (const [field, schema] of Object.entries(FILTERABLE_FIELDS)) {
    try {
      await qdrant.createPayloadIndex(COLLECTION, {
        field_name: field,
        field_schema: schema,
      });
    } catch (err) {
      // Already exists / harmless race - ignore, otherwise rethrow
      const msg = err?.data?.status?.error || err?.message || "";
      if (!String(msg).toLowerCase().includes("already exists")) {
        console.warn(`Warning creating index on "${field}":`, msg);
      }
    }
  }
  console.log(`Ensured payload indexes on: ${Object.keys(FILTERABLE_FIELDS).join(", ")}`);
}

/**
 * Build a Qdrant filter object from a simple flat object of conditions.
 *
 * Supports:
 *   { category: "electronics" }                  -> exact match
 *   { status: ["delivered", "processing"] }       -> match any of these (OR)
 *   { price: { gte: 50, lte: 200 } }               -> range
 *   { tags: "wireless" }                           -> match if array contains value
 *
 * Example:
 *   buildFilter({ category: "electronics", price: { gte: 50, lte: 150 }, status: "delivered" })
 */
export function buildFilter(conditions = {}) {
  const must = [];

  for (const [key, value] of Object.entries(conditions)) {
    if (value === undefined || value === null) continue;

    if (Array.isArray(value)) {
      // OR match across multiple values for the same field
      must.push({ key, match: { any: value } });
    } else if (typeof value === "object" && ("gte" in value || "lte" in value || "gt" in value || "lt" in value)) {
      must.push({ key, range: value });
    } else {
      must.push({ key, match: { value } });
    }
  }

  return must.length > 0 ? { must } : undefined;
}
