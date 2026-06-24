import "dotenv/config";
import fs from "fs/promises";
import path from "path";
import crypto from "crypto";
import { v5 as uuidv5 } from "uuid";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import {
  embedBatch,
  ensureCollection,
  ensurePayloadIndexes,
  qdrant,
  COLLECTION,
} from "./lib.js";

// Fixed namespace for deterministic, content-addressed chunk IDs.
const ID_NAMESPACE = "6f1c2e6e-0000-4000-8000-000000000000";

const CHUNK_SIZE = parseInt(process.env.CHUNK_SIZE || "500", 10);
const CHUNK_OVERLAP = parseInt(process.env.CHUNK_OVERLAP || "50", 10);

// Local "registry" -- the array of chunk hashes per document, stored on
// disk for now. Swap this for a MongoDB collection later (see README);
// the diffing logic below doesn't change either way.
const REGISTRY_PATH = path.resolve("data/registry.json");

const DRY_RUN = process.argv.includes("--dry-run");

async function loadDocuments() {
  const raw = await fs.readFile(path.resolve("data/documents.json"), "utf-8");
  return JSON.parse(raw);
}

async function loadRegistry() {
  try {
    return JSON.parse(await fs.readFile(REGISTRY_PATH, "utf-8"));
  } catch {
    return {}; // first run -- no registry file yet
  }
}

async function saveRegistry(registry) {
  await fs.writeFile(REGISTRY_PATH, JSON.stringify(registry, null, 2));
}

function hashText(text) {
  return crypto.createHash("sha256").update(text).digest("hex");
}

function hashMetadata(doc) {
  // Hash everything EXCEPT text -- this tells us if price/status/etc.
  // changed even when no chunk's text content changed at all.
  const { text, ...metadata } = doc;
  return crypto.createHash("sha256").update(JSON.stringify(metadata, Object.keys(metadata).sort())).digest("hex");
}

// Content-addressed ID: same docId + same chunk text => same ID, always,
// no matter where that chunk ends up after re-chunking. This is what makes
// "keep old vector ID, skip embedding" possible even if the chunk moved
// position (e.g. a paragraph was inserted earlier in the document).
function chunkId(docId, hash) {
  return uuidv5(`${docId}-${hash}`, ID_NAMESPACE);
}

function buildPayload(doc, chunkText, chunkIndex) {
  return {
    text: chunkText,
    chunkIndex,
    docId: doc.docId,
    type: doc.type,
    category: doc.category,
    subcategory: doc.subcategory,
    productId: doc.productId,
    orderId: doc.orderId,
    customerId: doc.customerId,
    status: doc.status,
    price: doc.price,
    currency: doc.currency,
    tags: doc.tags,
    createdAt: doc.createdAt,
  };
}

async function processDocument(doc, registry, splitter, stats) {
  const pieces = await splitter.splitText(doc.text);
  const newChunks = pieces.map((text, chunkIndex) => ({
    text,
    chunkIndex,
    hash: hashText(text),
  }));

  const metadataHash = hashMetadata(doc);
  const existing = registry[doc.docId];
  const oldChunks = existing?.chunks || [];
  const oldHashSet = new Set(oldChunks.map((c) => c.hash));
  const newHashSet = new Set(newChunks.map((c) => c.hash));
  const metadataChanged = existing ? existing.metadataHash !== metadataHash : true;

  // Step 3 of the algorithm, applied per chunk:
  const toEmbed = newChunks.filter((c) => !oldHashSet.has(c.hash));        // hash new -> embed only that chunk
  const toKeep = newChunks.filter((c) => oldHashSet.has(c.hash));          // hash exists in old -> keep old vector ID, skip embedding
  const toDelete = oldChunks.filter((c) => !newHashSet.has(c.hash));       // old hash missing from new -> delete that vector ID

  const isNewDoc = !existing;
  const nothingChanged = !isNewDoc && toEmbed.length === 0 && toDelete.length === 0 && !metadataChanged;

  if (nothingChanged) {
    stats.unchanged++;
    console.log(`= ${doc.docId}  unchanged (${newChunks.length} chunk(s), all hashes match), skipping`);
    return;
  }

  console.log(`${isNewDoc ? "+" : "~"} ${doc.docId}  ${isNewDoc ? "NEW" : "CHANGED"}`);
  console.log(`    chunks: ${toEmbed.length} to embed, ${toKeep.length} unchanged, ${toDelete.length} to delete${!isNewDoc && metadataChanged ? " | metadata changed" : ""}`);

  // a) delete vector IDs for chunk content that no longer exists at all
  if (toDelete.length > 0 && !DRY_RUN) {
    await qdrant.delete(COLLECTION, { points: toDelete.map((c) => c.id) });
  }

  // b) embed ONLY the genuinely new/changed chunk text -- this is the
  //    whole point: a 100-chunk manual where 1 paragraph changed costs
  //    1 embedding call, not 100.
  if (toEmbed.length > 0 && !DRY_RUN) {
    const vectors = await embedBatch(toEmbed.map((c) => c.text));
    const points = toEmbed.map((c, i) => ({
      id: chunkId(doc.docId, c.hash),
      vector: vectors[i],
      payload: buildPayload(doc, c.text, c.chunkIndex),
    }));
    await qdrant.upsert(COLLECTION, { points });
  }

  // c) for chunks whose TEXT didn't change but the document's metadata did
  //    (price, status, tags...), refresh the payload only -- no
  //    re-embedding needed, since the embedding depends on text, not
  //    metadata. This is the "free" update path.
  if (toKeep.length > 0 && metadataChanged && !DRY_RUN) {
    for (const c of toKeep) {
      await qdrant.setPayload(COLLECTION, {
        points: [chunkId(doc.docId, c.hash)],
        payload: buildPayload(doc, c.text, c.chunkIndex),
      });
    }
  }

  registry[doc.docId] = {
    version: (existing?.version || 0) + 1,
    metadataHash,
    chunks: newChunks.map((c) => ({
      id: chunkId(doc.docId, c.hash),
      hash: c.hash,
      chunkIndex: c.chunkIndex,
    })),
    updatedAt: new Date().toISOString(),
  };

  if (isNewDoc) stats.added++; else stats.updated++;
}

async function main() {
  console.log(`1. Loading documents + registry...${DRY_RUN ? "  [DRY RUN]" : ""}`);
  const documents = await loadDocuments();
  const registry = await loadRegistry();

  if (!DRY_RUN) {
    await ensureCollection();
    await ensurePayloadIndexes();
  }

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
    separators: ["\n\n", "\n", " ", ""],
  });

  const stats = { added: 0, updated: 0, unchanged: 0, deletedDocs: 0 };
  const seenDocIds = new Set();

  console.log("2. Diffing each document chunk-by-chunk against the registry...\n");

  for (const doc of documents) {
    seenDocIds.add(doc.docId);
    await processDocument(doc, registry, splitter, stats);
  }

  // Whole document removed from source entirely -> delete all its chunks.
  for (const docId of Object.keys(registry)) {
    if (!seenDocIds.has(docId)) {
      const entry = registry[docId];
      console.log(`- ${docId}  REMOVED from source -> deleting ${entry.chunks.length} chunk(s)`);
      if (!DRY_RUN && entry.chunks.length > 0) {
        await qdrant.delete(COLLECTION, { points: entry.chunks.map((c) => c.id) });
      }
      delete registry[docId];
      stats.deletedDocs++;
    }
  }

  if (!DRY_RUN) {
    await saveRegistry(registry);
  }

  console.log(`\nDone. Added: ${stats.added}, Updated: ${stats.updated}, Unchanged: ${stats.unchanged}, Deleted: ${stats.deletedDocs}`);
  if (DRY_RUN) console.log("(dry run -- nothing written to Qdrant or registry file)");
}

main().catch((err) => {
  console.error("Ingest failed:", err);
  process.exit(1);
});
