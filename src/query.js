import "dotenv/config";
import { embedText, qdrant, COLLECTION, buildFilter } from "./lib.js";

const TOP_K = parseInt(process.env.TOP_K || "5", 10);

/**
 * Parse argv into { queryText, flags }.
 * Anything starting with "--" is treated as a filter flag, e.g.:
 *   node src/query.js "blender problem" --type=support_ticket --status=open --minPrice=50 --maxPrice=200
 * Everything else is joined to form the natural-language query text.
 */
function parseArgs(argv) {
  const words = [];
  const flags = {};

  for (const arg of argv) {
    if (arg.startsWith("--")) {
      const [key, rawValue] = arg.slice(2).split("=");
      flags[key] = rawValue;
    } else {
      words.push(arg);
    }
  }

  return { queryText: words.join(" "), flags };
}

/**
 * Translate CLI flags into the conditions object expected by buildFilter().
 * Comma-separated values become an OR match (any-of).
 */
function flagsToConditions(flags) {
  const conditions = {};

  const directFields = [
    "type",
    "category",
    "subcategory",
    "productId",
    "orderId",
    "customerId",
    "status",
    "tags",
  ];

  for (const field of directFields) {
    if (flags[field] !== undefined) {
      const values = flags[field].split(",");
      conditions[field] = values.length > 1 ? values : values[0];
    }
  }

  if (flags.minPrice !== undefined || flags.maxPrice !== undefined) {
    conditions.price = {};
    if (flags.minPrice !== undefined) conditions.price.gte = parseFloat(flags.minPrice);
    if (flags.maxPrice !== undefined) conditions.price.lte = parseFloat(flags.maxPrice);
  }

  return conditions;
}

async function main() {
  const { queryText, flags } = parseArgs(process.argv.slice(2));
  const query = queryText || "what is retrieval augmented generation?";

  const conditions = flagsToConditions(flags);
  const filter = buildFilter(conditions);

  console.log(`Query: "${query}"`);
  if (filter) {
    console.log("Filter:", JSON.stringify(filter));
  } else {
    console.log("Filter: none (searching entire collection)");
  }
  console.log();

  console.log("1. Embedding query with OpenAI...");
  const vector = await embedText(query);

  console.log(`2. Searching Qdrant collection "${COLLECTION}" for top ${TOP_K} matches...\n`);
  const results = await qdrant.search(COLLECTION, {
    vector,
    limit: TOP_K,
    filter, // undefined if no flags were passed -> unfiltered search
    with_payload: true,
  });

  results.forEach((r, i) => {
    const p = r.payload;
    console.log(`--- Result ${i + 1} (score: ${r.score.toFixed(4)}) ---`);
    console.log(
      `[${p.type}] docId=${p.docId} category=${p.category}/${p.subcategory} ` +
        `status=${p.status} price=${p.price} orderId=${p.orderId ?? "-"} productId=${p.productId ?? "-"}`
    );
    console.log(p.text);
    console.log();
  });

  if (results.length === 0) {
    console.log("No results. Either nothing matches your filter, or you haven't run `npm run ingest` yet.");
  }
}

main().catch((err) => {
  console.error("Query failed:", err);
  process.exit(1);
});
