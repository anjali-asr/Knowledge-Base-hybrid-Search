const express = require('express');
const bodyParser = require('body-parser');
const { spawnSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const lunr = require('lunr');

const DB_PATH = path.join(__dirname, 'db.json');

// In-memory store (persisted to db.json on updates)
let docs = []; // { id, title, content, tags, embedding }
let idx = null; // lunr index

// Load DB if exists
function loadDB() {
  if (fs.existsSync(DB_PATH)) {
    try {
      const raw = fs.readFileSync(DB_PATH, 'utf8');
      docs = JSON.parse(raw);
      console.log('Loaded', docs.length, 'docs from db.json');
    } catch (e) {
      console.error('Failed to load DB:', e);
      docs = [];
    }
  }
}

function saveDB() {
  fs.writeFileSync(DB_PATH, JSON.stringify(docs, null, 2));
}

// Rebuild lunr index from docs
function buildIndex() {
  idx = lunr(function () {
    this.ref('id');
    this.field('title');
    this.field('content');
    this.field('tags');

    for (const d of docs) {
      this.add({ id: d.id, title: d.title || '', content: d.content || '', tags: (d.tags || []).join(' ') });
    }
  });
}

// Utility: get embedding by calling python script
function getEmbedding(text) {
  // call embed.py with text via stdin and parse JSON array output
  const py = spawnSync('python3', [path.join(__dirname, 'embed.py')], { input: text, encoding: 'utf8', maxBuffer: 10 * 1024 * 1024 });
  if (py.error) {
    throw py.error;
  }
  if (py.status !== 0) {
    throw new Error(`Python embedding failed: ${py.stderr}`);
  }
  const out = py.stdout.trim();
  try {
    return JSON.parse(out);
  } catch (e) {
    throw new Error('Failed to parse embedding JSON: ' + e + '\n' + out);
  }
}

// Cosine similarity logic
function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function norm(a) {
  return Math.sqrt(dot(a, a));
}
function cosine(a, b) {
  return dot(a, b) / (norm(a) * norm(b) + 1e-10);
}

// Snippet generator
function snippet(content, query) {
  const qTerms = query.split(/\s+/).map(t => t.toLowerCase()).filter(Boolean);
  const lc = content.toLowerCase();
  let idxPos = -1;
  for (const term of qTerms) {
    idxPos = lc.indexOf(term);
    if (idxPos >= 0) break;
  }
  if (idxPos < 0) return content.slice(0, 200) + (content.length > 200 ? '...' : '');
  const start = Math.max(0, idxPos - 60);
  const sn = content.slice(start, Math.min(content.length, idxPos + 140));
  return (start > 0 ? '...' : '') + sn + (idxPos + 140 < content.length ? '...' : '');
}

// Hybrid ranking: alpha = weight for semantic, (1-alpha) for lexical
function hybridRank(lunrResults, semanticScores, alpha=0.5, topK=5) {
  // Build score maps
  const lexMap = new Map(); // id -> lunr score
  if (lunrResults && lunrResults.length) {
    // lunr returns score on each result
    let maxL = 0;
    let minL = Infinity;
    for (const r of lunrResults) {
      const s = r.score;
      lexMap.set(r.ref, s);
      if (s > maxL) maxL = s;
      if (s < minL) minL = s;
    }
    // normalize to 0-1
    for (const [k, v] of lexMap) {
      const norm = maxL === minL ? 1 : (v - minL) / (maxL - minL);
      lexMap.set(k, norm);
    }
  }

  let maxS = -Infinity, minS = Infinity;
  for (const s of semanticScores.values()) {
    if (s > maxS) maxS = s;
    if (s < minS) minS = s;
  }
  const semMap = new Map();
  for (const [id, s] of semanticScores) {
    const norm = maxS === minS ? 1 : (s - minS) / (maxS - minS);
    semMap.set(id, norm);
  }

  // union of ids
  const ids = new Set([...lexMap.keys(), ...semMap.keys()]);
  const scored = [];
  for (const id of ids) {
    const ls = lexMap.has(id) ? lexMap.get(id) : 0;
    const ss = semMap.has(id) ? semMap.get(id) : 0;
    const final = alpha * ss + (1 - alpha) * ls;
    scored.push({ id, score: final, semantic: ss, lexical: ls });
  }
  scored.sort((a,b) => b.score - a.score);
  return scored.slice(0, topK);
}

// Initialize
loadDB();
buildIndex();

const app = express();
app.use(bodyParser.json({ limit: '5mb' }));

// POST /knowledgebase API
// body: { id?, title?, content, tags? }
app.post('/knowledgebase', async (req, res) => {
  try {
    const { id, title, content, tags } = req.body;
    if (!content) return res.status(400).json({ error: 'content is required' });
    const docId = id || (Math.random().toString(36).slice(2, 9));

    // compute embedding
    const emb = getEmbedding(content);

    // store
    const doc = { id: docId, title: title || '', content, tags: tags || [], embedding: emb };

    // replace if exists
    const idxExists = docs.findIndex(d => d.id === docId);
    if (idxExists >= 0) docs[idxExists] = doc; else docs.push(doc);

    saveDB();
    buildIndex();

    return res.json({ ok: true, id: docId });
  } catch (e) {
    console.error(e);
    return res.status(500).json({ error: String(e) });
  }
});

// DELETE /knowledgebase/:id
app.delete('/knowledgebase/:id', (req, res) => {
  const { id } = req.params;
  const i = docs.findIndex(d => d.id === id);
  if (i < 0) return res.status(404).json({ error: 'not found' });
  docs.splice(i, 1);
  saveDB();
  buildIndex();
  res.json({ ok: true });
});

// POST /query API
// body: { query, k?, alpha? }
app.post('/query', (req, res) => {
  try {
    const { query, k = 5, alpha = 0.5 } = req.body;
    if (!query) return res.status(400).json({ error: 'query is required' });

    // lexical search via lunr
    let lunrResults = [];
    try {
      lunrResults = idx.search(query).slice(0, 100); // top-100
    } catch (e) {
      // lunr can throw for some queries; ignore and continue
      lunrResults = [];
    }

    // semantic search - compute embedding and cosine against all docs
    const qEmb = getEmbedding(query);
    const semScores = new Map();
    for (const d of docs) {
      if (!d.embedding) continue;
      const s = cosine(qEmb, d.embedding);
      semScores.set(d.id, s);
    }

    // hybrid ranking
    const ranked = hybridRank(lunrResults, semScores, alpha, k);

    // prepare results with snippets
    const results = ranked.map(r => {
      const d = docs.find(x => x.id === r.id);
      return {
        id: d.id,
        title: d.title,
        snippet: snippet(d.content, query),
        score: r.score,
        semantic_score: r.semantic,
        lexical_score: r.lexical,
        tags: d.tags
      };
    });

    res.json({ query, k, alpha, results });
  } catch (e) {
    console.error(e);
    res.status(500).json({ error: String(e) });
  }
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`Server listening on ${PORT}`));
