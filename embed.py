# This is the simple wrapper to read text from stdin and print a JSON array embedding using sentence-transformers

import sys
import json

text = sys.stdin.read()
if not text:
    print('[]')
    sys.exit(0)

from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
vec = model.encode([text], show_progress_bar=False)[0]
print(json.dumps(vec.tolist()))
