"""Chapter 24: Language Models for Biologists

Listings from "Artificial Intelligence in Biology" (ai_in_biology.typ).
"""

# ----------------------------------------------------------------------
# 24.2 Retrieval-augmented generation
# ----------------------------------------------------------------------

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
notes = {
 "N1": "RNA was extracted on ice and stored at -80 C. Samples with RIN below 7 were excluded.",
 "N2": "Libraries were sequenced on two lanes. Lane 2 had a lower Q30 and was topped up.",
 "N3": "Differential expression used DESeq2 with donor and treatment in the design formula.",
 "N4": "Mice were housed in a 12 h light cycle. Two animals were removed because of weight loss.",
 "N5": "Reads were aligned with STAR to GRCh38 and counted with featureCounts."}
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
M = vec.fit_transform(notes.values())
def retrieve(q, k=2, floor=0.05):
    s = (M @ vec.transform([q]).T).toarray()[:, 0]
    return [(list(notes)[i], round(float(s[i]), 2)) for i in np.argsort(-s)[:k] if s[i] > floor]
for q in ["Which samples were excluded for low RIN?", "design formula for differential expression",
          "How many animals were taken out?", "What was the CRISPR guide sequence?"]:
    print(f"{q:46s} -> {retrieve(q) or 'nothing found: say so'}")

# ----------------------------------------------------------------------
# 24.3 A prompt that can be checked
# ----------------------------------------------------------------------

import json
passage = "Liver from 6 mice per group was analyzed with a Welch t-test."
answer = json.loads('{"organism": ["mouse", "Liver from 6 mice per group"], "n": ["6", "6 mice per group"], '
                    '"test": ["ANOVA", "analyzed with ANOVA"], "sex": ["not stated", ""]}')
for field, (value, evidence) in answer.items():
    ok = value == "not stated" or (evidence and evidence in passage)
    print(f"{field:9s} {value:11s} {'supported' if ok else 'NOT SUPPORTED, send to a human'}")
