"""09 - Answer a clinical question grounded in PubMed abstracts, with citations.

Mirrors Google's notebook `clinical_literature_retrieval_and_grounding.ipynb`:
same question, same grounding prompt (copied verbatim). Instead of Google's
100k-abstract vector index we fetch the top PubMed hits live from NCBI E-utilities
(guidelines/reviews with free full text).
MedGemma 2 26B: 95.6% on Google's grounded clinical QA set (MedGemma 1.5: 13.1%).
"""

import json
import xml.etree.ElementTree as ET
from urllib.parse import urlencode
from urllib.request import urlopen

from common import ask, show

QUESTION = ("What are the recommended first-line antihypertensive medications for a 65-year-old "
            "female newly diagnosed with hypertension and unremarkable lab results?")
SEARCH = ("first-line antihypertensive drugs hypertension AND (guideline[pt] OR review[pt]) "
          "AND hasabstract AND free full text[sb]")

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ids = json.load(urlopen(f"{EUTILS}/esearch.fcgi?" + urlencode(
    {"db": "pubmed", "term": SEARCH, "retmax": 4, "sort": "relevance", "retmode": "json"})))["esearchresult"]["idlist"]
xml = urlopen(f"{EUTILS}/efetch.fcgi?" + urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml"})).read()

sources = []
for art in ET.fromstring(xml).iter("PubmedArticle"):
    pmid = art.findtext(".//PMID")
    title = "".join(art.find(".//ArticleTitle").itertext())
    abstract = " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))
    if abstract:
        sources.append((pmid, title, abstract))

evidence_block = "\n\n".join(f"[{i}] {t} (PMID {p})\n{a}" for i, (p, t, a) in enumerate(sources, 1))

GROUNDING_PROMPT_TEMPLATE = """You are an expert clinical evidence synthesis assistant.
Answer the clinical question below using ONLY the provided PubMed Central (PMC) medical literature abstracts.

Strict Grounding Rules:
1. Base every clinical claim strictly on the provided Evidence Sources ([1], [2], etc.). Do not extrapolate beyond the text.
2. Cite your sources inline at the end of sentences using bracketed numbers like [1] or [1, 2].
3. Structure your response clearly with Markdown headings, bullet points, and quantitative study outcomes (e.g., hazard ratios, p-values, sample sizes) when available in the abstracts.
4. If the provided abstracts do not contain sufficient evidence to answer a specific part of the question, state explicitly what is missing.

Evidence Sources:
{evidence_block}

Clinical Question: {question}

Grounded Clinical Evidence Synthesis:"""

for i, (p, t, _) in enumerate(sources, 1):
    print(f"[{i}] https://pubmed.ncbi.nlm.nih.gov/{p}/  {t}")
prompt = GROUNDING_PROMPT_TEMPLATE.format(evidence_block=evidence_block, question=QUESTION)
show("Grounded answer", ask([{"role": "user", "content": prompt}], max_tokens=1500).content)
