"""
Biomedical ingestion: PubMed + ClinicalTrials.gov + OpenTargets  ->  Qdrant
==========================================================================
Pulls literature (abstracts + PMC open-access full text), trials, target/drug
associations, FDA drug labels, and local guideline PDFs for a topic, chunks,
embeds with nomic-embed-text-v1.5, and upserts into Qdrant (embedded local
mode by default - no Docker needed; set QDRANT_URL to use a server).

Usage:
    python ingest.py --topic "glioblastoma" --pubmed 2000 --trials 500 --opentargets
    python ingest.py --topic "amyotrophic lateral sclerosis" --pubmed 5000 --since 2018
    python ingest.py --queries queries.json       # batch of named PubMed/CT.gov/OpenTargets queries
    python ingest.py --stats                      # show what's in the DB

Re-running is idempotent (stable point IDs) - safe to top up a topic later.
Set NCBI_API_KEY in your env for 10 req/s to PubMed instead of 3.
"""
import argparse, json, os, re, sys, time, uuid, hashlib
import xml.etree.ElementTree as ET
from typing import Iterator

import requests

import config
import logging
logging.getLogger("pypdf").setLevel(logging.ERROR)   # font/xref warnings are noise for text extraction

RAW_DIR = os.path.join(config.HERE, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

UA = {"User-Agent": "Mozilla/5.0 (compatible; medical-trainer/1.0; open-access research corpus builder)"}

def _get(url, params=None, json_body=None, retries=4, backoff=2.0, headers=None):
    hdr = {**UA, **(headers or {})}
    for attempt in range(retries):
        try:
            if json_body is not None:
                r = requests.post(url, json=json_body, headers=hdr, timeout=60)
            else:
                r = requests.get(url, params=params, headers=hdr, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}")
            if r.status_code >= 400:
                raise requests.HTTPError(f"{r.status_code} {url}: {r.text[:600]}")
            return r
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(backoff * (attempt + 1))

def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]

def _pid(source: str, key: str, chunk: int = 0) -> str:
    """Stable UUID for a (source, id, chunk) so re-ingest overwrites, not duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{key}:{chunk}"))

def _chunk_words(text: str, size=350, overlap=50) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [text]
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        i += size - overlap
    return out

# ===========================================================================
# 1. PubMed
# ===========================================================================
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

def fetch_pubmed(topic: str, n: int, since: int | None, filters: str = "") -> Iterator[dict]:
    """topic may be a plain term or a full PubMed query (MeSH, [tiab], Boolean...)."""
    key = os.environ.get("NCBI_API_KEY", "")
    delay = 0.11 if key else 0.34
    term = f"({topic}) AND (hasabstract[text])"
    if filters:
        term += f" AND ({filters})"
    if since:
        term += f" AND ({since}:3000[dp])"
    print(f"[pubmed] query: {term}")
    base = {"db": "pubmed", "retmode": "json", "tool": "medical-trainer"}
    if key:
        base["api_key"] = key

    r = _get(f"{EUTILS}/esearch.fcgi", {**base, "term": term, "retmax": min(n, 10000), "sort": "relevance"})
    ids = r.json()["esearchresult"]["idlist"]
    print(f"[pubmed] {len(ids)} PMIDs for '{topic}'")
    time.sleep(delay)

    for i in range(0, len(ids), 200):
        batch = ids[i:i + 200]
        r = _get(f"{EUTILS}/efetch.fcgi", {**base, "retmode": "xml", "id": ",".join(batch)})
        root = ET.fromstring(r.content)
        for art in root.findall(".//PubmedArticle"):
            pmid = art.findtext(".//PMID")
            title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
            abs_parts = []
            for a in art.findall(".//Abstract/AbstractText"):
                label = a.get("Label")
                txt = "".join(a.itertext()).strip()
                abs_parts.append(f"{label}: {txt}" if label else txt)
            abstract = " ".join(abs_parts).strip()
            if not abstract:
                continue
            year = art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate", "")[:4]
            journal = art.findtext(".//Journal/Title", "")
            mesh = [m.findtext("DescriptorName") for m in art.findall(".//MeshHeading")]
            pubtypes = [p.text for p in art.findall(".//PublicationType")]
            yield {
                "source": "pubmed", "id": pmid, "title": title, "text": abstract,
                "year": int(year) if year and year.isdigit() else None,
                "journal": journal, "mesh": mesh[:15], "pubtypes": pubtypes,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            }
        print(f"[pubmed] fetched {min(i + 200, len(ids))}/{len(ids)}", end="\r")
        time.sleep(delay)
    print()

# ===========================================================================
# 2. ClinicalTrials.gov (API v2)
# ===========================================================================
CTG = "https://clinicaltrials.gov/api/v2/studies"

def fetch_trials(topic: str, n: int, intr: str = "", term: str = "") -> Iterator[dict]:
    fields = ",".join([
        "NCTId", "BriefTitle", "OverallStatus", "Phase", "StartDate",
        "BriefSummary", "DetailedDescription", "Condition",
        "InterventionType", "InterventionName", "InterventionDescription",
        "PrimaryOutcomeMeasure",
    ])
    token, got = None, 0
    while got < n:
        params = {"pageSize": min(100, n - got), "format": "json", "fields": fields}
        if topic: params["query.cond"] = topic
        if intr:  params["query.intr"] = intr
        if term:  params["query.term"] = term
        if token:
            params["pageToken"] = token
        data = _get(CTG, params).json()
        for s in data.get("studies", []):
            p = s.get("protocolSection", {})
            ident = p.get("identificationModule", {})
            desc = p.get("descriptionModule", {})
            status = p.get("statusModule", {})
            arms = p.get("armsInterventionsModule", {})
            design = p.get("designModule", {})
            outcomes = p.get("outcomesModule", {})
            nct = ident.get("nctId")
            if not nct:
                continue
            interventions = [
                f"{iv.get('type','')}: {iv.get('name','')}" + (f" - {iv['description']}" if iv.get("description") else "")
                for iv in arms.get("interventions", [])
            ]
            primary = [o.get("measure", "") for o in outcomes.get("primaryOutcomes", [])]
            start = status.get("startDateStruct", {}).get("date", "")
            yield {
                "source": "clinicaltrials", "id": nct,
                "title": ident.get("briefTitle", ""),
                "summary": desc.get("briefSummary", ""),
                "detail": desc.get("detailedDescription", ""),
                "status": status.get("overallStatus", ""),
                "phases": design.get("phases", []),
                "year": int(start[:4]) if start[:4].isdigit() else None,
                "conditions": p.get("conditionsModule", {}).get("conditions", []),
                "interventions": interventions,
                "primary_outcomes": primary,
                "url": f"https://clinicaltrials.gov/study/{nct}",
            }
            got += 1
        token = data.get("nextPageToken")
        print(f"[trials] fetched {got}", end="\r")
        if not token:
            break
        time.sleep(0.5)
    print()

# ===========================================================================
# 3. OpenTargets (GraphQL)
# ===========================================================================
OT = "https://api.platform.opentargets.org/api/v4/graphql"

OT_SEARCH = """
query($q:String!){ search(queryString:$q, entityNames:["disease"], page:{index:0,size:8}){
  hits{ id name } } }"""

OT_TARGETS = """
query($id:String!,$size:Int!){ disease(efoId:$id){ id name
  associatedTargets(page:{index:0,size:$size}){ count rows{ score
    target{ id approvedSymbol approvedName functionDescriptions }
    datatypeScores{ id score } } } } }"""

OT_DRUGS_DISEASE = """
query($id:String!,$size:Int!){ disease(efoId:$id){ id name
  knownDrugs(size:$size){ count rows{ drug{ id name drugType } phase status
    mechanismOfAction target{ approvedSymbol } } } } }"""

OT_DRUGS_TARGET = """
query($id:String!,$size:Int!){ target(ensemblId:$id){ id approvedSymbol
  knownDrugs(size:$size){ count rows{ drug{ id name drugType } phase status
    mechanismOfAction disease{ id name } } } } }"""

OT_FIELDS = """query($t:String!){ __type(name:$t){ fields{ name } } }"""
_ot_fields_cache: dict = {}

def _ot_has(typename: str, field: str) -> bool:
    if typename not in _ot_fields_cache:
        try:
            t = _ot(OT_FIELDS, {"t": typename})["__type"]
            _ot_fields_cache[typename] = {f["name"] for f in (t or {}).get("fields", [])}
        except Exception as e:
            print(f"[opentargets] introspection failed for {typename}: {e!r}")
            _ot_fields_cache[typename] = set()
    return field in _ot_fields_cache[typename]

def _ot(query, variables):
    data = _get(OT, json_body={"query": query, "variables": variables}).json()
    if data.get("errors"):
        raise RuntimeError(f"OpenTargets GraphQL: {data['errors'][0].get('message','')[:300]}")
    return data["data"]

def _ot_resolve(topic: str):
    """Accept an EFO/MONDO id directly, else search and prefer a hit whose name contains the query words."""
    if re.match(r"^(EFO|MONDO|HP|DOID|Orphanet)_\d+$", topic):
        return {"id": topic, "name": topic}
    hits = _ot(OT_SEARCH, {"q": topic})["search"]["hits"]
    if not hits:
        return None
    words = [w for w in re.findall(r"[a-z]+", topic.lower()) if len(w) > 3]
    def score(h):
        n = h["name"].lower()
        return sum(w in n for w in words) + (2 if n == topic.lower() else 0)
    best = max(hits, key=score)
    if score(best) == 0:
        print(f"[opentargets] WARNING: no hit name matches '{topic}'; candidates: {[h['name'] for h in hits[:5]]}")
    return best

def fetch_opentargets(topic: str, size: int = 50) -> Iterator[dict]:
    d = _ot_resolve(topic)
    if not d:
        print(f"[opentargets] no disease match for '{topic}'"); return
    print(f"[opentargets] disease {d['id']} = {d['name']}")
    base_url = f"https://platform.opentargets.org/disease/{d['id']}"

    top_targets = []
    try:
        dz = _ot(OT_TARGETS, {"id": d["id"], "size": size})["disease"]
        if dz is None:
            print(f"[opentargets] '{d['id']}' is not a known disease id - use a name or a valid EFO/MONDO id"); return
        name = dz["name"]
        d["name"] = name
        for row in dz["associatedTargets"]["rows"]:
            top_targets.append(row["target"]["id"])
            t = row["target"]
            dts = ", ".join(f"{x['id']}={x['score']:.2f}" for x in row["datatypeScores"])
            func = " ".join(t.get("functionDescriptions") or [])[:600]
            text = (f"Target {t['approvedSymbol']} ({t['approvedName']}) is associated with {name} "
                    f"with an overall OpenTargets association score of {row['score']:.2f} "
                    f"(evidence by type: {dts}). Function: {func}")
            yield {"source": "opentargets", "id": f"{d['id']}:{t['id']}", "kind": "target",
                   "title": f"{t['approvedSymbol']} - {name} association",
                   "text": text, "score": row["score"], "symbol": t["approvedSymbol"],
                   "url": f"{base_url}/associations"}
    except Exception as e:
        print(f"[opentargets] targets query failed: {e!r}")

    # Known drugs: schema differs across API versions - introspect and use whichever path exists
    name = d["name"]
    def drug_rec(row, sym, dz_name, note=""):
        dr = row["drug"]
        text = (f"{dr['name']} ({dr.get('drugType','')}) targets {sym} for {dz_name}{note}. "
                f"Mechanism of action: {row.get('mechanismOfAction') or 'n/a'}. "
                f"Max clinical phase: {row.get('phase')}. Status: {row.get('status') or 'n/a'}.")
        return {"source": "opentargets", "id": f"{d['id']}:drug:{dr['id']}:{sym}",
                "kind": "drug", "title": f"{dr['name']} ({sym}) - {dz_name}",
                "text": text, "phase": row.get("phase"), "symbol": sym,
                "url": f"https://platform.opentargets.org/drug/{dr['id']}"}
    try:
        if _ot_has("Disease", "knownDrugs"):
            dz = _ot(OT_DRUGS_DISEASE, {"id": d["id"], "size": size})["disease"]
            for row in dz["knownDrugs"]["rows"]:
                yield drug_rec(row, (row.get("target") or {}).get("approvedSymbol", "?"), dz["name"])
        elif _ot_has("Target", "knownDrugs"):
            n_drugs = 0
            for tid in top_targets[:20]:
                tg = _ot(OT_DRUGS_TARGET, {"id": tid, "size": 25})["target"]
                if not tg: continue
                seen = set()
                for row in tg["knownDrugs"]["rows"]:
                    dz = row.get("disease") or {}
                    key = (row["drug"]["id"], dz.get("id"))
                    if key in seen: continue
                    seen.add(key)
                    same = dz.get("id") == d["id"]
                    note = "" if same else f" (indication on record: {dz.get('name','other')})"
                    yield drug_rec(row, tg["approvedSymbol"], name, note); n_drugs += 1
            print(f"[opentargets] {n_drugs} drug records via target.knownDrugs")
        else:
            print("[opentargets] no knownDrugs field on Disease or Target in this API version - skipping drugs")
    except Exception as e:
        print(f"[opentargets] knownDrugs query failed: {e!r}")

# ===========================================================================
# 3b. openFDA drug labels (DailyMed SPL) - dosing, hepatic impairment, interactions, PK
# ===========================================================================
FDA_LABEL = "https://api.fda.gov/drug/label.json"
LABEL_SECTIONS = [
    "indications_and_usage", "dosage_and_administration", "contraindications",
    "warnings_and_cautions", "warnings", "drug_interactions", "use_in_specific_populations",
    "clinical_pharmacology", "pharmacokinetics", "adverse_reactions", "overdosage",
    "clinical_studies", "mechanism_of_action",
]

def fetch_fda_labels(drugs: list[str], per_drug: int = 2) -> Iterator[dict]:
    key = os.environ.get("OPENFDA_API_KEY", "")
    for drug in drugs:
        params = {"search": f'openfda.generic_name:"{drug}"', "limit": 10}
        if key:
            params["api_key"] = key
        try:
            res = _get(FDA_LABEL, params).json().get("results", [])
        except Exception as e:
            print(f"[fda] {drug}: {e!r}"); continue
        seen_set, n = set(), 0
        for lab in res:
            sid = lab.get("set_id")
            if not sid or sid in seen_set:
                continue
            seen_set.add(sid); n += 1
            if n > per_drug:
                break
            of = lab.get("openfda", {})
            generic = (of.get("generic_name") or [drug])[0].lower()
            brand = (of.get("brand_name") or [""])[0]
            mfr = (of.get("manufacturer_name") or [""])[0]
            eff = lab.get("effective_time", "")
            for sec in LABEL_SECTIONS:
                txt = " ".join(lab.get(sec) or []).strip()
                if len(txt) < 80:
                    continue
                yield {"source": "fda_label", "id": f"{sid}:{sec}", "drug": generic, "brand": brand,
                       "title": f"{generic.title()} ({brand}) FDA label - {sec.replace('_', ' ')}",
                       "section": sec, "text": txt, "manufacturer": mfr,
                       "year": int(eff[:4]) if eff[:4].isdigit() else None,
                       "url": f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={sid}"}
        print(f"[fda] {drug}: {n} label(s)")
        time.sleep(0.3)

# ===========================================================================
# 3c. PubMed Central open-access full text (for a list of PMIDs)
# ===========================================================================
def fetch_pmc_fulltext(pmids: list[str], max_articles: int) -> Iterator[dict]:
    key = os.environ.get("NCBI_API_KEY", "")
    delay = 0.11 if key else 0.34
    base = {"tool": "medical-trainer", "retmode": "json"}
    if key:
        base["api_key"] = key
    # 1) pubmed -> pmc links
    pmc_ids: list[str] = []
    for i in range(0, len(pmids), 200):
        r = _get(f"{EUTILS}/elink.fcgi", {**base, "dbfrom": "pubmed", "db": "pmc", "id": ",".join(pmids[i:i+200])})
        for ls in r.json().get("linksets", []):
            for ldb in ls.get("linksetdbs", []):
                if ldb.get("dbto") == "pmc":
                    pmc_ids += [str(l["id"]) if isinstance(l, dict) else str(l) for l in ldb.get("links", [])]
        time.sleep(delay)
    pmc_ids = list(dict.fromkeys(pmc_ids))[:max_articles]
    print(f"[pmc] {len(pmc_ids)} PMC articles linked (cap {max_articles})")
    # 2) fetch full text XML
    got = 0
    for i in range(0, len(pmc_ids), 25):
        r = _get(f"{EUTILS}/efetch.fcgi", {**{k: v for k, v in base.items() if k != "retmode"},
                                            "db": "pmc", "id": ",".join(pmc_ids[i:i+25]), "retmode": "xml"})
        try:
            root = ET.fromstring(r.content)
        except ET.ParseError:
            continue
        for art in root.iter("article"):
            body = art.find("body")
            if body is None:
                continue  # not open access - only front matter returned
            pmcid = ""
            for aid in art.findall(".//article-meta/article-id"):
                if aid.get("pub-id-type") == "pmc":
                    pmcid = aid.text.strip()
            pmid = ""
            for aid in art.findall(".//article-meta/article-id"):
                if aid.get("pub-id-type") == "pmid":
                    pmid = aid.text.strip()
            title_el = art.find(".//article-meta/title-group/article-title")
            title = "".join(title_el.itertext()).strip() if title_el is not None else ""
            year = art.findtext(".//article-meta/pub-date/year") or ""
            journal = art.findtext(".//journal-meta/journal-title-group/journal-title") or art.findtext(".//journal-meta/journal-title") or ""
            sections = []
            for sec in body.findall("sec"):
                st = sec.find("title")
                stitle = "".join(st.itertext()).strip() if st is not None else ""
                paras = [" ".join("".join(p.itertext()).split()) for p in sec.iter("p")]
                txt = " ".join(x for x in paras if x)
                if len(txt) > 200:
                    sections.append((stitle, txt))
            if not sections:
                paras = [" ".join("".join(p.itertext()).split()) for p in body.iter("p")]
                sections = [("", " ".join(paras))]
            got += 1
            yield {"source": "pmc", "id": pmcid or f"pmid{pmid}", "pmid": pmid, "title": title,
                   "journal": journal, "year": int(year) if year.isdigit() else None,
                   "sections": sections,
                   "url": f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmcid}/" if pmcid else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"}
        print(f"[pmc] full text {got}", end="\r")
        time.sleep(delay)
    print()

# ===========================================================================
# 3d. Local PDFs (guidelines etc.) dropped into data/pdfs/
# ===========================================================================
PDF_DIR = os.path.join(config.HERE, "data", "pdfs")

PDF_MAX_MB = 250          # skip anything bigger (scanned atlases etc.)
PDF_MAX_PAGES = 3000

def _pdf_excluded(rel: str, patterns: list[str]) -> bool:
    return any(re.search(p, rel, re.I) for p in patterns)

def fetch_pdfs(pdf_dir: str = PDF_DIR, exclude: list[str] | None = None) -> Iterator[dict]:
    """Every *.pdf under data/pdfs/ (recursive). Text is extracted once and cached in data/raw/pdf_cache/<hash>.json
    keyed on path+size+mtime, so re-runs are instant. Scanned PDFs (no text layer) are reported and skipped."""
    if not os.path.isdir(pdf_dir):
        return
    files = []
    for root, _, names in os.walk(pdf_dir):
        for f in names:
            if f.lower().endswith(".pdf"):
                files.append(os.path.join(root, f))
    files.sort()
    if not files:
        return
    try:
        from pypdf import PdfReader
    except ImportError:
        print("[pdf] pypdf not installed - run: run.bat deps"); return
    cache_dir = os.path.join(RAW_DIR, "pdf_cache"); os.makedirs(cache_dir, exist_ok=True)
    print(f"[pdf] {len(files)} PDFs under {pdf_dir}")
    excluded = 0
    for path in files:
        rel = os.path.relpath(path, pdf_dir)
        if exclude and _pdf_excluded(rel, exclude):
            excluded += 1; continue
        st = os.stat(path)
        key = hashlib.md5(f"{rel}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8", "replace")).hexdigest()[:16]
        cpath = os.path.join(cache_dir, key + ".json")
        if os.path.exists(cpath):
            try:
                rec = json.load(open(cpath, encoding="utf-8"))
                if rec.get("skip"):
                    continue
                print(f"[pdf] {rel}: cached ({rec.get('pages')} pages)"); yield rec; continue
            except Exception:
                pass
        if st.st_size > PDF_MAX_MB * 1024 * 1024:
            print(f"[pdf] {rel}: {st.st_size/1e6:,.0f} MB > {PDF_MAX_MB} MB - skipped (raise PDF_MAX_MB in ingest.py if needed)")
            json.dump({"skip": True, "reason": "too big"}, open(cpath, "w")); continue
        try:
            reader = PdfReader(path)
            n_pages = len(reader.pages)
            pages = []
            for i, pg in enumerate(reader.pages[:PDF_MAX_PAGES]):
                try:
                    pages.append(pg.extract_text() or "")
                except Exception:
                    pages.append("")
                if i % 200 == 199:
                    print(f"[pdf] {rel}: {i+1}/{n_pages} pages", end="\r")
        except Exception as e:
            print(f"[pdf] {rel}: {e!r}"); json.dump({"skip": True, "reason": repr(e)}, open(cpath, "w")); continue
        text = " ".join(" ".join(p.split()) for p in pages).encode("utf-8", "replace").decode("utf-8")
        words = len(text.split())
        if words < 300 or words / max(1, len(pages)) < 40:
            print(f"[pdf] {rel}: no usable text layer ({words} words / {len(pages)} pages) - scanned? run OCR first - skipped")
            json.dump({"skip": True, "reason": "no text"}, open(cpath, "w")); continue
        m = re.search(r"(19|20)\d{2}", rel)
        title = os.path.splitext(os.path.basename(rel))[0].replace("_", " ").replace(".", " ")
        rec = {"source": "pdf", "id": hashlib.md5(rel.encode("utf-8", "replace")).hexdigest()[:12], "title": title,
               "text": text, "pages": len(pages), "year": int(m.group(0)) if m else None,
               "folder": os.path.dirname(rel).replace(os.sep, "/"), "type": "textbook" if len(pages) > 150 else "pdf",
               "url": f"file:///{path.replace(os.sep, '/')}"}
        json.dump(rec, open(cpath, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[pdf] {rel}: {len(pages)} pages, {words:,} words")
        yield rec
    if excluded:
        print(f"[pdf] {excluded} files skipped by textbooks.pdf_exclude patterns")

def prune_pdfs(client, pdf_dir: str, exclude: list[str]) -> int:
    """Delete previously embedded chunks of PDFs that now match the exclude patterns."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    n = 0
    for root, _, names in os.walk(pdf_dir):
        for f in names:
            rel = os.path.relpath(os.path.join(root, f), pdf_dir)
            if f.lower().endswith(".pdf") and _pdf_excluded(rel, exclude):
                did = hashlib.md5(rel.encode("utf-8", "replace")).hexdigest()[:12]
                flt = Filter(must=[FieldCondition(key="source", match=MatchValue(value="pdf")),
                                   FieldCondition(key="doc_id", match=MatchValue(value=did))])
                c = client.count(config.COLLECTION, count_filter=flt).count
                if c:
                    client.delete(config.COLLECTION, points_selector=flt); n += c
    if n:
        print(f"[pdf] pruned {n} chunks of excluded PDFs from the vector DB")
    return n

# ===========================================================================
# 3e. OpenAlex - articles AND dissertations, with citation counts and OA PDF links
# ===========================================================================
OPENALEX = "https://api.openalex.org/works"

def _oa_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = []
    for w, idxs in inv.items():
        for i in idxs:
            pos.append((i, w))
    return " ".join(w for _, w in sorted(pos))

def _download_pdf_text(url: str, max_mb: int = 25, max_pages: int = 400) -> str:
    """Fetch a PDF (if the URL really is one) and return extracted text, else ''."""
    try:
        from pypdf import PdfReader
        import io
        r = requests.get(url, headers=UA, timeout=90, stream=True, allow_redirects=True)
        ct = r.headers.get("content-type", "")
        if r.status_code != 200 or ("pdf" not in ct and not url.lower().endswith(".pdf")):
            return ""
        buf, size = io.BytesIO(), 0
        for chunk in r.iter_content(65536):
            size += len(chunk)
            if size > max_mb * 1024 * 1024:
                return ""
            buf.write(chunk)
        buf.seek(0)
        if buf.read(5)[:4] != b"%PDF":
            return ""
        buf.seek(0)
        reader = PdfReader(buf)
        text = " ".join(" ".join((pg.extract_text() or "").split()) for pg in reader.pages[:max_pages])
        text = text.encode("utf-8", "replace").decode("utf-8")
        return text if len(text) > 1000 else ""
    except Exception:
        return ""

def fetch_openalex(search: str, n: int, types: list[str], since: int | None,
                   download_pdf: bool = False, pdf_max: int = 0, sort: str = "relevance") -> Iterator[dict]:
    filt = ["has_abstract:true"]
    if types:
        filt.append("type:" + "|".join(types))
    if since:
        filt.append(f"from_publication_date:{since}-01-01")
    params = {"search": search, "filter": ",".join(filt), "per-page": 200, "cursor": "*",
              "select": "id,doi,display_name,publication_year,type,cited_by_count,abstract_inverted_index,"
                        "primary_location,open_access,authorships,language"}
    if sort == "cited":
        params["sort"] = "cited_by_count:desc"   # default (no sort) = relevance to the search terms
    mailto = os.environ.get("OPENALEX_MAILTO", "")
    if mailto:
        params["mailto"] = mailto
    got, pdfs = 0, 0
    while got < n:
        data = _get(OPENALEX, params).json()
        results = data.get("results", [])
        if not results:
            break
        for w in results:
            if w.get("language") and w["language"] != "en":
                continue
            abstract = _oa_abstract(w.get("abstract_inverted_index"))
            if len(abstract) < 100:
                continue
            loc = w.get("primary_location") or {}
            src = (loc.get("source") or {}).get("display_name", "") or ""
            inst = ""
            for a in w.get("authorships", [])[:1]:
                inst = ", ".join(i.get("display_name", "") for i in a.get("institutions", [])[:2])
            oa = w.get("open_access") or {}
            pdf_url = loc.get("pdf_url") or oa.get("oa_url") or ""
            fulltext = ""
            if download_pdf and pdf_url and pdfs < pdf_max:
                fulltext = _download_pdf_text(pdf_url)
                if fulltext:
                    pdfs += 1
                time.sleep(0.2)
            rec = {"source": "openalex", "id": w["id"].rsplit("/", 1)[-1], "title": w.get("display_name", ""),
                   "text": abstract, "fulltext": fulltext, "year": w.get("publication_year"),
                   "type": w.get("type", ""), "cited_by": w.get("cited_by_count", 0), "venue": src,
                   "institution": inst, "doi": w.get("doi") or "",
                   "url": w.get("doi") or loc.get("landing_page_url") or w["id"]}
            yield rec
            got += 1
            if got >= n:
                break
        print(f"[openalex] {got} works ({pdfs} full-text PDFs)", end="\r")
        cur = data.get("meta", {}).get("next_cursor")
        if not cur:
            break
        params["cursor"] = cur
        time.sleep(0.15)
    print()

# ===========================================================================
# 3f. OAI-PMH harvester - any institutional repository (dissertations etc.), keyword-filtered locally
# ===========================================================================
OAI_NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "dc": "http://purl.org/dc/elements/1.1/",
          "oai_dc": "http://www.openarchives.org/OAI/2.0/oai_dc/"}
# DSpace 5/6, DSpace 7, EPrints, Fedora/Islandora, bepress, Pure ... - tried in order when the given URL is not an OAI endpoint
OAI_PATH_GUESSES = ["", "/server/oai/request", "/oai/request", "/dspace-oai/request", "/cgi/oai2", "/oai", "/oai2",
                    "/do/oai/", "/ws/oai", "/oai/oai2.php", "/OAI-PMH/"]
_oai_resolved: dict[str, tuple[str, str]] = {}

def _oai_get(endpoint, params, retries=4):
    r = _get(endpoint, params, retries=retries)
    root = ET.fromstring(r.content)
    if root.tag != f"{{{OAI_NS['oai']}}}OAI-PMH":
        raise ValueError(f"not an OAI-PMH response ({root.tag})")
    return root

def oai_resolve(endpoint: str) -> tuple[str, str]:
    """Find the real OAI base URL (repos move between /oai/request, /server/oai/request, /cgi/oai2 ...).
    Returns (base_url, repositoryName) or ('', reason)."""
    if endpoint in _oai_resolved:
        return _oai_resolved[endpoint]
    base = endpoint.rstrip("/")
    root_site = re.match(r"https?://[^/]+", base).group(0) if re.match(r"https?://[^/]+", base) else base
    candidates = [base] + [root_site + g for g in OAI_PATH_GUESSES if g]
    last = ""
    for cand in candidates:
        try:
            root = _oai_get(cand, {"verb": "Identify"}, retries=1)
            name = root.findtext(".//oai:Identify/oai:repositoryName", "", OAI_NS)
            real = root.findtext(".//oai:Identify/oai:baseURL", "", OAI_NS).strip() or cand
            if real.startswith("http://") and cand.startswith("https://"):
                real = "https://" + real[len("http://"):]
            try:                                    # some repos advertise a baseURL that itself 403s; keep the one that worked
                _oai_get(real, {"verb": "Identify"})
            except Exception:
                real = cand
            _oai_resolved[endpoint] = (real, name)
            return real, name
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:120]}"
            if isinstance(e, requests.ConnectionError):   # host itself is down - no point guessing paths
                break
            continue
    return "", last

def oai_list_sets(base: str) -> list[tuple[str, str]]:
    out, params = [], {"verb": "ListSets"}
    for _ in range(200):
        root = _oai_get(base, params)
        for st in root.findall(".//oai:set", OAI_NS):
            out.append((st.findtext("oai:setSpec", "", OAI_NS), st.findtext("oai:setName", "", OAI_NS)))
        tok = root.find(".//oai:resumptionToken", OAI_NS)
        if tok is None or not (tok.text or "").strip():
            break
        params = {"verb": "ListSets", "resumptionToken": tok.text.strip()}
        time.sleep(0.3)
    return out

def oai_set_size(base: str, set_spec: str, since=None) -> str:
    """completeListSize of ListRecords for a set (many repos report it in the first resumptionToken)."""
    params = {"verb": "ListRecords", "metadataPrefix": "oai_dc"}
    if set_spec: params["set"] = set_spec
    if since: params["from"] = f"{since}-01-01"
    try:
        root = _oai_get(base, params)
        err = root.find("oai:error", OAI_NS)
        if err is not None:
            return err.get("code", "error")
        n = len(root.findall(".//oai:record", OAI_NS))
        tok = root.find(".//oai:resumptionToken", OAI_NS)
        if tok is not None and tok.get("completeListSize"):
            return tok.get("completeListSize")
        return f"{n}+" if tok is not None and (tok.text or "").strip() else str(n)
    except Exception as e:
        return f"{type(e).__name__}"

OAI_SET_PATTERN = r"thes|dissert|etd|doctor|phd|medic|health|clinic|pharm|biomed|surg|nurs|hepat|gastro|urolog|physiol|biolog|life sci"

def oai_check(entries: list[dict], pattern: str = OAI_SET_PATTERN, since=None) -> list[dict]:
    """Verify every configured repository: real base URL, repository name, and the sets worth harvesting."""
    pat = re.compile(pattern, re.I)
    report = []
    for q in entries:
        ep = q.get("endpoint", "")
        if not ep:
            continue
        base, name = oai_resolve(ep)
        print(f"\n[oai-check] {q.get('name', ep)}")
        if not base:
            print(f"   FAILED  {ep}  ({name})"); report.append({**q, "ok": False, "error": name}); continue
        print(f"   OK      {name or '?'}  ->  {base}")
        try:
            sets = oai_list_sets(base)
        except Exception as e:
            sets = []; print(f"   (ListSets failed: {e!r})")
        hits = [(sp, nm) for sp, nm in sets if pat.search(nm or "") or pat.search(sp or "")]
        print(f"   {len(sets)} sets, {len(hits)} look medical/thesis-related:")
        sized = []
        for sp, nm in hits[:40]:
            size = oai_set_size(base, sp, since)
            sized.append({"set": sp, "name": nm, "records": size})
            print(f"      {sp:32s} {size:>8}  {nm[:70]}")
            time.sleep(0.3)
        if not sets:
            print(f"      (no sets; whole repository = {oai_set_size(base, '', since)} records since {since or 'ever'})")
        configured = q.get("sets") or ([q["set"]] if q.get("set") else [])
        report.append({**q, "ok": True, "base": base, "repository": name, "n_sets": len(sets),
                       "candidate_sets": sized, "configured_sets": configured})
    return report

def _oai_pdf_url(ids: list[str], rels: list[str], fmts: list[str]) -> str:
    for u in ids + rels:
        ul = u.lower()
        if ul.startswith("http") and (ul.endswith(".pdf") or "/bitstream/" in ul or "/download" in ul
                                      or "/bitstreams/" in ul or "/content" in ul or "fulltext" in ul):
            return u
    return ""

def fetch_oai_pmh(endpoint: str, keywords: list[str], set_spec="", max_scan: int = 20000,
                  since: int | None = None, name: str = "", types: str = "", download_pdf: bool = False,
                  pdf_max: int = 0, min_desc: int = 100) -> Iterator[dict]:
    """set_spec: one setSpec or a list of them. types: regex the dc:type must match (e.g. 'thesis|dissertation'); '' = any.
    keywords: at least one must appear in title+abstract ([] = keep everything in the set).
    download_pdf: also pull the PDF full text (dissertations = hundreds of pages) for up to pdf_max records."""
    base, rname = oai_resolve(endpoint)
    if not base:
        print(f"[oai] {name or endpoint}: endpoint not reachable ({rname})"); return
    kw = re.compile("|".join(re.escape(k) for k in keywords), re.I) if keywords else None
    tre = re.compile(types, re.I) if types else None
    sets = set_spec if isinstance(set_spec, list) else ([set_spec] if set_spec else [""])
    pdfs = 0
    for sp in sets:
        params = {"verb": "ListRecords", "metadataPrefix": "oai_dc"}
        if sp:
            params["set"] = sp
        if since:
            params["from"] = f"{since}-01-01"
        scanned = kept = 0
        type_seen: dict[str, int] = {}
        label = f"{name or rname or base}{' / ' + sp if sp else ''}"
        while scanned < max_scan:
            try:
                root = _oai_get(base, params)
            except Exception as e:
                print(f"[oai] {label}: {e!r}"); break
            err = root.find("oai:error", OAI_NS)
            if err is not None:
                if err.get("code") != "noRecordsMatch":
                    print(f"[oai] {label}: {err.get('code')} {err.text}")
                break
            for rec in root.findall(".//oai:record", OAI_NS):
                scanned += 1
                md = rec.find(".//oai_dc:dc", OAI_NS)
                if md is None:
                    continue
                g = lambda tag: [(" ".join(e.text.split()) if e.text else "") for e in md.findall(f"dc:{tag}", OAI_NS)]
                title = " ".join(g("title")[:1]); desc = " ".join(d for d in g("description") if d)
                types_ = g("type")
                for t in types_[:2]:
                    type_seen[t] = type_seen.get(t, 0) + 1
                if tre and not any(tre.search(t) for t in types_):
                    continue
                if len(desc) < min_desc or (kw and not kw.search(title + " " + desc)):
                    continue
                ids = g("identifier"); dates = g("date"); rels = g("relation")
                url = next((i for i in ids if i.startswith("http")), ids[0] if ids else "")
                year = next((int(d[:4]) for d in dates if d[:4].isdigit()), None)
                oid = rec.findtext("oai:header/oai:identifier", "", OAI_NS)
                rec_out = {"source": "oai", "id": hashlib.md5(oid.encode()).hexdigest()[:16], "title": title, "text": desc,
                           "year": year, "type": "; ".join(types_[:2]), "repo": name or rname or base, "url": url,
                           "creators": "; ".join(g("creator")[:3]), "subjects": "; ".join(g("subject")[:8]),
                           "institution": rname or name}
                if download_pdf and pdfs < pdf_max:
                    pu = _oai_pdf_url(ids, rels, g("format"))
                    if pu:
                        ft = _download_pdf_text(pu, max_mb=60, max_pages=1500)
                        if ft:
                            rec_out["fulltext"] = ft; rec_out["pdf_url"] = pu; pdfs += 1
                kept += 1
                yield rec_out
            tok = root.find(".//oai:resumptionToken", OAI_NS)
            print(f"[oai] {label}: scanned {scanned}, kept {kept}, pdfs {pdfs}", end="\r")
            if tok is None or not (tok.text or "").strip():
                break
            params = {"verb": "ListRecords", "resumptionToken": tok.text.strip()}
            time.sleep(0.5)
        print(f"[oai] {label}: scanned {scanned}, kept {kept}, pdfs {pdfs}")
        if kept == 0 and scanned >= 500 and tre:
            top = sorted(type_seen.items(), key=lambda x: -x[1])[:8]
            print(f"[oai] {label}: nothing matched types='{types}'. dc:type values seen: {top}")

# ===========================================================================
# 3g. Semantic Scholar (free, optional S2_API_KEY), arXiv (free), CORE (free key: core.ac.uk/services/api)
# ===========================================================================
S2_FIELDS = "paperId,title,abstract,year,venue,citationCount,externalIds,openAccessPdf,publicationTypes,journal"   # bulk endpoint has no tldr

def fetch_semantic_scholar(query: str, n: int, since: int | None = None, fields_of_study: str = "Medicine,Biology",
                           download_pdf: bool = False, pdf_max: int = 0, min_citations: int = 0) -> Iterator[dict]:
    """Bulk search (boolean syntax: cirrhosis + (rifaximin | midodrine); -term excludes; "phrase")."""
    hdr = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
    params = {"query": query, "fields": S2_FIELDS, "limit": min(1000, n)}
    if since: params["year"] = f"{since}-"
    if fields_of_study: params["fieldsOfStudy"] = fields_of_study
    got = pdfs = 0
    while got < n:
        try:
            r = _get("https://api.semanticscholar.org/graph/v1/paper/search/bulk", params, headers=hdr, retries=6, backoff=4.0)
        except Exception as e:
            print(f"[s2] {query[:50]}: {e!r}"); break
        js = r.json()
        for p in js.get("data", []):
            if got >= n: break
            abs_ = p.get("abstract") or ""
            tldr = (p.get("tldr") or {}).get("text") or ""
            if len(abs_) < 150:
                continue
            if (p.get("citationCount") or 0) < min_citations:
                continue
            ext = p.get("externalIds") or {}
            rec = {"source": "s2", "id": p["paperId"], "title": p.get("title") or "", "text": abs_ or tldr,
                   "tldr": tldr, "year": p.get("year"), "venue": (p.get("journal") or {}).get("name") or p.get("venue") or "",
                   "cited_by": p.get("citationCount") or 0, "pubtypes": p.get("publicationTypes") or [],
                   "doi": (ext.get("DOI") or "").lower(), "pmid": ext.get("PubMed") or "", "arxiv": ext.get("ArXiv") or "",
                   "url": f"https://www.semanticscholar.org/paper/{p['paperId']}"}
            pdf = (p.get("openAccessPdf") or {}).get("url") or ""
            if download_pdf and pdf and pdfs < pdf_max:
                ft = _download_pdf_text(pdf)
                if ft: rec["fulltext"] = ft; rec["pdf_url"] = pdf; pdfs += 1
            got += 1
            yield rec
        print(f"[s2] {query[:50]}: {got}/{js.get('total', '?')} kept, pdfs {pdfs}", end="\r")
        tok = js.get("token")
        if not tok or got >= n:
            break
        params = {"query": query, "fields": S2_FIELDS, "token": tok}
        if since: params["year"] = f"{since}-"
        if fields_of_study: params["fieldsOfStudy"] = fields_of_study
        time.sleep(1.2 if not hdr else 0.3)
    print()

ARXIV_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

def fetch_arxiv(query: str, n: int, since: int | None = None, categories: str = "",
                download_pdf: bool = False, pdf_max: int = 0) -> Iterator[dict]:
    """query uses arXiv API syntax on all: fields, e.g. 'all:cirrhosis AND (all:rifaximin OR all:midodrine)'.
    categories e.g. 'q-bio.TO,q-bio.QM,stat.AP' restricts to those; '' = any (medical ML often lives in cs.LG/eess)."""
    q = f"({query})"
    if categories:
        q += " AND (" + " OR ".join(f"cat:{c.strip()}" for c in categories.split(",") if c.strip()) + ")"
    got = pdfs = start = 0
    while got < n:
        params = {"search_query": q, "start": start, "max_results": min(100, n - got), "sortBy": "relevance"}
        try:
            r = _get("https://export.arxiv.org/api/query", params)
            root = ET.fromstring(r.content)
        except Exception as e:
            print(f"[arxiv] {query[:50]}: {e!r}"); break
        entries = root.findall("a:entry", ARXIV_NS)
        if not entries:
            break
        for e in entries:
            aid = (e.findtext("a:id", "", ARXIV_NS) or "").rsplit("/abs/", 1)[-1]
            pub = e.findtext("a:published", "", ARXIV_NS)
            year = int(pub[:4]) if pub[:4].isdigit() else None
            if since and year and year < since:
                continue
            summ = " ".join((e.findtext("a:summary", "", ARXIV_NS) or "").split())
            if len(summ) < 150:
                continue
            cats = [c.get("term") for c in e.findall("a:category", ARXIV_NS)]
            doi = (e.findtext("arxiv:doi", "", ARXIV_NS) or "").lower()
            rec = {"source": "arxiv", "id": aid, "title": " ".join((e.findtext("a:title", "", ARXIV_NS) or "").split()),
                   "text": summ, "year": year, "categories": cats, "doi": doi,
                   "authors": "; ".join(a.findtext("a:name", "", ARXIV_NS) for a in e.findall("a:author", ARXIV_NS)[:5]),
                   "url": f"https://arxiv.org/abs/{aid}"}
            if download_pdf and pdfs < pdf_max:
                ft = _download_pdf_text(f"https://arxiv.org/pdf/{aid}")
                if ft: rec["fulltext"] = ft; pdfs += 1
                time.sleep(1.0)
            got += 1
            yield rec
        start += len(entries)
        total = root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults", "")
        print(f"[arxiv] {query[:50]}: {got} kept of {start}/{total or '?'} scanned, pdfs {pdfs}", end="\r")
        if total.isdigit() and start >= int(total):
            break
        time.sleep(3.0)     # arXiv asks for >= 3 s between requests
    print()

def fetch_core(query: str, n: int, since: int | None = None, doc_type: str = "", fulltext: bool = True,
               fulltext_max: int = 300) -> Iterator[dict]:
    """CORE v3 works search (needs CORE_API_KEY - free for research at core.ac.uk/services/api).
    query: CORE Lucene syntax, e.g. '(title:cirrhosis OR abstract:cirrhosis)'; doc_type e.g. 'thesis' | 'research'."""
    key = os.environ.get("CORE_API_KEY", "")
    if not key:
        print("[core] CORE_API_KEY not set - register (free) at https://core.ac.uk/services/api and set the env var; skipping")
        return
    q = f"({query})"
    if since: q += f" AND yearPublished>={since}"
    if doc_type: q += f' AND documentType:"{doc_type}"'
    hdr = {"Authorization": f"Bearer {key}"}
    got = fts = 0
    params = {"q": q, "limit": min(100, n), "scroll": "true"}
    while got < n:
        try:
            r = _get("https://api.core.ac.uk/v3/search/works", params, headers=hdr, retries=6, backoff=5.0)
        except Exception as e:
            print(f"[core] {query[:50]}: {e!r}"); break
        js = r.json()
        results = js.get("results", [])
        if not results:
            break
        for w in results:
            if got >= n: break
            abs_ = " ".join((w.get("abstract") or "").split())
            if len(abs_) < 120:
                continue
            rec = {"source": "core", "id": str(w.get("id")), "title": w.get("title") or "", "text": abs_,
                   "year": w.get("yearPublished"), "doi": (w.get("doi") or "").lower(),
                   "type": w.get("documentType") or "", "publisher": w.get("publisher") or "",
                   "repo": "; ".join(d.get("name", "") for d in (w.get("dataProviders") or [])[:2] if isinstance(d, dict)),
                   "url": w.get("downloadUrl") or f"https://core.ac.uk/works/{w.get('id')}"}
            ft = w.get("fullText") or ""
            if fulltext and fts < fulltext_max and len(ft) > 2000:
                rec["fulltext"] = " ".join(ft.split())[:600_000]; fts += 1
            got += 1
            yield rec
        print(f"[core] {query[:50]}: {got}/{js.get('totalHits', '?')} kept, fulltext {fts}", end="\r")
        sid = js.get("scrollId")
        if not sid:
            break
        params = {"q": q, "limit": min(100, n), "scrollId": sid}
        time.sleep(1.0)
    print()

def dedupe_key(rec: dict) -> str:
    """Cross-source identity: PubMed id, else DOI, else arXiv id. '' = no key (never deduped)."""
    if rec.get("source") == "pubmed":
        return f"pmid:{rec['id']}"
    if rec.get("pmid"):
        return f"pmid:{rec['pmid']}"
    if rec.get("doi"):
        return f"doi:{rec['doi'].lower().replace('https://doi.org/', '')}"
    if rec.get("source") == "arxiv":
        return f"arxiv:{rec['id'].split('v')[0]}"
    if rec.get("arxiv"):
        return f"arxiv:{rec['arxiv']}"
    return ""

# ===========================================================================
# 3h. Open textbooks: NCBI Bookshelf open-access subset (StatPearls, LiverTox, Endotext ...), OpenStax, any open PDF URL
#     Open-access books on OAPEN/DOAB come through the OAI-PMH harvester (see queries.json -> oai_pmh, oai-oapen-books).
# ===========================================================================
BOOKS_DIR = os.path.join(config.HERE, "data", "books")
LITARCH = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/"

def _strip_xml_text(el) -> str:
    return " ".join("".join(el.itertext()).split())

def _nxml_to_record(xml_bytes: bytes, book: str, nbk: str) -> dict | None:
    """One Bookshelf chapter (.nxml, JATS/BITS) -> {title, text, nbk}. Section titles become '## ' headings."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        try:
            root = ET.fromstring(re.sub(rb"<!DOCTYPE[^>]*>", b"", xml_bytes, flags=re.S))
        except Exception:
            return None
    tag = lambda e: e.tag.split("}")[-1]
    title = ""
    for path in (".//book-part-meta//title-group/title", ".//book-part-meta//title", ".//front//title-group/title",
                 ".//article-title", ".//book-title", ".//title"):
        t = root.find(path)
        if t is not None and _strip_xml_text(t):
            title = _strip_xml_text(t); break
    body = root.find(".//body")
    if body is None:
        return None
    parent = {c: p for p in body.iter() for c in p}
    def inside(e, name):
        while e in parent:
            e = parent[e]
            if tag(e) == name:
                return True
        return False
    parts = []
    for e in body.iter():
        t = tag(e)
        if t == "sec":
            st = next((c for c in e if tag(c) in ("title", "label")), None)
            if st is not None and _strip_xml_text(st):
                parts.append("\n## " + _strip_xml_text(st))
        elif t == "p" and not inside(e, "p") and not inside(e, "table-wrap") and not inside(e, "fig"):
            txt = _strip_xml_text(e)
            if txt:
                parts.append(txt)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(parts)).strip()
    if len(text.split()) < 80:
        return None
    nbkid = ""
    for bid in root.iter():
        if tag(bid) in ("book-part-id", "book-id", "article-id"):
            v = _strip_xml_text(bid)
            if v.upper().startswith("NBK"):
                nbkid = v; break
    return {"title": title, "text": text, "nbk": nbkid}

def _litarch_index() -> list[tuple[str, str, str]]:
    """(relative file path, accession, title) for every open-access Bookshelf package."""
    r = _get(LITARCH + "file_list.csv")
    import csv, io
    rows = list(csv.reader(io.StringIO(r.content.decode("utf-8", "replace"))))
    if not rows:
        return []
    hdr = [h.strip().lower() for h in rows[0]]
    def col(*names):
        for n in names:
            for i, h in enumerate(hdr):
                if n in h:
                    return i
        return None
    fi, ai, ti = col("file"), col("accession"), col("title")
    out = []
    for row in rows[1:]:
        if fi is None or fi >= len(row):
            continue
        f = row[fi].strip()
        acc = row[ai].strip() if ai is not None and ai < len(row) else ""
        title = row[ti].strip() if ti is not None and ti < len(row) else ""
        if not title:                                # older lists have no title column - derive from file name
            title = os.path.basename(f).split("_")[0]
        out.append((f, acc, title))
    return out

def fetch_bookshelf(match: list[str], max_books: int = 10, max_mb: int = 3000, min_words: int = 80) -> Iterator[dict]:
    """Download matching open-access Bookshelf packages (tar.gz of .nxml chapters) and yield one record per chapter.
    match: case-insensitive substrings of the package title/file name, e.g. ['statpearls', 'livertox', 'endotext']."""
    os.makedirs(BOOKS_DIR, exist_ok=True)
    import tarfile
    try:
        idx = _litarch_index()
    except Exception as e:
        print(f"[bookshelf] cannot read {LITARCH}file_list.csv: {e!r}"); return
    pats = [m.lower() for m in match]
    def rank(row):
        blob = (row[2] + " " + row[0]).lower()
        return next((i for i, p in enumerate(pats) if p in blob), len(pats))
    hits = sorted([r for r in idx if rank(r) < len(pats)], key=rank)     # earlier match terms = higher priority
    print(f"[bookshelf] {len(idx)} open-access packages listed; {len(hits)} match {match}; taking the first {max_books} by match-term priority")
    for f, acc, title in hits[:max_books]:
        url = LITARCH + f.lstrip("/")
        local = os.path.join(BOOKS_DIR, os.path.basename(f))
        if not os.path.exists(local) or os.path.getsize(local) == 0:
            try:
                with requests.get(url, headers=UA, stream=True, timeout=120) as r:
                    r.raise_for_status()
                    size = 0
                    with open(local + ".part", "wb") as fh:
                        for chunk in r.iter_content(1 << 20):
                            size += len(chunk); fh.write(chunk)
                            if size > max_mb * 1024 * 1024:
                                raise RuntimeError(f"larger than {max_mb} MB - raise max_mb in queries.json")
                            print(f"[bookshelf] {title}: {size / 1e6:,.0f} MB", end="\r")
                os.replace(local + ".part", local); print()
            except Exception as e:
                print(f"\n[bookshelf] {title}: download failed: {e!r}")
                if os.path.exists(local + ".part"): os.remove(local + ".part")
                continue
        n = 0
        try:
            with tarfile.open(local, "r:*") as tar:
                for m in tar:
                    if not m.isfile() or not m.name.lower().endswith((".nxml", ".xml")):
                        continue
                    data = tar.extractfile(m).read()
                    rec = _nxml_to_record(data, title, acc)
                    if not rec or len(rec["text"].split()) < min_words:
                        continue
                    cid = rec["nbk"] or hashlib.md5(m.name.encode()).hexdigest()[:12]
                    n += 1
                    yield {"source": "textbook", "id": f"{acc or 'bookshelf'}_{cid}", "title": f"{title}: {rec['title']}",
                           "text": rec["text"], "book": title, "chapter": rec["title"], "type": "textbook chapter",
                           "url": f"https://www.ncbi.nlm.nih.gov/books/{rec['nbk']}/" if rec["nbk"] else f"https://www.ncbi.nlm.nih.gov/books/{acc}/",
                           "year": None}
        except Exception as e:
            print(f"[bookshelf] {title}: {e!r}")
        print(f"[bookshelf] {title}: {n} chapters")

OPENSTAX_API = "https://openstax.org/apps/cms/api/v2/pages/"

def fetch_openstax(match: list[str], max_books: int = 8, max_mb: int = 400, max_pages: int = 2500) -> Iterator[dict]:
    """OpenStax (CC BY) textbooks whose title matches; pulls the high-res PDF and yields one record per book (chunked later)."""
    try:
        r = _get(OPENSTAX_API, {"type": "books.Book", "fields": "title,slug,high_resolution_pdf_url", "limit": 200})
        items = r.json().get("items", [])
    except Exception as e:
        print(f"[openstax] API failed: {e!r}"); return
    pats = [m.lower() for m in match]
    hits = [it for it in items if any(p in it.get("title", "").lower() for p in pats)]
    print(f"[openstax] {len(items)} books listed; {len(hits)} match {match}: {[h['title'] for h in hits]}")
    for it in hits[:max_books]:
        url = it.get("high_resolution_pdf_url") or it.get("low_resolution_pdf_url") or ""
        if not url:
            print(f"[openstax] {it['title']}: no PDF url"); continue
        text = _download_pdf_text(url, max_mb=max_mb, max_pages=max_pages)
        if not text:
            print(f"[openstax] {it['title']}: PDF download/extract failed ({url})"); continue
        print(f"[openstax] {it['title']}: {len(text.split()):,} words")
        yield {"source": "textbook", "id": "openstax_" + it.get("slug", _slug(it["title"])), "title": it["title"],
               "text": text, "book": it["title"], "chapter": "", "type": "textbook",
               "url": f"https://openstax.org/details/books/{it.get('slug', '')}", "year": None}

def fetch_pdf_urls(entries: list[dict], max_mb: int = 400, max_pages: int = 2500) -> Iterator[dict]:
    """Any open PDF by URL: [{"title": "...", "url": "https://.../Full.pdf", "year": 2021}] (LibreTexts, OTL, publisher OA ...)."""
    for e in entries:
        url = e.get("url", "")
        if not url:
            continue
        text = _download_pdf_text(url, max_mb=max_mb, max_pages=max_pages)
        if not text:
            print(f"[pdf-url] {e.get('title', url)}: download/extract failed"); continue
        print(f"[pdf-url] {e.get('title', url)}: {len(text.split()):,} words")
        yield {"source": "textbook", "id": "url_" + hashlib.md5(url.encode()).hexdigest()[:12], "title": e.get("title") or url,
               "text": text, "book": e.get("title") or url, "chapter": "", "type": e.get("type", "textbook"),
               "url": url, "year": e.get("year")}

# ===========================================================================
# 4. Optional: DrugBank (requires your own licensed XML export)
# ===========================================================================
def fetch_drugbank(xml_path: str, topic: str) -> Iterator[dict]:
    ns = {"db": "http://www.drugbank.ca"}
    topic_l = topic.lower()
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag != f"{{{ns['db']}}}drug":
            continue
        name = el.findtext("db:name", "", ns)
        desc = el.findtext("db:description", "", ns) or ""
        ind = el.findtext("db:indication", "", ns) or ""
        moa = el.findtext("db:mechanism-of-action", "", ns) or ""
        pd = el.findtext("db:pharmacodynamics", "", ns) or ""
        blob = f"{desc} {ind} {moa}".lower()
        if topic_l in blob:
            dbid = el.findtext("db:drugbank-id[@primary='true']", "", ns)
            yield {"source": "drugbank", "id": dbid, "title": name,
                   "text": f"{name}. Indication: {ind} Mechanism: {moa} Pharmacodynamics: {pd}",
                   "url": f"https://go.drugbank.com/drugs/{dbid}"}
        el.clear()

# ===========================================================================
# 5. Records -> chunks with payloads
# ===========================================================================
def to_chunks(rec: dict, topic: str) -> Iterator[tuple[str, str, dict]]:
    """Yield (point_id, text_to_embed, payload)."""
    src = rec["source"]
    common = {"source": src, "doc_id": rec["id"], "title": rec.get("title", ""),
              "url": rec.get("url", ""), "year": rec.get("year"), "topic": topic}
    if src == "pubmed":
        text = f"{rec['title']}\n{rec['text']}"
        for i, ch in enumerate(_chunk_words(text, 400, 60)):
            yield _pid(src, rec["id"], i), ch, {**common, "text": ch, "journal": rec["journal"],
                                                 "mesh": rec["mesh"], "pubtypes": rec["pubtypes"], "chunk": i}
    elif src == "clinicaltrials":
        head = (f"{rec['title']} [{rec['status']}; phases: {', '.join(rec['phases']) or 'n/a'}; "
                f"conditions: {', '.join(rec['conditions'][:5])}]\n"
                f"Interventions: {' | '.join(rec['interventions']) or 'n/a'}\n"
                f"Primary outcomes: {' | '.join(rec['primary_outcomes']) or 'n/a'}\n"
                f"Summary: {rec['summary']}")
        chunks = [head] + ([f"{rec['title']} - detail: {c}" for c in _chunk_words(rec["detail"], 350, 50)] if rec["detail"] else [])
        for i, ch in enumerate(chunks):
            yield _pid(src, rec["id"], i), ch, {**common, "text": ch, "status": rec["status"],
                                                 "phases": rec["phases"], "chunk": i}
    elif src == "fda_label":
        head = f"{rec['title']}\n"
        for i, ch in enumerate(_chunk_words(rec["text"], 350, 50)):
            yield _pid(src, rec["id"], i), head + ch, {**common, "text": ch, "drug": rec["drug"],
                                                          "section": rec["section"], "chunk": i}
    elif src == "pmc":
        i = 0
        for stitle, txt in rec["sections"]:
            for ch in _chunk_words(txt, 350, 50):
                head = f"{rec['title']}" + (f" - {stitle}" if stitle else "") + "\n"
                yield _pid(src, rec["id"], i), head + ch, {**common, "text": ch, "section": stitle,
                                                              "journal": rec.get("journal", ""), "pmid": rec.get("pmid", ""), "chunk": i}
                i += 1
    elif src == "openalex":
        meta = {**common, "type": rec.get("type", ""), "cited_by": rec.get("cited_by", 0),
                "journal": rec.get("venue", ""), "institution": rec.get("institution", "")}
        head = f"{rec['title']} [{rec.get('type','')}; {rec.get('institution') or rec.get('venue','')}; cited by {rec.get('cited_by',0)}]\n"
        abs_chunks = _chunk_words(rec["text"], 350, 50)   # some OpenAlex 'abstracts' are full-text dumps
        i = 0
        for ch in abs_chunks:
            yield _pid(src, rec["id"], i), head + ch, {**meta, "text": ch, "section": "abstract", "chunk": i}
            i += 1
        if rec.get("fulltext"):
            for ch in _chunk_words(rec["fulltext"], 350, 50):
                yield _pid(src, rec["id"], i), f"{rec['title']}\n{ch}", {**meta, "text": ch, "section": "fulltext", "chunk": i}
                i += 1
    elif src == "oai":
        meta = {**common, "type": rec.get("type", ""), "repo": rec.get("repo", ""),
                "institution": rec.get("institution", rec.get("repo", ""))}
        head = f"{rec['title']} [{rec.get('type','')}; {rec.get('repo','')}]\n"
        i = 0
        for ch in _chunk_words(rec["text"], 350, 50):
            yield _pid(src, rec["id"], i), head + ch, {**meta, "text": ch, "section": "abstract", "chunk": i}
            i += 1
        if rec.get("fulltext"):
            for ch in _chunk_words(rec["fulltext"], 350, 50):
                yield _pid(src, rec["id"], i), f"{rec['title']}\n{ch}", {**meta, "text": ch, "section": "fulltext", "chunk": i}
                i += 1
    elif src in ("s2", "arxiv", "core"):
        meta = {**common, "type": rec.get("type", "") or "; ".join(rec.get("pubtypes", []) or []),
                "journal": rec.get("venue", "") or rec.get("publisher", ""), "cited_by": rec.get("cited_by", 0),
                "repo": rec.get("repo", ""), "doi": rec.get("doi", "")}
        head = f"{rec['title']}\n"
        if rec.get("tldr"):
            head += f"TL;DR: {rec['tldr']}\n"
        i = 0
        for ch in _chunk_words(rec["text"], 350, 50):
            yield _pid(src, rec["id"], i), head + ch, {**meta, "text": ch, "section": "abstract", "chunk": i}
            i += 1
        if rec.get("fulltext"):
            for ch in _chunk_words(rec["fulltext"], 350, 50):
                yield _pid(src, rec["id"], i), f"{rec['title']}\n{ch}", {**meta, "text": ch, "section": "fulltext", "chunk": i}
                i += 1
    elif src == "textbook":
        meta = {**common, "type": rec.get("type", "textbook"), "journal": rec.get("book", ""), "book": rec.get("book", ""),
                "chapter": rec.get("chapter", "")}
        head = rec["title"] + "\n"
        for i, ch in enumerate(_chunk_words(rec["text"], 400, 60)):
            yield _pid(src, rec["id"], i), head + ch, {**meta, "text": ch, "chunk": i}
    elif src == "pdf":
        meta = {**common, "type": rec.get("type", "pdf"), "book": rec["title"] if rec.get("type") == "textbook" else "",
                "folder": rec.get("folder", "")}
        size = 400 if rec.get("type") == "textbook" else 350
        for i, ch in enumerate(_chunk_words(rec["text"], size, 60)):
            yield _pid(src, rec["id"], i), f"{rec['title']}\n{ch}", {**meta, "text": ch, "chunk": i}
    else:  # opentargets, drugbank - already one short record each
        yield _pid(src, rec["id"], 0), f"{rec['title']}\n{rec['text']}", {**common, "text": rec["text"],
                                                                          "kind": rec.get("kind", ""), "chunk": 0}

# ===========================================================================
# 6. Embedding + Qdrant
# ===========================================================================
def get_embedder(device: str):
    from sentence_transformers import SentenceTransformer
    print(f"[embed] loading {config.EMBED_MODEL} on {device}")
    m = SentenceTransformer(config.EMBED_MODEL, trust_remote_code=True, device=device)
    m.max_seq_length = 1024   # chunks are ~350 words (~500 tokens); 8192 x batch blows 16 GB VRAM
    return m

def embed_docs(model, texts: list[str]):
    texts = [" ".join(t.split()[:700]) for t in texts]   # belt and braces
    return model.encode([f"search_document: {t}" for t in texts], batch_size=16,
                        normalize_embeddings=True, show_progress_bar=False)

def embed_query(model, q: str):
    return model.encode(f"search_query: {q}", normalize_embeddings=True)

def get_qdrant():
    from qdrant_client import QdrantClient
    if config.QDRANT_URL:
        return QdrantClient(url=config.QDRANT_URL)
    return QdrantClient(path=config.QDRANT_PATH)  # embedded; one process at a time

def ensure_collection(client):
    from qdrant_client.models import Distance, VectorParams, PayloadSchemaType
    if not client.collection_exists(config.COLLECTION):
        client.create_collection(config.COLLECTION,
                                 vectors_config=VectorParams(size=config.EMBED_DIM, distance=Distance.COSINE))
        for field, schema in [("source", PayloadSchemaType.KEYWORD), ("topic", PayloadSchemaType.KEYWORD),
                              ("year", PayloadSchemaType.INTEGER), ("doc_id", PayloadSchemaType.KEYWORD)]:
            client.create_payload_index(config.COLLECTION, field, schema)

def upsert_chunks(client, embedder, chunk_iter, batch=64):
    from qdrant_client.models import PointStruct
    buf, total = [], 0
    def flush():
        nonlocal buf, total
        if not buf:
            return
        vecs = embed_docs(embedder, [t for _, t, _ in buf])
        client.upsert(config.COLLECTION, points=[
            PointStruct(id=pid, vector=v.tolist(), payload=pl) for (pid, _, pl), v in zip(buf, vecs)])
        total += len(buf)
        print(f"[qdrant] upserted {total}", end="\r")
        buf = []
    for item in chunk_iter:
        buf.append(item)
        if len(buf) >= batch:
            flush()
    flush()
    print()
    return total

# ===========================================================================
# main
# ===========================================================================
def _cache_or_fetch(name: str, gen) -> list[dict]:
    path = os.path.join(RAW_DIR, name + ".jsonl")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        print(f"[cache] {name}: {len(recs)} records from {path}")
        return recs
    recs = list(gen)
    with open(path, "w", encoding="utf-8", errors="replace") as f:   # PDF text can carry lone surrogates
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[cache] {name}: saved {len(recs)} records")
    return recs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", type=str, help="disease / condition / mechanism to ingest")
    ap.add_argument("--pubmed", type=int, default=0, help="max PubMed abstracts")
    ap.add_argument("--trials", type=int, default=0, help="max ClinicalTrials.gov studies")
    ap.add_argument("--opentargets", action="store_true", help="pull OpenTargets targets + known drugs")
    ap.add_argument("--drugbank_xml", type=str, default="", help="path to licensed DrugBank full database.xml")
    ap.add_argument("--since", type=int, default=None, help="PubMed: only papers from this year on")
    ap.add_argument("--device", type=str, default=None, help="embedding device (default: RAG GPU from config)")
    ap.add_argument("--refresh", action="store_true", help="ignore cached raw pulls")
    ap.add_argument("--fetch_only", action="store_true", help="download + cache every source, skip embedding (safe while RAFT/query hold the DB)")
    ap.add_argument("--stats", action="store_true", help="print collection stats and exit")
    ap.add_argument("--oai_check", action="store_true", help="verify every oai_pmh repository in --queries (base URL, sets, sizes) and exit")
    ap.add_argument("--queries", type=str, default="", help="JSON file of named queries (see queries.json)")
    ap.add_argument("--pubmed_query", type=str, default="", help="full PubMed query; --topic then only tags the data")
    ap.add_argument("--filters", type=str, default="", help='extra PubMed filter, e.g. \'"humans"[MeSH] AND English[lang]\'')
    args = ap.parse_args()

    if args.oai_check:
        spec = json.load(open(args.queries or "queries.json", encoding="utf-8"))
        rep = oai_check(spec.get("oai_pmh", []), since=spec.get("since"))
        out = os.path.join(config.HERE, "data", "oai_check.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(rep, open(out, "w", encoding="utf-8"), indent=1)
        ok = [r for r in rep if r.get("ok")]
        print(f"\n[oai-check] {len(ok)}/{len(rep)} repositories reachable -> {out}")
        print("Paste the setSpec values you want into queries.json -> oai_pmh[].sets, set \"enabled\": true, then run.bat corpus")
        return

    if args.stats:
        c = get_qdrant()
        if not c.collection_exists(config.COLLECTION):
            print("collection does not exist yet"); return
        info = c.get_collection(config.COLLECTION)
        print(f"points: {info.points_count}")
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        for src in ["pubmed", "pmc", "openalex", "oai", "s2", "arxiv", "core", "textbook", "clinicaltrials", "opentargets", "fda_label", "pdf", "drugbank"]:
            n = c.count(config.COLLECTION, count_filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=src))])).count
            print(f"  {src:15s} {n}")
        c.close(); return

    # ---- build job list: one per topic tag ------------------------------------------
    jobs = []
    if args.queries:
        spec = json.load(open(args.queries, encoding="utf-8"))
        gfilters = spec.get("filters", "")
        gsince = spec.get("since", args.since)
        for q in spec["queries"]:
            jobs.append(dict(
                name=q["name"], pubmed=q.get("pubmed", ""), n_pubmed=q.get("max_pubmed", spec.get("max_pubmed", 1500)),
                filters=q.get("filters", gfilters), since=q.get("since", gsince),
                trials_cond=q.get("trials_cond", ""), trials_intr=q.get("trials_intr", ""), trials_term=q.get("trials_term", ""),
                n_trials=q.get("max_trials", spec.get("max_trials", 300)),
                opentargets=q.get("opentargets", ""), drugbank=args.drugbank_xml,
                fulltext=q.get("fulltext", False), fulltext_max=q.get("fulltext_max", 200)))
        if spec.get("fda_labels"):
            jobs.append(dict(name="fda-labels", pubmed="", n_pubmed=0, filters="", since=None,
                             trials_cond="", trials_intr="", trials_term="", n_trials=0, opentargets="",
                             drugbank="", fulltext=False, fulltext_max=0, fda=spec["fda_labels"]))
        for q in spec.get("openalex", []):
            jobs.append(dict(name=q["name"], pubmed="", n_pubmed=0, filters="", since=None,
                             trials_cond="", trials_intr="", trials_term="", n_trials=0, opentargets="",
                             drugbank="", fulltext=False, fulltext_max=0, openalex=q))
        for q in spec.get("oai_pmh", []):
            if not q.get("endpoint") or q.get("enabled") is False:
                continue
            jobs.append(dict(name=q["name"], pubmed="", n_pubmed=0, filters="", since=None,
                             trials_cond="", trials_intr="", trials_term="", n_trials=0, opentargets="",
                             drugbank="", fulltext=False, fulltext_max=0, oai=q))
        for key in ("semantic_scholar", "arxiv", "core"):
            for q in spec.get(key, []):
                if q.get("enabled") is False or not q.get("query"):
                    continue
                jobs.append(dict(name=q["name"], pubmed="", n_pubmed=0, filters="", since=None,
                                 trials_cond="", trials_intr="", trials_term="", n_trials=0, opentargets="",
                                 drugbank="", fulltext=False, fulltext_max=0, **{key: q}))
        tb = spec.get("textbooks", {})
        if tb and tb.get("enabled", True):
            jobs.append(dict(name="textbooks", pubmed="", n_pubmed=0, filters="", since=None,
                             trials_cond="", trials_intr="", trials_term="", n_trials=0, opentargets="",
                             drugbank="", fulltext=False, fulltext_max=0, textbooks=tb))
        if spec.get("pdfs", True):
            jobs.append(dict(name="local-pdfs", pubmed="", n_pubmed=0, filters="", since=None,
                             trials_cond="", trials_intr="", trials_term="", n_trials=0, opentargets="",
                             drugbank="", fulltext=False, fulltext_max=0, pdfs=True))
    else:
        if not args.topic:
            ap.error("--topic or --queries is required")
        jobs.append(dict(name=args.topic, pubmed=(args.pubmed_query or args.topic) if args.pubmed else "",
                         n_pubmed=args.pubmed, filters=args.filters, since=args.since,
                         trials_cond=args.topic if args.trials else "", trials_intr="", trials_term="", n_trials=args.trials,
                         opentargets=args.topic if args.opentargets else "", drugbank=args.drugbank_xml,
                         fulltext=False, fulltext_max=0))

    embedder = client = None
    grand = 0
    pdf_exclude = (spec.get("textbooks", {}) or {}).get("pdf_exclude", []) if args.queries else []
    seen_keys: set[str] = set()
    deferred: list[str] = []
    done_dir = os.path.join(RAW_DIR, "_done"); os.makedirs(done_dir, exist_ok=True)
    def _sig(slug):
        """Signature of this job's cache files; unchanged signature => already embedded, skip."""
        parts = []
        if slug == "local-pdfs":
            for root, _, names in os.walk(PDF_DIR):
                for f in sorted(names):
                    if f.lower().endswith(".pdf"):
                        st = os.stat(os.path.join(root, f)); parts.append(f"{f}:{st.st_size}:{int(st.st_mtime)}")
            return "|".join(parts)
        for f in sorted(os.listdir(RAW_DIR)):
            if f.endswith(f"_{slug}.jsonl"):
                st = os.stat(os.path.join(RAW_DIR, f)); parts.append(f"{f}:{st.st_size}:{int(st.st_mtime)}")
        return "|".join(parts)
    for j in jobs:
        slug = _slug(j["name"])
        print("\n" + "=" * 70 + f"\n[job] {j['name']}\n" + "=" * 70)
        if args.refresh:
            for f in os.listdir(RAW_DIR):
                if f.endswith(f"_{slug}.jsonl"):
                    os.remove(os.path.join(RAW_DIR, f))
        records: list[dict] = []
        try:
            if j["pubmed"]:
                pm = _cache_or_fetch(f"pubmed_{slug}", fetch_pubmed(j["pubmed"], j["n_pubmed"], j["since"], j["filters"]))
                records += pm
                if j.get("fulltext") and pm:
                    records += _cache_or_fetch(f"pmc_{slug}", fetch_pmc_fulltext([r["id"] for r in pm], j["fulltext_max"]))
            if j.get("openalex"):
                q = j["openalex"]
                records += _cache_or_fetch(f"openalex_{slug}", fetch_openalex(
                    q["search"], q.get("max", 200), q.get("types", ["dissertation"]), q.get("since"),
                    q.get("download_pdf", False), q.get("pdf_max", 0), q.get("sort", "relevance")))
            if j.get("oai"):
                q = j["oai"]
                records += _cache_or_fetch(f"oai_{slug}", fetch_oai_pmh(
                    q["endpoint"], q.get("keywords", []), q.get("sets") or q.get("set", ""), q.get("max_scan", 20000),
                    q.get("since"), q["name"], q.get("types", ""), q.get("download_pdf", False), q.get("pdf_max", 0)))
            if j.get("semantic_scholar"):
                q = j["semantic_scholar"]
                records += _cache_or_fetch(f"s2_{slug}", fetch_semantic_scholar(
                    q["query"], q.get("max", 500), q.get("since", gsince if args.queries else None),
                    q.get("fields_of_study", "Medicine,Biology"), q.get("download_pdf", False), q.get("pdf_max", 0),
                    q.get("min_citations", 0)))
            if j.get("arxiv"):
                q = j["arxiv"]
                records += _cache_or_fetch(f"arxiv_{slug}", fetch_arxiv(
                    q["query"], q.get("max", 200), q.get("since"), q.get("categories", ""),
                    q.get("download_pdf", False), q.get("pdf_max", 0)))
            if j.get("core"):
                q = j["core"]
                records += _cache_or_fetch(f"core_{slug}", fetch_core(
                    q["query"], q.get("max", 300), q.get("since"), q.get("doc_type", ""),
                    q.get("fulltext", True), q.get("fulltext_max", 300)))
            if j.get("textbooks"):
                tb = j["textbooks"]
                if tb.get("bookshelf"):
                    b = tb["bookshelf"]
                    records += _cache_or_fetch(f"bookshelf_{slug}", fetch_bookshelf(
                        b.get("match", ["statpearls"]), b.get("max_books", 10), b.get("max_mb", 3000)))
                if tb.get("openstax"):
                    o = tb["openstax"]
                    records += _cache_or_fetch(f"openstax_{slug}", fetch_openstax(
                        o.get("match", []), o.get("max_books", 8), o.get("max_mb", 400), o.get("max_pages", 2500)))
                if tb.get("pdf_urls"):
                    records += _cache_or_fetch(f"pdfurls_{slug}", fetch_pdf_urls(tb["pdf_urls"]))
            if j.get("fda"):
                records += _cache_or_fetch(f"fda_{slug}", fetch_fda_labels(j["fda"]))
            if j.get("pdfs"):
                records += list(fetch_pdfs(exclude=pdf_exclude))   # per-file text cache inside
            if j["trials_cond"] or j["trials_intr"] or j["trials_term"]:
                records += _cache_or_fetch(f"trials_{slug}", fetch_trials(j["trials_cond"], j["n_trials"], j["trials_intr"], j["trials_term"]))
            if j["opentargets"]:
                records += _cache_or_fetch(f"opentargets_{slug}", fetch_opentargets(j["opentargets"]))
            if j["drugbank"]:
                records += _cache_or_fetch(f"drugbank_{slug}", fetch_drugbank(j["drugbank"], j["name"]))
        except Exception as e:
            print(f"[job] {j['name']} FAILED during fetch: {e!r} - continuing with what was cached")
        # cross-source dedupe: the same paper from PubMed + S2 + CORE + OpenAlex is embedded once (first job wins)
        uniq, dups = [], 0
        for r in records:
            k = dedupe_key(r)
            if k and k in seen_keys:
                dups += 1; continue
            if k: seen_keys.add(k)
            uniq.append(r)
        if dups:
            print(f"[dedupe] {j['name']}: {dups} records already ingested from another source - skipped")
        records = uniq
        if not records:
            print(f"[job] {j['name']}: no records"); continue
        sig_path = os.path.join(done_dir, slug + ".sig"); sig = _sig(slug)
        if sig and os.path.exists(sig_path) and open(sig_path).read() == sig and not args.refresh:
            print(f"[job] {j['name']}: unchanged since last embed - skipped ({len(records)} records)"); continue
        if args.fetch_only or deferred:
            deferred.append(j["name"]); print(f"[job] {j['name']}: fetched+cached, embedding deferred"); continue
        if client is None:
            try:
                client = get_qdrant(); ensure_collection(client)
            except RuntimeError as e:
                if "already accessed" not in str(e):
                    raise
                print("\n[qdrant] the vector DB is open in another process (RAFT / query / retrieve). "
                      "Continuing in FETCH-ONLY mode: every job is downloaded and cached now; run  run.bat corpus  again "
                      "when that process finishes and only the embedding step remains.\n")
                client = None; deferred.append(j["name"]); continue
        if embedder is None:
            embedder = get_embedder(args.device or config.pick_gpu(config.RAG_GPU_NAME))
        if j.get("pdfs") and pdf_exclude:
            prune_pdfs(client, PDF_DIR, pdf_exclude)
        n = upsert_chunks(client, embedder, (ch for r in records for ch in to_chunks(r, j["name"])))
        grand += n
        print(f"[job] {j['name']}: {len(records)} records -> {n} chunks")
        if sig:
            open(sig_path, "w").write(_sig(slug))
    if client is not None:
        print(f"\n[done] {grand} chunks upserted into '{config.COLLECTION}' at {config.QDRANT_URL or config.QDRANT_PATH}")
        client.close()
    elif not deferred:
        print("nothing ingested")
    if deferred:
        print(f"\n[deferred] {len(deferred)} jobs fetched but NOT embedded (vector DB busy or --fetch_only): "
              f"{', '.join(deferred[:8])}{' ...' if len(deferred) > 8 else ''}\n"
              f"Run  run.bat corpus  again once RAFT / query has finished - cached pulls are reused, only embedding runs.")
        sys.exit(2)

if __name__ == "__main__":
    main()
