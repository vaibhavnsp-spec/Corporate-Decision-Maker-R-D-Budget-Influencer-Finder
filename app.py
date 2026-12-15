import html
import io
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from urllib.parse import quote_plus
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import streamlit as st

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Corporate R&D Decision-Maker Intelligence | OpenAlex",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.9rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
    .sub-header {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.0rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .division-pill {
        display: inline-block;
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        color: #1E3A8A;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.82rem;
        margin: 3px 6px 3px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_URL = "https://api.openalex.org"
EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

KM_DIVISION_KEYWORDS = (
    "knowledge management",
    "information resource",
    "library",
    "libraries",
    "information services",
    "scientific information",
    "medical affairs",
    "intellectual property",
    "patent",
    "r&d center",
    "research center",
    "corporate r&d",
    "innovation center",
)

CORPORATE_SECTORS = {
    "All Corporate Sectors": None,
    "💻 IT, Software, AI & Telecom": {"17", "18"},
    "💊 Pharma, Biotech & Life Sciences": {"30", "13", "24"},
    "🏥 Healthcare, Hospitals & Diagnostics": {"27", "36", "29", "35"},
    "⚙️ Engineering, Manufacturing & Automotive": {"22", "25", "31", "26"},
    "🧪 Chemicals, Energy & Petrochemicals": {"16", "15", "21", "23", "19"},
    "🌾 Agri-Business, Food & Consumer Goods": {"11", "34"},
    "💼 Banking, Finance & Management": {"14", "20", "33", "32", "12"},
}

FIELD_ID_TO_CORP_SECTOR = {}
for _sec_label, _fids in CORPORATE_SECTORS.items():
    if _fids:
        for _fid in _fids:
            FIELD_ID_TO_CORP_SECTOR[_fid] = _sec_label


# -----------------------------------------------------------------------------
# API KEYS & OPENALEX HELPERS
# -----------------------------------------------------------------------------
def get_api_key() -> str:
    key = ""
    try:
        key = st.secrets.get("OPENALEX_API_KEY", "")
    except Exception:
        key = os.environ.get("OPENALEX_API_KEY", "")
    return st.session_state.get("user_api_key", key).strip()


def get_gemini_api_key() -> str:
    key = ""
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        key = os.environ.get("GEMINI_API_KEY", "")
    return st.session_state.get("user_gemini_key", key).strip()


def oa_get(endpoint: str, params: dict, api_key_override: str = "") -> dict:
    url = f"{BASE_URL}{endpoint}"
    req_params = dict(params)
    api_key = api_key_override or get_api_key()
    if api_key:
        req_params["api_key"] = api_key
    else:
        req_params.setdefault("mailto", "corporate-outreach@example.org")

    for attempt in range(3):
        try:
            resp = requests.get(url, params=req_params, timeout=30)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
        except requests.RequestException:
            if attempt == 2:
                return {}
            time.sleep(0.6)
    return {}


def classify_corporate_sector(topics_list: list) -> str:
    if not topics_list:
        return "🌐 Diversified / Other R&D"
    sector_scores = {}
    for idx, t in enumerate(topics_list[:10]):
        field_obj = t.get("field") or {}
        fid = (
            (field_obj.get("id") or "")
            .replace("https://openalex.org/fields/", "")
            .replace("https://openalex.org/", "")
        )
        cnt = int(t.get("count") or (10 - idx))
        sec = FIELD_ID_TO_CORP_SECTOR.get(fid)
        if sec:
            sector_scores[sec] = sector_scores.get(sec, 0) + cnt
    if not sector_scores:
        return "🌐 Diversified / Other R&D"
    return max(sector_scores.items(), key=lambda x: x[1])[0]


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_indian_corporates(api_key_str: str = "") -> pd.DataFrame:
    """Fetch active Indian corporate organizations (type:company,country_code:IN) from OpenAlex."""
    records = []
    seen_ids = set()
    select_cols = "id,display_name,ror,homepage_url,geo,works_count,cited_by_count,summary_stats,topics"

    def _parse_corp(item: dict):
        raw_id = item.get("id", "")
        short_id = raw_id.replace("https://openalex.org/", "")
        if not short_id or short_id in seen_ids:
            return
        seen_ids.add(short_id)

        name = (item.get("display_name") or "").strip()
        if not name:
            return
        city = ((item.get("geo") or {}).get("city") or "").strip()
        works_cnt = int(item.get("works_count") or 0)
        cited_cnt = int(item.get("cited_by_count") or 0)
        stats = item.get("summary_stats") or {}
        h_idx = int(stats.get("h_index") or 0)
        sector = classify_corporate_sector(item.get("topics") or [])
        label = f"{name} — {city} [{sector.split(' ', 1)[-1]}]" if city else f"{name} [{sector.split(' ', 1)[-1]}]"

        records.append(
            {
                "id": short_id,
                "name": name,
                "city": city,
                "sector": sector,
                "label": label,
                "homepage_url": item.get("homepage_url") or "",
                "ror": item.get("ror") or "—",
                "works_count": works_cnt,
                "cited_by_count": cited_cnt,
                "h_index": h_idx,
            }
        )

    if api_key_str:
        cursor = "*"
        while cursor:
            data = oa_get(
                "/institutions",
                {
                    "filter": "country_code:IN,type:company,works_count:>0",
                    "per_page": 200,
                    "cursor": cursor,
                    "select": select_cols,
                },
                api_key_override=api_key_str,
            )
            results = data.get("results", [])
            if not results:
                break
            for item in results:
                _parse_corp(item)
            cursor = (data.get("meta") or {}).get("next_cursor")
    else:
        for page_num in range(1, 35):
            data = oa_get(
                "/institutions",
                {
                    "filter": "country_code:IN,type:company,works_count:>0",
                    "sort": "works_count:desc",
                    "per_page": 100,
                    "page": page_num,
                    "select": select_cols,
                },
            )
            results = data.get("results", [])
            if not results:
                break
            for item in results:
                _parse_corp(item)
            if len(results) < 100:
                break

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(by="works_count", ascending=False).reset_index(drop=True)
    return df


def build_corporate_xray_links(company_name: str) -> dict[str, str]:
    """Build one-click Google X-Ray LinkedIn search URLs for non-publishing corporate buyers."""
    clean_co = company_name.replace('"', "").strip()

    km_query = (
        f'site:linkedin.com/in "{clean_co}" India '
        '("Head of Knowledge Management" OR "Knowledge Management" OR "Corporate Librarian" '
        'OR "Information Resource" OR "Library" OR "Scientific Information")'
    )
    rd_query = (
        f'site:linkedin.com/in "{clean_co}" India '
        '("VP R&D" OR "Vice President R&D" OR "Head of R&D" OR "Director R&D" '
        'OR "Chief Scientific Officer" OR "Head of Research")'
    )
    proc_query = (
        f'site:linkedin.com/in "{clean_co}" India '
        '("Vendor Management" OR "Strategic Sourcing" OR "Content Acquisition" '
        'OR "R&D Procurement" OR "Indirect Procurement" OR "Information Services")'
    )
    posts_query = (
        f'(site:linkedin.com/posts OR site:linkedin.com/pulse) "{clean_co}" '
        '("R&D" OR "research" OR "knowledge management" OR "clinical" OR "AI" OR "innovation")'
    )

    return {
        "km_url": f"https://www.google.com/search?q={quote_plus(km_query)}",
        "rd_url": f"https://www.google.com/search?q={quote_plus(rd_query)}",
        "proc_url": f"https://www.google.com/search?q={quote_plus(proc_query)}",
        "posts_url": f"https://www.google.com/search?q={quote_plus(posts_query)}",
    }


def build_person_public_links(person_name: str, company_name: str) -> dict[str, str]:
    """Build safe, user-initiated Google X-Ray search links for an individual's public profile, posts & interviews."""
    clean_p = person_name.replace('"', "").strip()
    clean_co = company_name.replace('"', "").strip()

    profile_q = f'site:linkedin.com/in "{clean_p}" "{clean_co}"'
    posts_q = f'(site:linkedin.com/posts OR site:linkedin.com/pulse) "{clean_p}" "{clean_co}"'
    talks_q = f'"{clean_p}" "{clean_co}" (interview OR keynote OR panel OR "R&D" OR strategy)'

    return {
        "profile_url": f"https://www.google.com/search?q={quote_plus(profile_q)}",
        "posts_url": f"https://www.google.com/search?q={quote_plus(posts_q)}",
        "talks_url": f"https://www.google.com/search?q={quote_plus(talks_q)}",
    }


def clean_extracted_email(raw_text: str) -> str:
    for match in EMAIL_REGEX.findall(raw_text):
        cleaned = match.rstrip(".,;:)")
        if not any(
            skip in cleaned.lower()
            for skip in ("editorial", "support@", "permission", "reprint", "elsevier", "springer", "wiley")
        ):
            return cleaned.lower()
    return "—"


@st.cache_data(ttl=1800, show_spinner=False)
def scan_corporate_decision_makers(
    inst_id: str,
    company_name: str,
    scan_papers: int = 50,
    include_children: bool = False,
    top_n_leads: int = 10,
    api_key_str: str = "",
) -> dict:
    """
    Scan recent corporate publications in OpenAlex to extract:
    1. Senior R&D Lab Heads / Budget Influencers (corresponding & last authors enriched with h-index)
    2. Exact internal R&D divisions / departments from raw_affiliation_strings
    3. Publishing Knowledge Management / Corporate Library / IP / Medical Affairs contacts
    4. Role-targeted one-click LinkedIn X-Ray search URLs
    """
    inst_filter = (
        f"authorships.institutions.lineage:{inst_id}"
        if include_children
        else f"authorships.institutions.id:{inst_id}"
    )
    works_data = oa_get(
        "/works",
        {
            "filter": f"{inst_filter},is_paratext:false",
            "sort": "publication_year:desc",
            "per_page": min(max(scan_papers, 20), 100),
            "select": "id,title,publication_year,authorships",
        },
        api_key_override=api_key_str,
    )

    full_inst_uri = f"https://openalex.org/{inst_id}"
    candidates = {}
    km_contacts = []
    divisions_seen = []

    for work in works_data.get("results", []):
        pub_year = work.get("publication_year") or ""
        for auth in work.get("authorships") or []:
            inst_uris = [(i.get("id") or "") for i in (auth.get("institutions") or [])]
            if not include_children and full_inst_uri not in inst_uris:
                continue

            author_obj = auth.get("author") or {}
            a_id = (author_obj.get("id") or "").replace("https://openalex.org/", "")
            a_name = (author_obj.get("display_name") or "").strip()
            pos = auth.get("author_position") or ""
            is_corr = bool(auth.get("is_corresponding"))
            raw_affs = auth.get("raw_affiliation_strings") or []

            raw_joined = " | ".join(raw_affs)
            raw_lower = raw_joined.lower()

            for r_str in raw_affs:
                clean_div = EMAIL_REGEX.sub("", " ".join(r_str.split())).strip(" ,;-")
                if clean_div and len(clean_div) > 10 and clean_div not in divisions_seen:
                    divisions_seen.append(clean_div[:170])

            if any(kw in raw_lower for kw in KM_DIVISION_KEYWORDS) and a_name:
                em_found = clean_extracted_email(raw_joined)
                clean_unit = EMAIL_REGEX.sub("", raw_joined).strip(" ,;-")[:140]
                sig = f"{a_name}|{clean_unit}"
                if not any(c["_sig"] == sig for c in km_contacts):
                    li_km_query = f"site:linkedin.com/in {a_name} {company_name}"
                    km_contacts.append(
                        {
                            "_sig": sig,
                            "Author_ID": a_id,
                            "Contact Name": a_name,
                            "Corporate Email": em_found,
                            "Department / Unit Signal": clean_unit,
                            "Latest Paper Year": pub_year,
                            "LinkedIn Search": f"https://www.google.com/search?q={quote_plus(li_km_query)}",
                            "OpenAlex Profile": f"https://openalex.org/{a_id}" if a_id else "",
                        }
                    )

            if a_id and a_name and (is_corr or pos == "last"):
                rec = candidates.setdefault(
                    a_id,
                    {
                        "author_id": a_id,
                        "name": a_name,
                        "corr_count": 0,
                        "last_count": 0,
                        "latest_year": pub_year,
                        "email": "—",
                        "division": "—",
                    },
                )
                if is_corr:
                    rec["corr_count"] += 1
                if pos == "last":
                    rec["last_count"] += 1
                if pub_year and (not rec["latest_year"] or int(pub_year) > int(rec["latest_year"])):
                    rec["latest_year"] = pub_year
                if rec["division"] == "—" and raw_joined:
                    div_txt = EMAIL_REGEX.sub("", raw_joined).strip(" ,;-")
                    if div_txt:
                        rec["division"] = div_txt[:160]
                if rec["email"] == "—":
                    em_found = clean_extracted_email(raw_joined)
                    if em_found != "—":
                        rec["email"] = em_found

    prelim = sorted(
        candidates.values(),
        key=lambda x: (x["corr_count"] * 3 + x["last_count"] * 2),
        reverse=True,
    )[: max(top_n_leads + 5, 15)]

    enriched_rows = []
    if prelim:
        ids_pipe = "|".join([p["author_id"] for p in prelim[:50]])
        auth_data = oa_get(
            "/authors",
            {
                "filter": f"ids.openalex:{ids_pipe}",
                "per_page": 50,
                "select": "id,display_name,orcid,works_count,cited_by_count,summary_stats,topics",
            },
            api_key_override=api_key_str,
        )
        auth_meta = {
            (item.get("id") or "").replace("https://openalex.org/", ""): item
            for item in auth_data.get("results", [])
        }

        for p in prelim:
            meta = auth_meta.get(p["author_id"], {})
            stats = meta.get("summary_stats") or {}
            h_idx = int(stats.get("h_index") or 0)
            total_works = int(meta.get("works_count") or 0)
            total_cites = int(meta.get("cited_by_count") or 0)
            topics = [t.get("display_name", "") for t in (meta.get("topics") or [])[:3]]

            role_tags = []
            if p["corr_count"] > 0:
                role_tags.append(f"Corresponding ({p['corr_count']}x)")
            if p["last_count"] > 0:
                role_tags.append(f"Senior/Last Author ({p['last_count']}x)")

            lead_name = p["name"]
            li_query = f"site:linkedin.com/in {lead_name} {company_name}"

            enriched_rows.append(
                {
                    "Author_ID": p["author_id"],
                    "R&D Lab Head / Influencer": lead_name,
                    "Corporate Email": p["email"],
                    "h-index": h_idx,
                    "Leadership Signal": ", ".join(role_tags) if role_tags else "Senior Author",
                    "Internal Department / R&D Division": p["division"],
                    "Primary Research Topics": ", ".join(topics) if topics else "—",
                    "Total Works": total_works,
                    "Total Citations": total_cites,
                    "Latest Paper": p["latest_year"],
                    "LinkedIn Search": f"https://www.google.com/search?q={quote_plus(li_query)}",
                    "OpenAlex Profile": f"https://openalex.org/{p['author_id']}",
                }
            )

        enriched_rows.sort(key=lambda r: r["h-index"], reverse=True)
        for idx, r in enumerate(enriched_rows, start=1):
            r["Rank"] = idx

    df_influencers = pd.DataFrame(enriched_rows)
    if not df_influencers.empty:
        ordered_cols = [
            "Rank",
            "Author_ID",
            "R&D Lab Head / Influencer",
            "Corporate Email",
            "h-index",
            "Leadership Signal",
            "Internal Department / R&D Division",
            "Primary Research Topics",
            "Total Works",
            "Total Citations",
            "Latest Paper",
            "LinkedIn Search",
            "OpenAlex Profile",
        ]
        df_influencers = df_influencers[ordered_cols].head(top_n_leads)

    df_km = pd.DataFrame([{k: v for k, v in c.items() if k != "_sig"} for c in km_contacts[:10]])

    return {
        "company_name": company_name,
        "inst_id": inst_id,
        "papers_scanned": len(works_data.get("results", [])),
        "df_influencers": df_influencers,
        "df_km_contacts": df_km,
        "divisions": divisions_seen[:10],
        "xray_links": build_corporate_xray_links(company_name),
    }


# -----------------------------------------------------------------------------
# WHOLE-COMPANY R&D DIRECTION & NEWS SIGNALS (LAST 6–12 MONTHS)
# -----------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_corporate_news_rss(company_name: str, max_items: int = 8) -> list[dict]:
    """Fetch recent public R&D / strategy headlines via Google News RSS (no API key required)."""
    clean_co = company_name.replace('"', "").strip()
    query = f'"{clean_co}" (R&D OR research OR clinical OR AI OR partnership OR launch)'
    rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    items = []
    try:
        resp = requests.get(rss_url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 200 and resp.content:
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:max_items]:
                title_el = item.find("title")
                link_el = item.find("link")
                pub_el = item.find("pubDate")
                src_el = item.find("source")
                raw_title = (title_el.text or "").strip() if title_el is not None else ""
                link_val = (link_el.text or "").strip() if link_el is not None else ""
                pub_val = (pub_el.text or "")[:16].strip() if pub_el is not None else ""
                src_val = (src_el.text or "").strip() if src_el is not None else ""
                if raw_title:
                    items.append(
                        {
                            "title": raw_title,
                            "url": link_val,
                            "date": pub_val,
                            "source": src_val,
                        }
                    )
    except Exception:
        pass
    return items


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_company_strategic_signals(
    inst_id: str,
    company_name: str,
    lookback_days: int = 180,
    include_children: bool = False,
    api_key_str: str = "",
) -> dict:
    """
    Extract whole-company strategic R&D direction over the last 6 or 12 months:
    1. Topic acceleration (recent window vs. immediately preceding equal window)
    2. Active grant funders & sponsors
    3. Recent publications & preprints (last 10)
    4. Recent public R&D / corporate strategy news headlines
    """
    now_dt = datetime.now()
    recent_start = (now_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    prior_end = (now_dt - timedelta(days=lookback_days + 1)).strftime("%Y-%m-%d")
    prior_start = (now_dt - timedelta(days=lookback_days * 2)).strftime("%Y-%m-%d")

    inst_key = (
        f"authorships.institutions.lineage:{inst_id}"
        if include_children
        else f"authorships.institutions.id:{inst_id}"
    )
    f_recent = f"{inst_key},from_publication_date:{recent_start},is_paratext:false"
    f_prior = f"{inst_key},from_publication_date:{prior_start},to_publication_date:{prior_end},is_paratext:false"

    def _oa_call(params_d: dict):
        return oa_get("/works", params_d, api_key_override=api_key_str)

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_rec_topics = pool.submit(
            _oa_call, {"filter": f_recent, "group_by": "primary_topic.id", "per_page": 60}
        )
        fut_pri_topics = pool.submit(
            _oa_call, {"filter": f_prior, "group_by": "primary_topic.id", "per_page": 60}
        )
        fut_funders = pool.submit(
            _oa_call, {"filter": f_recent, "group_by": "funders.id", "per_page": 15}
        )
        fut_works = pool.submit(
            _oa_call,
            {
                "filter": f_recent,
                "sort": "publication_date:desc",
                "per_page": 10,
                "select": "id,doi,title,publication_date,type,primary_topic,primary_location",
            },
        )

        res_rec = fut_rec_topics.result()
        res_pri = fut_pri_topics.result()
        res_fnd = fut_funders.result()
        res_wrk = fut_works.result()

    news_items = fetch_corporate_news_rss(company_name, max_items=8)

    prior_map = {}
    for g in res_pri.get("group_by", []):
        if g.get("key") and g.get("key_display_name"):
            tid = g["key"].replace("https://openalex.org/", "")
            prior_map[tid] = (g["key_display_name"], int(g["count"]))

    recent_map = {}
    for g in res_rec.get("group_by", []):
        if g.get("key") and g.get("key_display_name"):
            tid = g["key"].replace("https://openalex.org/", "")
            recent_map[tid] = (g["key_display_name"], int(g["count"]))

    topic_trends = []
    for tid, (tname, r_cnt) in recent_map.items():
        p_cnt = prior_map.get(tid, (tname, 0))[1]
        net_chg = r_cnt - p_cnt
        pct_chg = round(((r_cnt - p_cnt) / p_cnt) * 100, 1) if p_cnt > 0 else 100.0
        topic_trends.append(
            {
                "Topic": tname,
                "Prior Window": p_cnt,
                "Recent Window": r_cnt,
                "Net Change": net_chg,
                "Growth %": pct_chg,
            }
        )
    topic_trends.sort(key=lambda x: (x["Recent Window"], x["Net Change"]), reverse=True)

    funders_list = [
        {"Funder": g["key_display_name"], "Works": int(g["count"])}
        for g in res_fnd.get("group_by", [])
        if g.get("key_display_name")
    ][:8]

    recent_works = []
    for w in res_wrk.get("results", []):
        recent_works.append(
            {
                "title": (w.get("title") or "Untitled Work").strip(),
                "date": w.get("publication_date") or "",
                "type": (w.get("type") or "article").replace("-", " ").title(),
                "topic": ((w.get("primary_topic") or {}).get("display_name") or "").strip(),
                "field": (((w.get("primary_topic") or {}).get("field") or {}).get("display_name") or "").strip(),
                "venue": (((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "").strip(),
                "url": w.get("doi") or w.get("id") or "",
            }
        )

    return {
        "window_label": f"Last {lookback_days} Days (since {recent_start})",
        "topic_trends": topic_trends[:12],
        "funders": funders_list,
        "recent_works": recent_works,
        "news_items": news_items,
    }


def synthesize_company_strategy_text(
    company_name: str,
    company_sector: str,
    city: str,
    divisions: list,
    df_influencers: pd.DataFrame,
    df_km_contacts: pd.DataFrame,
    company_signals: dict,
    pasted_company_posts: str,
    lookback_months: int,
    gemini_key: str,
) -> dict:
    """Synthesize a 2-page whole-company R&D direction & content sales strategy brief."""
    topic_trends = company_signals.get("topic_trends") or []
    funders = company_signals.get("funders") or []
    recent_works = company_signals.get("recent_works") or []
    news_items = company_signals.get("news_items") or []

    top_topics = [t["Topic"] for t in topic_trends[:5]]
    surging_topics = [t["Topic"] for t in topic_trends if t["Net Change"] > 0][:4]
    fields_found = list(dict.fromkeys([w["field"] for w in recent_works if w.get("field")]))

    fallback_direction = (
        f"{company_name} ({city}, {company_sector.split(' ', 1)[-1]}) demonstrates active R&D execution over the last "
        f"{lookback_months} months centered on {', '.join(top_topics[:3]) if top_topics else 'core enterprise innovation'}. "
        + (
            f"Notable acceleration is visible in {', '.join(surging_topics[:2])}, signaling active project expansion and fresh literature needs."
            if surging_topics
            else "Sustained publication and preprint output across its R&D divisions indicates ongoing demand for peer-reviewed benchmark literature."
        )
    )

    fallback_bets = []
    if top_topics:
        fallback_bets.append(
            f"Core R&D Concentration: Highest recent output in {', '.join(top_topics[:3])}."
        )
    if surging_topics:
        fallback_bets.append(
            f"Accelerating Focus Areas: Positive publication momentum in {', '.join(surging_topics[:3])} compared to the prior {lookback_months}-month period."
        )
    if funders:
        fallback_bets.append(
            f"Grant & External Funding Alignment: Active funded output linked to {', '.join([f['Funder'] for f in funders[:3]])}."
        )
    if news_items:
        fallback_bets.append(
            f"Recent Public Announcements: Media coverage highlights \"{news_items[0]['title']}\"."
        )
    if pasted_company_posts.strip():
        snippet = " ".join(pasted_company_posts.strip().split())[:210]
        fallback_bets.append(f"Corporate LinkedIn / Leadership Focus: \"{snippet}...\"")
    if not fallback_bets:
        fallback_bets.append(f"Active R&D operations across {len(divisions)} identified internal divisions.")

    fallback_content_fit = [
        f"Flagship & Specialty Journals: Position high-impact titles in {', '.join(fields_found[:3]) if fields_found else company_sector.split(' ', 1)[-1]} to support lead R&D teams.",
        f"Reference eBooks, Methods & Protocols: Equip teams scaling into {surging_topics[0] if surging_topics else (top_topics[0] if top_topics else 'new R&D workflows')} with perpetual-access handbooks.",
        "Enterprise Site License for Knowledge Management: Consolidate ad-hoc pay-per-view article purchases into a unified corporate R&D access agreement.",
    ]

    focus_phrase = ", ".join(top_topics[:2]) if top_topics else "your R&D initiatives"
    fallback_km_pitch = (
        f"Hello Knowledge Management & R&D Leadership Team at {company_name}, we have been following {company_name}'s "
        f"recent research momentum in {focus_phrase}. Our peer-reviewed journals and specialized reference eBooks help "
        f"corporate R&D teams accelerate discovery while reducing individual pay-per-view article spend. "
        f"We would welcome a brief 20-minute session with your Knowledge Management and R&D leads to align a tailored content package."
    )

    fallback_questions = [
        f"Which R&D groups—particularly teams working on {focus_phrase}—currently generate the highest volume of external article requests?",
        "How are journal and eBook subscriptions budgeted between Corporate Knowledge Management / Library Services and individual R&D divisions?",
        f"Are there new therapeutic, AI, or engineering verticals launching at {company_name} over the next 6–12 months that need foundational reference eBooks?",
    ]

    if not (HAS_GENAI and gemini_key):
        return {
            "source_engine": "Structured Metadata Synthesis (Add Gemini API Key in sidebar for AI narrative)",
            "strategic_direction": fallback_direction,
            "key_bets": fallback_bets[:4],
            "content_alignment": fallback_content_fit,
            "km_outreach_pitch": fallback_km_pitch,
            "discovery_questions": fallback_questions,
        }

    topics_txt = "\n".join(
        [
            f"- {t['Topic']}: {t['Recent Window']} works recently vs. {t['Prior Window']} prior ({t['Growth %']:+.1f}%)"
            for t in topic_trends[:10]
        ]
    ) or "No recent topic counts available."

    works_txt = "\n".join(
        [f"- [{w['date']} | {w['type']}] {w['title']} ({w['venue']})" for w in recent_works[:8]]
    ) or "No recent works."

    news_txt = "\n".join(
        [f"- [{n['date']}] {n['title']} ({n['source']})" for n in news_items[:6]]
    ) or "No recent RSS headlines."

    divs_txt = ", ".join(divisions[:6]) if divisions else "Not specified"
    leads_txt = (
        ", ".join(df_influencers["R&D Lab Head / Influencer"].head(5).tolist())
        if not df_influencers.empty
        else "Not indexed"
    )
    posts_txt = pasted_company_posts.strip() if pasted_company_posts.strip() else "None pasted."

    prompt = f"""
You are a senior B2B publishing sales strategist and product manager preparing a 2-page Whole-Company R&D & Content Strategy Brief for {company_name} ({city}, Sector: {company_sector}).

Company Evidence (Last {lookback_months} Months):
- Internal R&D Divisions Detected: {divs_txt}
- Top R&D Lab Heads / Budget Influencers: {leads_txt}
- Topic Acceleration (Recent {lookback_months}m vs Prior {lookback_months}m):
{topics_txt}
- Recent Publications & Preprints:
{works_txt}
- Recent Public News Headlines:
{news_txt}
- Pasted Company LinkedIn Posts / Annual Report Highlights:
{posts_txt}

Synthesize a crisp, commercially actionable strategy brief grounded ONLY in the evidence above. Use these exact section headers:

### STRATEGIC_DIRECTION
(4-5 sentences explaining where {company_name} is focusing its R&D and innovation investments over the last {lookback_months} months, citing specific topics, divisions, or news signals.)

### KEY_BETS
- (Bullet 1: #1 R&D focus or accelerating technology/therapeutic bet)
- (Bullet 2: #2 emerging area or cross-unit convergence signal)
- (Bullet 3: Funding, partnership, or commercial expansion trigger)
- (Bullet 4: Implication for literature & knowledge consumption)

### CONTENT_ALIGNMENT
- (Bullet 1: Flagship & Specialty Journals positioning tied to their top R&D domains)
- (Bullet 2: Reference eBooks, Methods & Protocols positioning for teams scaling into new areas)
- (Bullet 3: Enterprise Site License / Knowledge Management value proposition)

### KM_OUTREACH_PITCH
(A tailored 3-4 sentence executive outreach message addressed to {company_name}'s Head of Knowledge Management / Corporate Librarian / VP R&D.)

### DISCOVERY_QUESTIONS
- (Strategic question 1 for the account meeting)
- (Strategic question 2 for the account meeting)
- (Strategic question 3 for the account meeting)
"""

    try:
        client = genai.Client(api_key=gemini_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.3),
        )
        raw_md = response.text or ""

        def _sec(header: str) -> str:
            m = re.search(rf"###\s*{header}\s*\n(.*?)(?=\n###\s*[A-Z_]+|\Z)", raw_md, flags=re.DOTALL)
            return m.group(1).strip() if m else ""

        def _bullets(block: str, default_l: list) -> list:
            items = [
                re.sub(r"^[-*•\d.)]+\s*", "", ln).strip()
                for ln in block.splitlines()
                if ln.strip()
            ]
            return items if items else default_l

        return {
            "source_engine": "Gemini 2.5 Flash Corporate Strategy Intelligence",
            "strategic_direction": _sec("STRATEGIC_DIRECTION") or fallback_direction,
            "key_bets": _bullets(_sec("KEY_BETS"), fallback_bets)[:4],
            "content_alignment": _bullets(_sec("CONTENT_ALIGNMENT"), fallback_content_fit)[:4],
            "km_outreach_pitch": _sec("KM_OUTREACH_PITCH") or fallback_km_pitch,
            "discovery_questions": _bullets(_sec("DISCOVERY_QUESTIONS"), fallback_questions)[:4],
        }
    except Exception as exc:
        return {
            "source_engine": f"Structured Metadata Synthesis (Gemini fallback: {str(exc)[:55]})",
            "strategic_direction": fallback_direction,
            "key_bets": fallback_bets[:4],
            "content_alignment": fallback_content_fit,
            "km_outreach_pitch": fallback_km_pitch,
            "discovery_questions": fallback_questions,
        }


def build_company_strategy_html(
    company_name: str,
    company_sector: str,
    city: str,
    total_works: int,
    h_index: int,
    lookback_months: int,
    dm_result: dict,
    company_signals: dict,
    strategy_data: dict,
    pasted_posts_included: bool,
) -> str:
    """Render a clean, printable 2-page Whole-Company R&D & Content Strategy Brief."""
    esc = html.escape
    today_str = datetime.now().strftime("%d %B %Y")
    window_lbl = company_signals.get("window_label", f"Last {lookback_months} Months")
    topic_trends = company_signals.get("topic_trends") or []
    recent_works = company_signals.get("recent_works") or []
    news_items = company_signals.get("news_items") or []
    divisions = dm_result.get("divisions") or []
    df_inf = dm_result.get("df_influencers", pd.DataFrame())
    df_km = dm_result.get("df_km_contacts", pd.DataFrame())
    xlinks = dm_result.get("xray_links") or {}

    bets_html = "".join([f"<li>{esc(b)}</li>" for b in strategy_data["key_bets"]])
    align_html = "".join([f"<li>{esc(a)}</li>" for a in strategy_data["content_alignment"]])
    quest_html = "".join([f"<li>{esc(q)}</li>" for q in strategy_data["discovery_questions"]])

    div_pills = (
        "".join([f'<span class="div-tag">{esc(d)}</span>' for d in divisions[:8]])
        if divisions
        else '<span style="color:#64748B;font-size:11px;">No granular sub-units printed in recent affiliation strings.</span>'
    )

    topic_rows_html = ""
    if topic_trends:
        for idx, t in enumerate(topic_trends[:10], start=1):
            chg = float(t["Growth %"])
            chg_color = "#16A34A" if chg > 0 else "#64748B"
            topic_rows_html += f"""
            <tr>
                <td>{idx}</td>
                <td><strong>{esc(t['Topic'])}</strong></td>
                <td style="text-align:right;">{int(t['Prior Window'])}</td>
                <td style="text-align:right;font-weight:700;">{int(t['Recent Window'])}</td>
                <td style="text-align:right;font-weight:700;color:{chg_color};">{chg:+.1f}%</td>
            </tr>
            """
    else:
        topic_rows_html = '<tr><td colspan="5" style="text-align:center;color:#64748B;">No topic trend counts available in this lookback window.</td></tr>'

    committee_rows_html = ""
    if not df_inf.empty:
        for _, ir in df_inf.head(6).iterrows():
            committee_rows_html += f"""
            <tr>
                <td>{int(ir['Rank'])}</td>
                <td><strong>{esc(str(ir['R&D Lab Head / Influencer']))}</strong></td>
                <td>{esc(str(ir['Corporate Email']))}</td>
                <td style="text-align:center;font-weight:700;">{int(ir['h-index'])}</td>
                <td>{esc(str(ir['Leadership Signal']))}</td>
                <td>{esc(str(ir['Internal Department / R&D Division'])[:95])}</td>
            </tr>
            """
    else:
        committee_rows_html = '<tr><td colspan="6" style="text-align:center;color:#64748B;">No senior corresponding/last-author leads indexed.</td></tr>'

    km_note_html = ""
    if not df_km.empty:
        km_names = ", ".join(
            [f"{r['Contact Name']} ({r['Corporate Email']})" for _, r in df_km.head(3).iterrows()]
        )
        km_note_html = f'<div style="background:#EFF6FF;border:1px solid #BFDBFE;padding:8px 12px;border-radius:6px;font-size:11.5px;margin-bottom:12px;"><strong>📚 KM / Library / IP Contacts Found in Papers:</strong> {esc(km_names)}</div>'

    news_rows_html = ""
    if news_items:
        for idx, n in enumerate(news_items[:5], start=1):
            n_title = esc(n["title"])
            n_url = esc(n["url"])
            t_cell = (
                f'<a href="{n_url}" target="_blank" style="color:#1D4ED8;text-decoration:none;font-weight:600;">{n_title}</a>'
                if n_url
                else n_title
            )
            news_rows_html += f"""
            <tr>
                <td>{idx}</td>
                <td>{t_cell}</td>
                <td>{esc(n['source'] or 'News')}</td>
                <td>{esc(n['date'])}</td>
            </tr>
            """
    else:
        news_rows_html = '<tr><td colspan="4" style="text-align:center;color:#64748B;">No recent public R&D RSS headlines retrieved.</td></tr>'

    evidence_badge = (
        "OpenAlex R&D Velocity + Public News + Company LinkedIn Posts"
        if pasted_posts_included
        else "OpenAlex R&D Velocity + Public News Headlines"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Whole-Company R&D & Content Strategy Brief — {esc(company_name)}</title>
<style>
  @page {{ size: A4; margin: 12mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1E293B;
    background: #F1F5F9;
    margin: 0;
    padding: 16px;
    line-height: 1.44;
  }}
  .toolbar {{
    max-width: 1000px;
    margin: 0 auto 12px auto;
    background: #0F172A;
    color: #F8FAFC;
    padding: 10px 18px;
    border-radius: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
  }}
  .print-btn {{
    background: #0D9488;
    color: #FFFFFF;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    font-weight: 600;
    cursor: pointer;
  }}
  .sheet {{
    max-width: 1000px;
    margin: 0 auto;
    background: #FFFFFF;
    border-radius: 10px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.08);
    overflow: hidden;
  }}
  .hero {{
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0D9488 100%);
    color: #FFFFFF;
    padding: 24px 30px;
  }}
  .hero-tag {{
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
  }}
  .hero h1 {{ margin: 0 0 5px 0; font-size: 24px; font-weight: 700; }}
  .hero-sub {{ margin: 0 0 10px 0; font-size: 13.5px; color: #CCFBF1; }}
  .hero-meta {{
    border-top: 1px solid rgba(255,255,255,0.22);
    padding-top: 8px;
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: #E2E8F0;
  }}
  .body-pad {{ padding: 22px 30px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 18px;
  }}
  .kpi-card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0D9488;
    border-radius: 7px;
    padding: 9px 12px;
  }}
  .kpi-lbl {{ font-size: 9.5px; font-weight: 700; color: #64748B; text-transform: uppercase; }}
  .kpi-val {{ font-size: 17px; font-weight: 800; color: #0F172A; margin-top: 2px; }}
  .summary-box {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 4px solid #1D4ED8;
    border-radius: 7px;
    padding: 13px 16px;
    margin-bottom: 18px;
    font-size: 13px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 18px;
  }}
  .panel {{
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 12px 15px;
    background: #FFFFFF;
  }}
  .panel h3 {{
    margin: 0 0 8px 0;
    font-size: 13.5px;
    color: #0F172A;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 5px;
  }}
  .panel ul {{ margin: 0; padding-left: 17px; font-size: 12.2px; }}
  .panel li {{ margin-bottom: 6px; }}
  .pitch-box {{
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-left: 4px solid #16A34A;
    border-radius: 7px;
    padding: 12px 16px;
    margin-bottom: 18px;
  }}
  .pitch-box h3 {{ margin: 0 0 6px 0; font-size: 13.5px; color: #14532D; }}
  .pitch-box p {{ margin: 0; font-size: 12.5px; font-style: italic; color: #1E293B; }}
  h2.sec-head {{
    font-size: 14.5px;
    color: #0F172A;
    margin: 18px 0 8px 0;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 4px;
  }}
  .div-tag {{
    display: inline-block;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    color: #1E293B;
    padding: 3px 8px;
    border-radius: 5px;
    font-size: 10.5px;
    margin: 2px 5px 4px 0;
  }}
  .buyer-links {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .buyer-btn {{
    background: #1E3A8A;
    color: #FFFFFF;
    padding: 6px 11px;
    border-radius: 5px;
    text-decoration: none;
    font-size: 11px;
    font-weight: 600;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
    margin-bottom: 14px;
  }}
  th {{
    background: #0F172A;
    color: #FFFFFF;
    text-align: left;
    padding: 6px 8px;
  }}
  td {{
    padding: 6px 8px;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
  }}
  tr:nth-child(even) {{ background: #F8FAFC; }}
  .footer {{
    border-top: 1px solid #E2E8F0;
    padding-top: 8px;
    font-size: 10.5px;
    color: #64748B;
    display: flex;
    justify-content: space-between;
  }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .toolbar {{ display: none !important; }}
    .sheet {{ box-shadow: none; border-radius: 0; max-width: 100%; }}
    .page-break {{ page-break-before: always; }}
  }}
</style>
</head>
<body>
  <div class="toolbar">
    <span><strong>Whole-Company R&D & Content Strategy Brief (2-Page Account Dossier)</strong> — Print / Save as PDF</span>
    <button class="print-btn" onclick="window.print()">🖨️ Print / Save as PDF</button>
  </div>

  <div class="sheet">
    <div class="hero">
      <div class="hero-tag">Whole-Company Account Strategy Brief • {esc(company_sector)}</div>
      <h1>{esc(company_name)}</h1>
      <p class="hero-sub">Enterprise R&D Direction, Active Business Units & Knowledge Content Positioning ({esc(city)}, India)</p>
      <div class="hero-meta">
        <span>Analysis Window: <strong>{esc(window_lbl)}</strong> ({esc(evidence_badge)})</span>
        <span>Prepared: <strong>{today_str}</strong></span>
      </div>
    </div>

    <div class="body-pad">
      <div class="kpi-row">
        <div class="kpi-card">
          <div class="kpi-lbl">Total Indexed Output</div>
          <div class="kpi-val">{total_works:,} works</div>
        </div>
        <div class="kpi-card" style="border-top-color:#1D4ED8;">
          <div class="kpi-lbl">Institutional h-index</div>
          <div class="kpi-val">{h_index}</div>
        </div>
        <div class="kpi-card" style="border-top-color:#7C3AED;">
          <div class="kpi-lbl">Active R&D Divisions</div>
          <div class="kpi-val">{len(divisions)} units</div>
        </div>
        <div class="kpi-card" style="border-top-color:#D97706;">
          <div class="kpi-lbl">Senior R&D Lab Heads</div>
          <div class="kpi-val">{len(df_inf)} leads</div>
        </div>
      </div>

      <div class="summary-box">
        <strong>Company Strategic Direction ({esc(window_lbl)}):</strong> {esc(strategy_data['strategic_direction'])}
      </div>

      <div class="two-col">
        <div class="panel">
          <h3>🧭 Key R&D Focus Areas & Commercial Triggers</h3>
          <ul>{bets_html}</ul>
        </div>
        <div class="panel">
          <h3>📚 Journals & eBooks Portfolio Alignment</h3>
          <ul>{align_html}</ul>
        </div>
      </div>

      <div class="pitch-box">
        <h3>✉️ Recommended Account-Level Pitch (For Knowledge Management / VP R&D)</h3>
        <p>"{esc(strategy_data['km_outreach_pitch'])}"</p>
      </div>

      <div class="panel" style="margin-bottom:18px;">
        <h3>💬 Strategic Discovery Questions for Account Engagement</h3>
        <ul>{quest_html}</ul>
      </div>

      <h2 class="sec-head">📈 Top R&D Research Topics & Momentum ({esc(window_lbl)} vs. Prior Period)</h2>
      <table>
        <thead>
          <tr>
            <th style="width:34px;">#</th>
            <th>Granular Research Topic</th>
            <th style="text-align:right;width:105px;">Prior Window</th>
            <th style="text-align:right;width:105px;">Recent Window</th>
            <th style="text-align:right;width:90px;">Momentum</th>
          </tr>
        </thead>
        <tbody>
          {topic_rows_html}
        </tbody>
      </table>

      <div class="page-break"></div>
      <h2 class="sec-head">🏢 Active Business Units & Buying Committee Map</h2>
      <div style="margin-bottom:10px;">{div_pills}</div>
      <div class="buyer-links">
        <a class="buyer-btn" href="{esc(xlinks.get('km_url', '#'))}" target="_blank">📚 Find KM / Corporate Librarian ↗</a>
        <a class="buyer-btn" style="background:#0D9488;" href="{esc(xlinks.get('rd_url', '#'))}" target="_blank">🔬 Find VP / Director R&D ↗</a>
        <a class="buyer-btn" style="background:#475569;" href="{esc(xlinks.get('proc_url', '#'))}" target="_blank">💳 Find Procurement / Licensing ↗</a>
      </div>
      {km_note_html}
      <table>
        <thead>
          <tr>
            <th style="width:34px;">#</th>
            <th>R&D Lab Head / Budget Influencer</th>
            <th>Corporate Email</th>
            <th style="text-align:center;width:60px;">h-index</th>
            <th>Leadership Signal</th>
            <th>Internal Department / Division</th>
          </tr>
        </thead>
        <tbody>
          {committee_rows_html}
        </tbody>
      </table>

      <h2 class="sec-head">📰 Recent Public R&D & Corporate Strategy News Headlines</h2>
      <table>
        <thead>
          <tr>
            <th style="width:34px;">#</th>
            <th>Headline</th>
            <th style="width:140px;">Source</th>
            <th style="width:110px;">Date</th>
          </tr>
        </thead>
        <tbody>
          {news_rows_html}
        </tbody>
      </table>

      <div class="footer">
        <span>Generated via {esc(strategy_data['source_engine'])} • Compliant public-domain metadata & user notes.</span>
        <span>{esc(company_name)} • {today_str}</span>
      </div>
    </div>
  </div>
</body>
</html>"""


# -----------------------------------------------------------------------------
# INDIVIDUAL STAKEHOLDER RECENT ACTIVITY & 1–2 PAGE BRIEFING HELPERS
# -----------------------------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_person_recent_activity(
    author_short_id: str,
    lookback_days: int = 180,
    api_key_str: str = "",
) -> dict:
    """
    Pull an individual's recent publications & preprints from OpenAlex over the last 3-6 months
    (with fallback to their latest 8 works if no publications fell inside the exact 90/180-day window).
    """
    if not author_short_id:
        return {"recent_works": [], "window_label": "Manual / Non-Publishing Buyer", "used_fallback": False}

    cutoff_date = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    data = oa_get(
        "/works",
        {
            "filter": f"authorships.author.id:{author_short_id},from_publication_date:{cutoff_date},is_paratext:false",
            "sort": "publication_date:desc",
            "per_page": 12,
            "select": "id,doi,title,publication_date,type,primary_topic,primary_location,cited_by_count",
        },
        api_key_override=api_key_str,
    )
    results = data.get("results", [])
    used_fallback = False

    if not results:
        used_fallback = True
        data_fb = oa_get(
            "/works",
            {
                "filter": f"authorships.author.id:{author_short_id},is_paratext:false",
                "sort": "publication_date:desc",
                "per_page": 8,
                "select": "id,doi,title,publication_date,type,primary_topic,primary_location,cited_by_count",
            },
            api_key_override=api_key_str,
        )
        results = data_fb.get("results", [])

    works_list = []
    for w in results:
        topic_name = ((w.get("primary_topic") or {}).get("display_name") or "").strip()
        field_name = (((w.get("primary_topic") or {}).get("field") or {}).get("display_name") or "").strip()
        venue_name = (((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "").strip()
        works_list.append(
            {
                "title": (w.get("title") or "Untitled Work").strip(),
                "date": w.get("publication_date") or "",
                "type": (w.get("type") or "article").replace("-", " ").title(),
                "topic": topic_name,
                "field": field_name,
                "venue": venue_name,
                "url": w.get("doi") or w.get("id") or "",
                "citations": int(w.get("cited_by_count") or 0),
            }
        )

    return {
        "recent_works": works_list,
        "window_label": f"Last {lookback_days} Days (since {cutoff_date})",
        "used_fallback": used_fallback,
    }


def synthesize_executive_briefing_text(
    person_name: str,
    company_name: str,
    role_title: str,
    division_str: str,
    h_index: int,
    recent_works: list,
    pasted_posts: str,
    lookback_months: int,
    gemini_key: str,
) -> dict:
    """
    Generate structured 1-2 page sales & product briefing insights using Gemini (if API key present)
    with a deterministic analytical fallback if no Gemini key is configured.
    """
    works_context_lines = []
    for idx, w in enumerate(recent_works[:10], start=1):
        works_context_lines.append(
            f"{idx}. [{w['date']} | {w['type']}] {w['title']} (Topic: {w['topic']}; Venue: {w['venue']})"
        )
    works_block = "\n".join(works_context_lines) if works_context_lines else "No recent indexed publications."
    posts_block = pasted_posts.strip() if pasted_posts.strip() else "No LinkedIn post text pasted by user."

    topics_found = list(dict.fromkeys([w["topic"] for w in recent_works if w.get("topic")]))
    fields_found = list(dict.fromkeys([w["field"] for w in recent_works if w.get("field")]))
    venues_found = list(dict.fromkeys([w["venue"] for w in recent_works if w.get("venue")]))

    fallback_priorities = []
    if topics_found:
        fallback_priorities.append(
            f"Active R&D execution concentrated in {', '.join(topics_found[:3])} over the past {lookback_months} months."
        )
    if fields_found:
        fallback_priorities.append(
            f"Core disciplinary alignment spans {', '.join(fields_found[:3])}, requiring peer-reviewed benchmark literature and reference handbooks."
        )
    if pasted_posts.strip():
        snippet = " ".join(pasted_posts.strip().split())[:220]
        fallback_priorities.append(f"Recent social/executive commentary highlights focus on: \"{snippet}...\"")
    if not fallback_priorities:
        fallback_priorities.append(
            f"Key decision stakeholder within {company_name} ({role_title}) overseeing knowledge/R&D workflows."
        )

    fallback_products = [
        f"Flagship multidisciplinary & specialty journals covering {', '.join(fields_found[:2]) if fields_found else 'core corporate R&D domains'}.",
        f"Applied protocols, reference eBooks, and translational review collections aligned with {topics_found[0] if topics_found else 'enterprise innovation'}.",
        "Enterprise multi-user site license / token access tailored for corporate R&D and Knowledge Management teams.",
    ]

    topic_hook = topics_found[0] if topics_found else (division_str if division_str != "—" else "your team's R&D initiatives")
    fallback_pitch = (
        f"Dear {person_name}, we have been following {company_name}'s recent work in {topic_hook} and wanted to share how "
        f"our peer-reviewed journals and specialized reference eBooks support corporate R&D teams accelerating translational breakthroughs. "
        f"Would you or your Knowledge Management team be open to a brief 15-minute walkthrough of high-impact titles tailored to your group's current projects?"
    )

    fallback_questions = [
        f"How does your team currently access full-text literature and reference protocols for {topic_hook}?",
        "Are literature subscriptions managed centrally through Corporate Knowledge Management / Library Services, or via individual R&D lab budgets?",
        "Which emerging therapeutic, AI, or engineering areas will require expanded journal or eBook coverage over the next two quarters?",
    ]

    if not (HAS_GENAI and gemini_key):
        return {
            "source_engine": "Structured Metadata Synthesis (Add Gemini API Key in sidebar for AI narrative)",
            "executive_summary": (
                f"{person_name} serves as a key {role_title} at {company_name}"
                + (f" ({division_str})" if division_str and division_str != "—" else "")
                + f". Based on recent activity over the last {lookback_months} months, their primary focus centers on "
                + (f"{', '.join(topics_found[:3])}." if topics_found else "enterprise research and knowledge workflows.")
            ),
            "priorities": fallback_priorities,
            "product_recommendations": fallback_products,
            "outreach_pitch": fallback_pitch,
            "discovery_questions": fallback_questions,
            "venues_to_note": venues_found[:5],
        }

    prompt = f"""
You are a B2B academic & scientific publishing sales strategist preparing a concise, executive 1-to-2 page account briefing for a sales and product team visiting {company_name} in India.

Target Individual:
- Name: {person_name}
- Company: {company_name}
- Role / Signal: {role_title}
- Internal Division: {division_str}
- OpenAlex h-index: {h_index}
- Analysis Window: Last {lookback_months} months

Recent Publications / Preprints (from OpenAlex):
{works_block}

Recent LinkedIn Posts / Public Commentary Pasted by Sales Rep:
{posts_block}

Produce a practical, factual briefing grounded ONLY in the evidence above (do not invent unpublished facts). Return your response using these exact section headers:

### EXECUTIVE_SUMMARY
(3-4 crisp sentences summarizing who this person is, their current R&D or knowledge-management focus over the last {lookback_months} months, and why they matter for journal/eBook adoption.)

### TOP_PRIORITIES
- (Bullet 1: Specific technical, clinical, AI, or knowledge-workflow priority evidenced in recent papers/posts)
- (Bullet 2: Second priority or cross-functional trend)
- (Bullet 3: Third priority or content consumption need)

### PRODUCT_ALIGNMENT
- (Bullet 1: Specific journal subject tier or flagship title type to position and why)
- (Bullet 2: Specific reference eBook / methods / protocols collection to position and why)
- (Bullet 3: Enterprise licensing / KM workflow angle)

### OUTREACH_PITCH
(A tailored, polite 3-4 sentence email/LinkedIn outreach message referencing their recent focus area without sounding creepy.)

### DISCOVERY_QUESTIONS
- (Question 1 for the sales/product meeting)
- (Question 2 for the sales/product meeting)
- (Question 3 for the sales/product meeting)
"""

    try:
        client = genai.Client(api_key=gemini_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.3),
        )
        raw_md = response.text or ""

        def _extract_sec(header: str) -> str:
            pattern = rf"###\s*{header}\s*\n(.*?)(?=\n###\s*[A-Z_]+|\Z)"
            m = re.search(pattern, raw_md, flags=re.DOTALL)
            return m.group(1).strip() if m else ""

        def _parse_bullets(block: str, default_list: list) -> list:
            items = [
                re.sub(r"^[-*•\d.)]+\s*", "", line).strip()
                for line in block.splitlines()
                if line.strip()
            ]
            return items if items else default_list

        exec_sum = _extract_sec("EXECUTIVE_SUMMARY") or fallback_priorities[0]
        prios = _parse_bullets(_extract_sec("TOP_PRIORITIES"), fallback_priorities)
        prods = _parse_bullets(_extract_sec("PRODUCT_ALIGNMENT"), fallback_products)
        pitch = _extract_sec("OUTREACH_PITCH") or fallback_pitch
        quests = _parse_bullets(_extract_sec("DISCOVERY_QUESTIONS"), fallback_questions)

        return {
            "source_engine": "Gemini 2.5 Flash Executive Intelligence",
            "executive_summary": exec_sum,
            "priorities": prios[:4],
            "product_recommendations": prods[:4],
            "outreach_pitch": pitch,
            "discovery_questions": quests[:4],
            "venues_to_note": venues_found[:5],
        }
    except Exception as exc:
        return {
            "source_engine": f"Structured Metadata Synthesis (Gemini fallback: {str(exc)[:60]})",
            "executive_summary": fallback_priorities[0],
            "priorities": fallback_priorities,
            "product_recommendations": fallback_products,
            "outreach_pitch": fallback_pitch,
            "discovery_questions": fallback_questions,
            "venues_to_note": venues_found[:5],
        }


def build_individual_briefing_html(
    person_name: str,
    company_name: str,
    company_sector: str,
    role_title: str,
    division_str: str,
    email_str: str,
    h_index: int,
    lookback_months: int,
    activity_bundle: dict,
    briefing_data: dict,
    person_links: dict,
    pasted_posts_included: bool,
) -> str:
    """Render a clean, printable 1-2 page HTML/PDF Executive Briefing on a single decision-maker."""
    esc = html.escape
    today_str = datetime.now().strftime("%d %B %Y")
    recent_works = activity_bundle.get("recent_works") or []
    window_lbl = activity_bundle.get("window_label", f"Last {lookback_months} Months")
    used_fb = activity_bundle.get("used_fallback", False)

    prio_html = "".join([f"<li>{esc(p)}</li>" for p in briefing_data["priorities"]])
    prod_html = "".join([f"<li>{esc(p)}</li>" for p in briefing_data["product_recommendations"]])
    quest_html = "".join([f"<li>{esc(q)}</li>" for q in briefing_data["discovery_questions"]])

    works_rows_html = ""
    if recent_works:
        for idx, w in enumerate(recent_works[:8], start=1):
            w_title = esc(w["title"])
            w_url = esc(w["url"])
            title_cell = (
                f'<a href="{w_url}" target="_blank" style="color:#1D4ED8;text-decoration:none;font-weight:600;">{w_title}</a>'
                if w_url
                else f"<strong>{w_title}</strong>"
            )
            works_rows_html += f"""
            <tr>
                <td>{idx}</td>
                <td>{title_cell}<div style="font-size:10px;color:#64748B;">Topic: {esc(w['topic'] or '—')}</div></td>
                <td>{esc(w['date'])}</td>
                <td>{esc(w['type'])}</td>
                <td>{esc(w['venue'] or '—')}</td>
            </tr>
            """
    else:
        works_rows_html = '<tr><td colspan="5" style="text-align:center;color:#64748B;">No OpenAlex publications indexed (briefing synthesized from role & pasted social commentary).</td></tr>'

    fb_note = (
        " <em>(Expanded to latest indexed papers as no works fell strictly inside the date cutoff)</em>"
        if used_fb
        else ""
    )
    source_badge = (
        "OpenAlex Recent Works + Rep-Pasted LinkedIn Posts"
        if pasted_posts_included
        else "OpenAlex Recent Works & Preprints"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Executive Decision-Maker Briefing — {esc(person_name)} ({esc(company_name)})</title>
<style>
  @page {{ size: A4; margin: 12mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1E293B;
    background: #F1F5F9;
    margin: 0;
    padding: 16px;
    line-height: 1.45;
  }}
  .toolbar {{
    max-width: 960px;
    margin: 0 auto 12px auto;
    background: #0F172A;
    color: #F8FAFC;
    padding: 10px 18px;
    border-radius: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
  }}
  .print-btn {{
    background: #2563EB;
    color: #FFFFFF;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    font-weight: 600;
    cursor: pointer;
  }}
  .sheet {{
    max-width: 960px;
    margin: 0 auto;
    background: #FFFFFF;
    border-radius: 10px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.08);
    overflow: hidden;
  }}
  .hero {{
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #0284C7 100%);
    color: #FFFFFF;
    padding: 22px 28px;
  }}
  .hero-tag {{
    display: inline-block;
    background: rgba(255,255,255,0.16);
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
  }}
  .hero h1 {{
    margin: 0 0 4px 0;
    font-size: 23px;
    font-weight: 700;
  }}
  .hero-sub {{
    margin: 0 0 10px 0;
    font-size: 13.5px;
    color: #DBEAFE;
  }}
  .hero-meta {{
    border-top: 1px solid rgba(255,255,255,0.2);
    padding-top: 8px;
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: #E0F2FE;
  }}
  .body-pad {{ padding: 22px 28px; }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 18px;
  }}
  .kpi-card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1D4ED8;
    border-radius: 7px;
    padding: 9px 11px;
  }}
  .kpi-lbl {{ font-size: 9.5px; font-weight: 700; color: #64748B; text-transform: uppercase; }}
  .kpi-val {{ font-size: 14px; font-weight: 700; color: #0F172A; margin-top: 2px; word-break: break-word; }}
  .summary-box {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 4px solid #1D4ED8;
    border-radius: 7px;
    padding: 12px 16px;
    margin-bottom: 18px;
    font-size: 13px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 18px;
  }}
  .panel {{
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 12px 15px;
    background: #FFFFFF;
  }}
  .panel h3 {{
    margin: 0 0 8px 0;
    font-size: 13.5px;
    color: #1E3A8A;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 5px;
  }}
  .panel ul {{ margin: 0; padding-left: 17px; font-size: 12.2px; }}
  .panel li {{ margin-bottom: 6px; }}
  .pitch-box {{
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-left: 4px solid #16A34A;
    border-radius: 7px;
    padding: 12px 16px;
    margin-bottom: 18px;
  }}
  .pitch-box h3 {{ margin: 0 0 6px 0; font-size: 13.5px; color: #14532D; }}
  .pitch-box p {{ margin: 0; font-size: 12.5px; font-style: italic; color: #1E293B; }}
  h2.sec-head {{
    font-size: 14.5px;
    color: #0F172A;
    margin: 18px 0 8px 0;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 4px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
    margin-bottom: 14px;
  }}
  th {{
    background: #0F172A;
    color: #FFFFFF;
    text-align: left;
    padding: 6px 8px;
  }}
  td {{
    padding: 6px 8px;
    border-bottom: 1px solid #E2E8F0;
    vertical-align: top;
  }}
  tr:nth-child(even) {{ background: #F8FAFC; }}
  .links-strip {{
    display: flex;
    gap: 10px;
    margin-bottom: 16px;
    flex-wrap: wrap;
  }}
  .link-pill {{
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    color: #0F172A;
    padding: 5px 10px;
    border-radius: 5px;
    text-decoration: none;
    font-size: 11px;
    font-weight: 600;
  }}
  .footer {{
    border-top: 1px solid #E2E8F0;
    padding-top: 8px;
    font-size: 10.5px;
    color: #64748B;
    display: flex;
    justify-content: space-between;
  }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .toolbar {{ display: none !important; }}
    .sheet {{ box-shadow: none; border-radius: 0; max-width: 100%; }}
  }}
</style>
</head>
<body>
  <div class="toolbar">
    <span><strong>Executive Decision-Maker Briefing (1–2 Page Account Sheet)</strong> — Ready for Sales & Product Team</span>
    <button class="print-btn" onclick="window.print()">🖨️ Print / Save as PDF</button>
  </div>

  <div class="sheet">
    <div class="hero">
      <div class="hero-tag">Individual Stakeholder Intelligence Brief • {esc(company_sector)}</div>
      <h1>{esc(person_name)}</h1>
      <p class="hero-sub">{esc(role_title)} at <strong>{esc(company_name)}</strong></p>
      <div class="hero-meta">
        <span>Evidence Window: <strong>{esc(window_lbl)}</strong> ({esc(source_badge)})</span>
        <span>Prepared: <strong>{today_str}</strong></span>
      </div>
    </div>

    <div class="body-pad">
      <div class="kpi-row">
        <div class="kpi-card">
          <div class="kpi-lbl">Corporate Email</div>
          <div class="kpi-val">{esc(email_str)}</div>
        </div>
        <div class="kpi-card" style="border-top-color:#0D9488;">
          <div class="kpi-lbl">Research Impact</div>
          <div class="kpi-val">{f"h-index: {h_index}" if h_index > 0 else "Non-Publishing Buyer"}</div>
        </div>
        <div class="kpi-card" style="border-top-color:#7C3AED;">
          <div class="kpi-lbl">Recent Works Indexed</div>
          <div class="kpi-val">{len(recent_works)} paper(s)</div>
        </div>
        <div class="kpi-card" style="border-top-color:#D97706;">
          <div class="kpi-lbl">Department / Unit</div>
          <div class="kpi-val" style="font-size:11.5px;">{esc(division_str[:65])}</div>
        </div>
      </div>

      <div class="links-strip">
        <a class="link-pill" href="{esc(person_links['profile_url'])}" target="_blank">🔗 LinkedIn Profile Search ↗</a>
        <a class="link-pill" href="{esc(person_links['posts_url'])}" target="_blank">📝 Recent LinkedIn Posts Search ↗</a>
        <a class="link-pill" href="{esc(person_links['talks_url'])}" target="_blank">🎙️ Interviews & Keynote Talks ↗</a>
      </div>

      <div class="summary-box">
        <strong>Executive Focus Summary:</strong> {esc(briefing_data['executive_summary'])}
      </div>

      <div class="two-col">
        <div class="panel">
          <h3>🎯 Last {lookback_months}-Month Priorities & Focus Signals</h3>
          <ul>{prio_html}</ul>
        </div>
        <div class="panel">
          <h3>📚 Recommended Journals & eBooks to Position</h3>
          <ul>{prod_html}</ul>
        </div>
      </div>

      <div class="pitch-box">
        <h3>✉️ Recommended Sales & Product Outreach Angle</h3>
        <p>"{esc(briefing_data['outreach_pitch'])}"</p>
      </div>

      <div class="panel" style="margin-bottom:18px;">
        <h3>💬 Key Discovery Questions for Your Sales / Product Meeting</h3>
        <ul>{quest_html}</ul>
      </div>

      <h2 class="sec-head">📄 Recent Publications & Preprints Evidence ({esc(window_lbl)}){fb_note}</h2>
      <table>
        <thead>
          <tr>
            <th style="width:32px;">#</th>
            <th>Publication / Preprint Title & Topic</th>
            <th style="width:88px;">Date</th>
            <th style="width:85px;">Type</th>
            <th style="width:160px;">Journal / Source</th>
          </tr>
        </thead>
        <tbody>
          {works_rows_html}
        </tbody>
      </table>

      <div class="footer">
        <span>Generated via {esc(briefing_data['source_engine'])} • Compliant public-domain metadata & user-provided notes.</span>
        <span>{esc(company_name)} • {today_str}</span>
      </div>
    </div>
  </div>
</body>
</html>"""


# -----------------------------------------------------------------------------
# BATCH COMPANY UPLOAD HELPERS
# -----------------------------------------------------------------------------
def resolve_uploaded_company_name(raw_name: str, df_in_corps: pd.DataFrame, api_key_str: str = "") -> dict | None:
    q = raw_name.strip()
    if not q:
        return None

    if not df_in_corps.empty:
        exact = df_in_corps[df_in_corps["name"].str.lower() == q.lower()]
        if not exact.empty:
            row = exact.iloc[0]
            return {
                "id": row["id"],
                "name": row["name"],
                "city": row["city"],
                "sector": row["sector"],
                "works_count": int(row["works_count"]),
                "h_index": int(row["h_index"]),
                "homepage_url": row["homepage_url"],
            }

        contains = df_in_corps[df_in_corps["name"].str.contains(re.escape(q), case=False, na=False)]
        if not contains.empty:
            row = contains.sort_values("works_count", ascending=False).iloc[0]
            return {
                "id": row["id"],
                "name": row["name"],
                "city": row["city"],
                "sector": row["sector"],
                "works_count": int(row["works_count"]),
                "h_index": int(row["h_index"]),
                "homepage_url": row["homepage_url"],
            }

    data = oa_get(
        "/institutions",
        {
            "search": q,
            "filter": "country_code:IN,type:company",
            "per_page": 3,
            "select": "id,display_name,geo,works_count,summary_stats,topics,homepage_url",
        },
        api_key_override=api_key_str,
    )
    results = data.get("results", [])
    if not results:
        data_global = oa_get(
            "/institutions",
            {
                "search": q,
                "filter": "type:company",
                "per_page": 3,
                "select": "id,display_name,geo,works_count,summary_stats,topics,homepage_url",
            },
            api_key_override=api_key_str,
        )
        results = data_global.get("results", [])

    if results:
        best = results[0]
        stats = best.get("summary_stats") or {}
        return {
            "id": (best.get("id") or "").replace("https://openalex.org/", ""),
            "name": best.get("display_name") or q,
            "city": ((best.get("geo") or {}).get("city") or ""),
            "sector": classify_corporate_sector(best.get("topics") or []),
            "works_count": int(best.get("works_count") or 0),
            "h_index": int(stats.get("h_index") or 0),
            "homepage_url": best.get("homepage_url") or "",
        }
    return None


def parse_uploaded_company_list(uploaded_file) -> list[str]:
    if uploaded_file is None:
        return []
    fname = uploaded_file.name.lower()
    if fname.endswith(".csv"):
        df_up = pd.read_csv(uploaded_file)
    else:
        df_up = pd.read_excel(uploaded_file)

    if df_up.empty:
        return []

    target_col = df_up.columns[0]
    for col in df_up.columns:
        if any(k in str(col).lower() for k in ("company", "organization", "organisation", "corporate", "account", "name")):
            target_col = col
            break

    names = [str(x).strip() for x in df_up[target_col].dropna().tolist() if str(x).strip() and str(x).strip().lower() != "nan"]
    return list(dict.fromkeys(names))


def build_batch_excel_bytes(df_companies_summary: pd.DataFrame, df_all_leads: pd.DataFrame, df_all_km: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df_companies_summary.to_excel(writer, sheet_name="Account_Buyer_Summary", index=False)
        if not df_all_leads.empty:
            df_all_leads.drop(columns=["Author_ID"], errors="ignore").to_excel(
                writer, sheet_name="RD_Lab_Heads_Influencers", index=False
            )
        if not df_all_km.empty:
            df_all_km.drop(columns=["Author_ID"], errors="ignore").to_excel(
                writer, sheet_name="KM_Library_IP_Contacts", index=False
            )
    return output.getvalue()


# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Prospecting Settings")
    current_api_key = get_api_key()
    current_gemini_key = get_gemini_api_key()

    with st.spinner("Loading Indian corporate R&D directory from OpenAlex..."):
        df_corps_india = fetch_indian_corporates(api_key_str=current_api_key)

    scan_depth = st.radio(
        "📄 Publication Scan Depth per Company:",
        options=[50, 100],
        index=0,
        horizontal=True,
        help="50 papers is fast (~1–2 sec/company). Choose 100 for deep-dive accounts.",
    )

    top_leads_limit = st.selectbox(
        "👥 Max R&D Lab Heads per Company:",
        options=[5, 10, 15, 20],
        index=1,
    )

    include_children = st.toggle(
        "Include Subsidiary / Child R&D Centres (ROR Lineage)",
        value=False,
        help="Includes affiliated R&D subsidiaries linked under the parent company's ROR record.",
    )

    st.divider()
    col_s1, col_s2 = st.columns([2, 1])
    with col_s1:
        st.caption(f"🏢 **{len(df_corps_india):,}** Indian corporates indexed")
    with col_s2:
        if st.button("🔄 Refresh", use_container_width=True):
            fetch_indian_corporates.clear()
            st.rerun()

    with st.expander("🔑 API Keys (OpenAlex & Gemini)"):
        st.text_input(
            "OpenAlex API Key (optional)",
            type="password",
            key="user_api_key",
        )
        st.text_input(
            "Gemini API Key (for AI Strategy Briefings)",
            type="password",
            key="user_gemini_key",
        )
        if current_gemini_key:
            st.success("Gemini API Key active.")
        else:
            st.caption("No Gemini key set — briefings will use structured metadata synthesis.")


# -----------------------------------------------------------------------------
# MAIN HEADER & WORKFLOW TABS
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="main-header">🎯 Corporate Decision-Maker & R&D Budget Influencer Finder</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Identify senior R&D lab heads, internal business units, KM contacts & generate Whole-Company and Individual Executive Briefings</div>',
    unsafe_allow_html=True,
)

tab_single, tab_batch = st.tabs(
    [
        "🔍 Single Corporate Account Deep-Dive",
        "📤 Batch Target Account Upload (CSV / Excel)",
    ]
)

# =============================================================================
# TAB 1: SINGLE CORPORATE ACCOUNT DEEP-DIVE + BOTH BRIEFING GENERATORS
# =============================================================================
with tab_single:
    if df_corps_india.empty:
        st.warning("Unable to load corporate directory from OpenAlex. Please check your connection or API key.")
    else:
        f1, f2, f3 = st.columns([1.1, 1.1, 1.5])
        with f1:
            sector_filter = st.selectbox(
                "🏭 Filter by Industry Sector:",
                options=list(CORPORATE_SECTORS.keys()),
                index=0,
            )
        with f2:
            name_query = st.text_input(
                "🔎 Filter by Company Name or City:",
                placeholder="e.g. Biocon, TCS, Dr. Reddy's, Bengaluru...",
            )

        filtered_corps = df_corps_india.copy()
        if sector_filter != "All Corporate Sectors":
            filtered_corps = filtered_corps[filtered_corps["sector"] == sector_filter]
        if name_query.strip():
            q = name_query.strip()
            mask = filtered_corps["name"].str.contains(q, case=False, na=False) | filtered_corps["city"].str.contains(
                q, case=False, na=False
            )
            filtered_corps = filtered_corps[mask]

        with f3:
            if filtered_corps.empty:
                st.warning("No corporates matched your filter.")
                selected_corp_row = None
            else:
                corp_labels = filtered_corps["label"].tolist()
                chosen_label = st.selectbox(
                    f"🏢 Select Target Corporate ({len(corp_labels):,} matches):",
                    options=corp_labels,
                    index=0,
                )
                selected_corp_row = filtered_corps[filtered_corps["label"] == chosen_label].iloc[0]

        if selected_corp_row is not None:
            co_id = str(selected_corp_row["id"])
            co_name = str(selected_corp_row["name"])
            co_city = str(selected_corp_row["city"]) or "India"
            co_sector = str(selected_corp_row["sector"])
            co_works = int(selected_corp_row["works_count"])
            co_cites = int(selected_corp_row["cited_by_count"])
            co_h = int(selected_corp_row["h_index"])

            with st.spinner(f"Scanning recent {scan_depth} publications & R&D leadership signals for {co_name}..."):
                dm_result = scan_corporate_decision_makers(
                    inst_id=co_id,
                    company_name=co_name,
                    scan_papers=scan_depth,
                    include_children=include_children,
                    top_n_leads=top_leads_limit,
                    api_key_str=current_api_key,
                )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Corporate R&D Entity", co_name, f"{co_city} • {co_sector.split(' ', 1)[-1]}")
            m2.metric("Total Indexed Papers", f"{co_works:,}", f"Scanned latest {dm_result['papers_scanned']} works")
            m3.metric("Institutional h-index", f"{co_h}", f"{co_cites:,} total citations")
            m4.metric("Senior R&D Leads Found", f"{len(dm_result['df_influencers'])}", "Corresponding & last authors")

            st.markdown("#### 🧭 One-Click Executive & Buyer Search Routes (Non-Publishing Gatekeepers)")
            xlinks = dm_result["xray_links"]
            b1, b2, b3, b4 = st.columns(4)
            with b1:
                st.link_button(
                    "📚 KM / Corporate Library ↗",
                    url=xlinks["km_url"],
                    use_container_width=True,
                    type="primary",
                )
            with b2:
                st.link_button(
                    "🔬 VP / Director of R&D ↗",
                    url=xlinks["rd_url"],
                    use_container_width=True,
                )
            with b3:
                st.link_button(
                    "💳 Procurement / Licensing ↗",
                    url=xlinks["proc_url"],
                    use_container_width=True,
                )
            with b4:
                st.link_button(
                    "📝 Company LinkedIn Posts ↗",
                    url=xlinks["posts_url"],
                    use_container_width=True,
                )

            if dm_result["divisions"]:
                st.markdown("#### 🏢 Internal R&D Divisions & Business Units Detected in Papers")
                pills_html = "".join(
                    [f'<span class="division-pill">{html.escape(div)}</span>' for div in dm_result["divisions"]]
                )
                st.markdown(pills_html, unsafe_allow_html=True)

            df_km_single = dm_result["df_km_contacts"]
            if not df_km_single.empty:
                st.markdown(f"#### 📚 Knowledge Management / Library / IP / Medical Affairs Contacts ({co_name})")
                st.dataframe(
                    df_km_single.drop(columns=["Author_ID"], errors="ignore"),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "LinkedIn Search": st.column_config.LinkColumn("LinkedIn", display_text="Find ↗"),
                        "OpenAlex Profile": st.column_config.LinkColumn("OpenAlex", display_text="Profile ↗"),
                    },
                )

            st.markdown(f"#### 🔬 Top Senior R&D Lab Heads & Budget Influencers ({co_name})")
            df_inf_single = dm_result["df_influencers"]
            if not df_inf_single.empty:
                st.dataframe(
                    df_inf_single.drop(columns=["Author_ID"], errors="ignore"),
                    use_container_width=True,
                    hide_index=True,
                    height=380,
                    column_config={
                        "LinkedIn Search": st.column_config.LinkColumn("LinkedIn", display_text="Find on LinkedIn ↗"),
                        "OpenAlex Profile": st.column_config.LinkColumn("OpenAlex", display_text="View Profile ↗"),
                    },
                )

                single_summary_df = pd.DataFrame(
                    [
                        {
                            "Company Name": co_name,
                            "City": co_city,
                            "Primary R&D Sector": co_sector,
                            "Total Indexed Papers": co_works,
                            "Institutional h-index": co_h,
                            "KM / Library Buyer Search URL": xlinks["km_url"],
                            "VP / Director R&D Search URL": xlinks["rd_url"],
                            "Procurement / Licensing Search URL": xlinks["proc_url"],
                            "Internal Divisions Sample": " | ".join(dm_result["divisions"][:4]) if dm_result["divisions"] else "—",
                        }
                    ]
                )
                df_inf_export = df_inf_single.copy()
                df_inf_export.insert(0, "Company Name", co_name)
                df_km_export = df_km_single.copy()
                if not df_km_export.empty:
                    df_km_export.insert(0, "Company Name", co_name)

                excel_bytes = build_batch_excel_bytes(single_summary_df, df_inf_export, df_km_export)
                safe_co = re.sub(r"[^A-Za-z0-9]+", "_", co_name).strip("_")[:35]
                st.download_button(
                    label=f"⬇️ Download {co_name} Decision-Makers Workbook (.xlsx)",
                    data=excel_bytes,
                    file_name=f"Decision_Makers_{safe_co}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            else:
                st.info("No senior corresponding or last-author leads indexed in recent publications for this company.")

            # -----------------------------------------------------------------
            # SIDE-BY-SIDE BRIEFING GENERATORS: WHOLE-COMPANY & INDIVIDUAL
            # -----------------------------------------------------------------
            st.divider()
            st.markdown(f"### 📑 Executive Strategy & Stakeholder Briefings ({co_name})")
            st.caption(
                "Generate either a **Whole-Company R&D & Content Strategy Brief** (account-wide direction, news & portfolio fit) or a **1–2 Page Individual Stakeholder Briefing** right from this screen."
            )

            col_co_brief, col_ind_brief = st.columns(2, gap="large")

            # === LEFT COLUMN: WHOLE-COMPANY R&D & BUYING STRATEGY BRIEF ===
            with col_co_brief:
                with st.container(border=True):
                    st.markdown(f"#### 🏢 Whole-Company Strategy Brief ({co_name})")
                    st.caption(
                        "Synthesizes company-wide 6–12 month R&D topic momentum, active business units, recent public news, and journals/eBooks positioning."
                    )

                    co_lookback_choice = st.radio(
                        "Company Trend Window:",
                        options=["Last 6 Months (180 Days)", "Last 12 Months (365 Days)"],
                        index=0,
                        horizontal=True,
                        key="co_lookback_radio",
                    )
                    co_months = 6 if "6 Months" in co_lookback_choice else 12
                    co_days = 180 if co_months == 6 else 365

                    pasted_co_posts = st.text_area(
                        "📋 Optional: Paste Company LinkedIn Posts / Annual Report Highlights:",
                        placeholder=f"Paste recent announcements or R&D updates from {co_name}'s official LinkedIn page...",
                        height=115,
                        key="co_pasted_posts_box",
                    )

                    if st.button(f"🏢 Generate Whole-Company Strategy Brief", type="primary", use_container_width=True, key="btn_gen_co_brief"):
                        with st.spinner(f"Analyzing {co_name}'s last {co_months} months of R&D momentum & public news..."):
                            co_signals = fetch_company_strategic_signals(
                                inst_id=co_id,
                                company_name=co_name,
                                lookback_days=co_days,
                                include_children=include_children,
                                api_key_str=current_api_key,
                            )
                            co_strat = synthesize_company_strategy_text(
                                company_name=co_name,
                                company_sector=co_sector,
                                city=co_city,
                                divisions=dm_result["divisions"],
                                df_influencers=df_inf_single,
                                df_km_contacts=df_km_single,
                                company_signals=co_signals,
                                pasted_company_posts=pasted_co_posts,
                                lookback_months=co_months,
                                gemini_key=current_gemini_key,
                            )
                            co_html = build_company_strategy_html(
                                company_name=co_name,
                                company_sector=co_sector,
                                city=co_city,
                                total_works=co_works,
                                h_index=co_h,
                                lookback_months=co_months,
                                dm_result=dm_result,
                                company_signals=co_signals,
                                strategy_data=co_strat,
                                pasted_posts_included=bool(pasted_co_posts.strip()),
                            )
                            st.session_state["active_briefing_html"] = co_html
                            st.session_state["active_briefing_filename"] = f"Company_Strategy_Brief_{safe_co}.html"
                            st.session_state["active_briefing_title"] = f"Whole-Company Strategy Brief — {co_name}"

            # === RIGHT COLUMN: INDIVIDUAL 1–2 PAGE STAKEHOLDER BRIEFING ===
            with col_ind_brief:
                with st.container(border=True):
                    st.markdown("#### 👤 Individual 1–2 Page Stakeholder Briefing")
                    st.caption(
                        "Select an R&D Lab Head / KM contact above—or enter a Corporate Librarian found on LinkedIn—for a personalized 1–2 page briefing."
                    )

                    person_choices = {}
                    if not df_inf_single.empty:
                        for _, r in df_inf_single.iterrows():
                            lbl = f"🔬 {r['R&D Lab Head / Influencer']} (h-index {r['h-index']} • {r['Leadership Signal']})"
                            person_choices[lbl] = {
                                "author_id": str(r["Author_ID"]),
                                "name": str(r["R&D Lab Head / Influencer"]),
                                "role": str(r["Leadership Signal"]),
                                "division": str(r["Internal Department / R&D Division"]),
                                "email": str(r["Corporate Email"]),
                                "h_index": int(r["h-index"]),
                            }
                    if not df_km_single.empty:
                        for _, kr in df_km_single.iterrows():
                            lbl = f"📚 {kr['Contact Name']} (KM / Library / IP Signal)"
                            if lbl not in person_choices:
                                person_choices[lbl] = {
                                    "author_id": str(kr.get("Author_ID") or ""),
                                    "name": str(kr["Contact Name"]),
                                    "role": "Knowledge Management / Information Services",
                                    "division": str(kr["Department / Unit Signal"]),
                                    "email": str(kr["Corporate Email"]),
                                    "h_index": 0,
                                }

                    manual_entry_label = "➕ Enter Custom Buyer / Corporate Librarian (Found on LinkedIn)"
                    person_choices[manual_entry_label] = None

                    selected_person_lbl = st.selectbox(
                        "Select Decision-Maker / Stakeholder:",
                        options=list(person_choices.keys()),
                        index=0,
                        key="briefing_person_select",
                    )

                    lookback_choice = st.radio(
                        "Individual Lookback Window:",
                        options=["Last 6 Months (180 Days)", "Last 3 Months (90 Days)"],
                        index=0,
                        horizontal=True,
                        key="ind_lookback_radio",
                    )
                    lookback_months = 6 if "6 Months" in lookback_choice else 3
                    lookback_days = 180 if lookback_months == 6 else 90

                    chosen_meta = person_choices[selected_person_lbl]
                    if chosen_meta is None:
                        mc1, mc2 = st.columns(2)
                        with mc1:
                            target_person_name = st.text_input("Stakeholder Full Name:", placeholder="e.g. Ananya Sharma")
                        with mc2:
                            target_person_role = st.text_input("Job Title / Role:", value="Head of Knowledge Management")
                        target_person_email = st.text_input("Corporate Email (if known):", value="—")
                        target_author_id = ""
                        target_division = target_person_role
                        target_h_index = 0
                    else:
                        target_person_name = chosen_meta["name"]
                        target_person_role = chosen_meta["role"]
                        target_person_email = chosen_meta["email"]
                        target_author_id = chosen_meta["author_id"]
                        target_division = chosen_meta["division"]
                        target_h_index = chosen_meta["h_index"]

                    if target_person_name.strip():
                        p_links = build_person_public_links(target_person_name, co_name)
                        lk1, lk2, lk3 = st.columns(3)
                        with lk1:
                            st.link_button("🔗 LinkedIn ↗", url=p_links["profile_url"], use_container_width=True)
                        with lk2:
                            st.link_button("📝 Public Posts ↗", url=p_links["posts_url"], use_container_width=True)
                        with lk3:
                            st.link_button("🎙️ Interviews ↗", url=p_links["talks_url"], use_container_width=True)

                        pasted_linkedin_posts = st.text_area(
                            "📋 Optional: Paste Stakeholder's Recent LinkedIn Posts / Bio:",
                            placeholder="Paste 2–5 recent LinkedIn posts or profile bio notes here...",
                            height=85,
                            key="pasted_posts_box",
                        )

                        if st.button("👤 Generate Individual 1–2 Page Briefing", type="primary", use_container_width=True, key="btn_gen_ind_brief"):
                            with st.spinner(f"Analyzing last {lookback_months} months of activity for {target_person_name}..."):
                                act_bundle = fetch_person_recent_activity(
                                    author_short_id=target_author_id,
                                    lookback_days=lookback_days,
                                    api_key_str=current_api_key,
                                )
                                brief_synthesis = synthesize_executive_briefing_text(
                                    person_name=target_person_name.strip(),
                                    company_name=co_name,
                                    role_title=target_person_role.strip() or "R&D / Knowledge Stakeholder",
                                    division_str=target_division,
                                    h_index=target_h_index,
                                    recent_works=act_bundle["recent_works"],
                                    pasted_posts=pasted_linkedin_posts,
                                    lookback_months=lookback_months,
                                    gemini_key=current_gemini_key,
                                )
                                brief_html = build_individual_briefing_html(
                                    person_name=target_person_name.strip(),
                                    company_name=co_name,
                                    company_sector=co_sector,
                                    role_title=target_person_role.strip() or "R&D / Knowledge Stakeholder",
                                    division_str=target_division,
                                    email_str=target_person_email.strip() or "—",
                                    h_index=target_h_index,
                                    lookback_months=lookback_months,
                                    activity_bundle=act_bundle,
                                    briefing_data=brief_synthesis,
                                    person_links=p_links,
                                    pasted_posts_included=bool(pasted_linkedin_posts.strip()),
                                )
                                b_person_slug = re.sub(
                                    r"[^A-Za-z0-9]+", "_", target_person_name.strip()
                                ).strip("_")[:35]
                                st.session_state["active_briefing_html"] = brief_html
                                st.session_state["active_briefing_filename"] = f"Executive_Briefing_{b_person_slug}.html"
                                st.session_state["active_briefing_title"] = f"Individual Briefing — {target_person_name.strip()}"

            # === FULL-WIDTH PREVIEW & DOWNLOAD FOR WHICHEVER BRIEF WAS GENERATED ===
            if st.session_state.get("active_briefing_html"):
                st.markdown(f"#### 👁️ Live Preview: {st.session_state.get('active_briefing_title', 'Executive Briefing')}")
                st.download_button(
                    label=f"📥 Download {st.session_state.get('active_briefing_title', 'Briefing')} (Print / PDF Ready)",
                    data=st.session_state["active_briefing_html"].encode("utf-8"),
                    file_name=st.session_state.get("active_briefing_filename", "Executive_Briefing.html"),
                    mime="text/html",
                    type="primary",
                )
                st.components.v1.html(
                    st.session_state["active_briefing_html"],
                    height=880,
                    scrolling=True,
                )


# =============================================================================
# TAB 2: BATCH TARGET ACCOUNT UPLOAD (CSV / EXCEL)
# =============================================================================
with tab_batch:
    st.subheader("📤 Batch Corporate Prospecting (Upload Your Target Account List)")
    st.caption(
        "Upload a CSV or Excel (.xlsx) file containing a column of target company names (up to 75 companies per batch). The tool resolves each company in OpenAlex, extracts top R&D lab heads, internal divisions & KM contacts, and builds a unified multi-sheet Excel workbook."
    )

    sample_template = pd.DataFrame(
        {
            "Company Name": [
                "Tata Consultancy Services",
                "Biocon",
                "Dr. Reddy's Laboratories",
                "Reliance Industries",
                "Infosys",
            ]
        }
    )
    col_up1, col_up2 = st.columns([2.0, 1.0])
    with col_up1:
        uploaded_accounts = st.file_uploader(
            "Upload Target Companies (.csv or .xlsx)",
            type=["csv", "xlsx"],
            key="batch_corp_uploader",
        )
    with col_up2:
        st.download_button(
            label="📄 Download Sample CSV Template",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="sample_target_corporates.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if uploaded_accounts is not None:
        raw_company_names = parse_uploaded_company_list(uploaded_accounts)
        if not raw_company_names:
            st.error("No company names found in the uploaded file. Please ensure the first column contains company names.")
        else:
            max_batch = 75
            if len(raw_company_names) > max_batch:
                st.warning(f"Uploaded {len(raw_company_names)} companies; processing the first {max_batch} in this batch.")
                raw_company_names = raw_company_names[:max_batch]

            st.info(f"Loaded **{len(raw_company_names)}** target company names. Click below to run batch decision-maker extraction.")

            if st.button("🚀 Run Batch Decision-Maker Scan", type="primary"):
                progress_bar = st.progress(0, text="Resolving companies in OpenAlex...")
                resolved_items = []
                unmatched_names = []

                with ThreadPoolExecutor(max_workers=8) as pool:
                    fut_map = {
                        pool.submit(resolve_uploaded_company_name, cname, df_corps_india, current_api_key): cname
                        for cname in raw_company_names
                    }
                    done_cnt = 0
                    for fut in as_completed(fut_map):
                        orig_name = fut_map[fut]
                        done_cnt += 1
                        progress_bar.progress(
                            int((done_cnt / len(raw_company_names)) * 40),
                            text=f"Matched {done_cnt}/{len(raw_company_names)} accounts...",
                        )
                        match_obj = fut.result()
                        if match_obj and match_obj.get("id"):
                            match_obj["uploaded_name"] = orig_name
                            resolved_items.append(match_obj)
                        else:
                            unmatched_names.append(orig_name)

                summary_batch_rows = []
                all_leads_frames = []
                all_km_frames = []

                if resolved_items:
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        scan_futs = {
                            pool.submit(
                                scan_corporate_decision_makers,
                                item["id"],
                                item["name"],
                                scan_depth,
                                include_children,
                                top_leads_limit,
                                current_api_key,
                            ): item
                            for item in resolved_items
                        }
                        scanned_cnt = 0
                        for fut in as_completed(scan_futs):
                            item = scan_futs[fut]
                            scanned_cnt += 1
                            progress_bar.progress(
                                40 + int((scanned_cnt / len(resolved_items)) * 60),
                                text=f"Extracting R&D leads ({scanned_cnt}/{len(resolved_items)}): {item['name']}...",
                            )
                            res = fut.result()
                            df_l = res["df_influencers"]
                            df_k = res["df_km_contacts"]
                            xlinks = res["xray_links"]

                            top_lead_str = "—"
                            if not df_l.empty:
                                lead_snippets = []
                                for _, lr in df_l.head(3).iterrows():
                                    em = f" [{lr['Corporate Email']}]" if lr["Corporate Email"] != "—" else ""
                                    lead_snippets.append(f"{lr['R&D Lab Head / Influencer']} (h={lr['h-index']}){em}")
                                top_lead_str = "; ".join(lead_snippets)

                            km_str = "None indexed (use KM Search URL)"
                            if not df_k.empty:
                                km_str = "; ".join(
                                    [f"{kr['Contact Name']} ({kr['Corporate Email']})" for _, kr in df_k.head(2).iterrows()]
                                )

                            summary_batch_rows.append(
                                {
                                    "Uploaded Name": item["uploaded_name"],
                                    "Matched OpenAlex Corporate": item["name"],
                                    "City": item["city"] or "India",
                                    "Primary R&D Sector": item["sector"],
                                    "Total Indexed Works": item["works_count"],
                                    "Institutional h-index": item["h_index"],
                                    "Top R&D Lab Heads / Budget Influencers": top_lead_str,
                                    "KM / Library / IP Contacts in Papers": km_str,
                                    "Internal R&D Divisions": " | ".join(res["divisions"][:3]) if res["divisions"] else "—",
                                    "KM / Library Buyer Search URL": xlinks["km_url"],
                                    "VP / Director R&D Search URL": xlinks["rd_url"],
                                    "Procurement / Licensing Search URL": xlinks["proc_url"],
                                }
                            )

                            if not df_l.empty:
                                df_l_copy = df_l.copy()
                                df_l_copy.insert(0, "Company Name", item["name"])
                                all_leads_frames.append(df_l_copy)

                            if not df_k.empty:
                                df_k_copy = df_k.copy()
                                df_k_copy.insert(0, "Company Name", item["name"])
                                all_km_frames.append(df_k_copy)

                progress_bar.empty()

                for unm in unmatched_names:
                    xlinks_unm = build_corporate_xray_links(unm)
                    summary_batch_rows.append(
                        {
                            "Uploaded Name": unm,
                            "Matched OpenAlex Corporate": "Not Indexed in OpenAlex",
                            "City": "—",
                            "Primary R&D Sector": "—",
                            "Total Indexed Works": 0,
                            "Institutional h-index": 0,
                            "Top R&D Lab Heads / Budget Influencers": "—",
                            "KM / Library / IP Contacts in Papers": "Use KM Search URL",
                            "Internal R&D Divisions": "—",
                            "KM / Library Buyer Search URL": xlinks_unm["km_url"],
                            "VP / Director R&D Search URL": xlinks_unm["rd_url"],
                            "Procurement / Licensing Search URL": xlinks_unm["proc_url"],
                        }
                    )

                df_batch_summary = pd.DataFrame(summary_batch_rows)
                df_batch_leads = pd.concat(all_leads_frames, ignore_index=True) if all_leads_frames else pd.DataFrame()
                df_batch_km = pd.concat(all_km_frames, ignore_index=True) if all_km_frames else pd.DataFrame()

                st.success(
                    f"Batch scan complete! Matched **{len(resolved_items)}/{len(raw_company_names)}** companies in OpenAlex "
                    f"and extracted **{len(df_batch_leads)}** senior R&D lab heads."
                )

                st.markdown("#### 📋 Consolidated Account & Buyer Intelligence Table")
                st.dataframe(
                    df_batch_summary,
                    use_container_width=True,
                    hide_index=True,
                    height=440,
                    column_config={
                        "KM / Library Buyer Search URL": st.column_config.LinkColumn("KM / Library", display_text="Search ↗"),
                        "VP / Director R&D Search URL": st.column_config.LinkColumn("VP / Dir R&D", display_text="Search ↗"),
                        "Procurement / Licensing Search URL": st.column_config.LinkColumn("Procurement", display_text="Search ↗"),
                    },
                )

                batch_xlsx = build_batch_excel_bytes(df_batch_summary, df_batch_leads, df_batch_km)
                today_tag = datetime.now().strftime("%Y%m%d")
                st.download_button(
                    label=f"⬇️ Download Complete Multi-Sheet Excel Workbook ({len(df_batch_summary)} Accounts)",
                    data=batch_xlsx,
                    file_name=f"Corporate_Decision_Makers_Batch_{today_tag}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                )
