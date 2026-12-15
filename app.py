import io
import os
import re
import time
from datetime import datetime
from urllib.parse import quote_plus
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pandas as pd
import streamlit as st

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
# OPENALEX API & PARSING HELPERS
# -----------------------------------------------------------------------------
def get_api_key() -> str:
    key = ""
    try:
        key = st.secrets.get("OPENALEX_API_KEY", "")
    except Exception:
        key = os.environ.get("OPENALEX_API_KEY", "")
    return st.session_state.get("user_api_key", key).strip()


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

    return {
        "km_url": f"https://www.google.com/search?q={quote_plus(km_query)}",
        "rd_url": f"https://www.google.com/search?q={quote_plus(rd_query)}",
        "proc_url": f"https://www.google.com/search?q={quote_plus(proc_query)}",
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

            # Flag Knowledge Management / Corporate Library / IP / Medical Affairs staff
            if any(kw in raw_lower for kw in KM_DIVISION_KEYWORDS) and a_name:
                em_found = clean_extracted_email(raw_joined)
                clean_unit = EMAIL_REGEX.sub("", raw_joined).strip(" ,;-")[:140]
                sig = f"{a_name}|{clean_unit}"
                if not any(c["_sig"] == sig for c in km_contacts):
                    li_km_query = f"site:linkedin.com/in {a_name} {company_name}"
                    km_contacts.append(
                        {
                            "_sig": sig,
                            "Contact Name": a_name,
                            "Corporate Email": em_found,
                            "Department / Unit Signal": clean_unit,
                            "Latest Paper Year": pub_year,
                            "LinkedIn Search": f"https://www.google.com/search?q={quote_plus(li_km_query)}",
                            "OpenAlex Profile": f"https://openalex.org/{a_id}" if a_id else "",
                        }
                    )

            # Collect senior R&D budget influencers (corresponding or last authors)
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


def resolve_uploaded_company_name(raw_name: str, df_in_corps: pd.DataFrame, api_key_str: str = "") -> dict | None:
    """
    Match a user-uploaded company name first against cached Indian corporates in OpenAlex,
    and fall back to OpenAlex's live /institutions search endpoint.
    """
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

    # Live OpenAlex search fallback (prioritizing Indian companies)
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
            df_all_leads.to_excel(writer, sheet_name="RD_Lab_Heads_Influencers", index=False)
        if not df_all_km.empty:
            df_all_km.to_excel(writer, sheet_name="KM_Library_IP_Contacts", index=False)
    return output.getvalue()


# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Prospecting Settings")
    current_api_key = get_api_key()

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

    with st.expander("🔑 Optional: OpenAlex API Key"):
        st.text_input(
            "API Key (press Enter, then Refresh)",
            type="password",
            key="user_api_key",
        )


# -----------------------------------------------------------------------------
# MAIN HEADER & WORKFLOW TABS
# -----------------------------------------------------------------------------
st.markdown(
    '<div class="main-header">🎯 Corporate Decision-Maker & R&D Budget Influencer Finder</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Identify senior R&D lab heads, internal business units, Knowledge Management contacts & buyer search routes across Indian corporates</div>',
    unsafe_allow_html=True,
)

tab_single, tab_batch = st.tabs(
    [
        "🔍 Single Corporate Account Deep-Dive",
        "📤 Batch Target Account Upload (CSV / Excel)",
    ]
)

# =============================================================================
# TAB 1: SINGLE CORPORATE ACCOUNT DEEP-DIVE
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
            b1, b2, b3 = st.columns(3)
            with b1:
                st.link_button(
                    "📚 Knowledge Management / Corporate Library Leads ↗",
                    url=xlinks["km_url"],
                    use_container_width=True,
                    type="primary",
                )
            with b2:
                st.link_button(
                    "🔬 VP / Director of R&D & Innovation Heads ↗",
                    url=xlinks["rd_url"],
                    use_container_width=True,
                )
            with b3:
                st.link_button(
                    "💳 Procurement / Content Licensing & Vendor Leads ↗",
                    url=xlinks["proc_url"],
                    use_container_width=True,
                )

            if dm_result["divisions"]:
                st.markdown("#### 🏢 Internal R&D Divisions & Business Units Detected in Papers")
                pills_html = "".join(
                    [f'<span class="division-pill">{div}</span>' for div in dm_result["divisions"]]
                )
                st.markdown(pills_html, unsafe_allow_html=True)

            df_km_single = dm_result["df_km_contacts"]
            if not df_km_single.empty:
                st.markdown(f"#### 📚 Knowledge Management / Library / IP / Medical Affairs Contacts ({co_name})")
                st.dataframe(
                    df_km_single,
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
                    df_inf_single,
                    use_container_width=True,
                    hide_index=True,
                    height=420,
                    column_config={
                        "LinkedIn Search": st.column_config.LinkColumn("LinkedIn", display_text="Find on LinkedIn ↗"),
                        "OpenAlex Profile": st.column_config.LinkColumn("OpenAlex", display_text="View Profile ↗"),
                    },
                )

                # Single-company multi-sheet Excel download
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
                    type="primary",
                )
            else:
                st.info("No senior corresponding or last-author leads indexed in recent publications for this company.")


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