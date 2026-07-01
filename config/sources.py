"""
All the data-source settings live here: the company, the search queries, the RSS feeds,
and the Wikipedia pages. To point the project at something else, change it here and leave
the collection code alone.
"""

COMPANY = "SAP"

# --- Source 1: DuckDuckGo search queries (live news + market intel) ---
# Each query runs separately; results merged + deduped later.
DDG_QUERIES = [
    "SAP latest news",
    "SAP cloud ERP strategy 2026",
    "SAP AI Joule announcement",
    "SAP quarterly earnings results",
    "SAP acquisition partnership",
    "SAP competitors Oracle Salesforce Workday",
    "SAP RISE with SAP cloud migration",
    "SAP layoffs restructuring",
    "SAP S/4HANA adoption",
    "SAP stock analyst rating",
]
DDG_MAX_PER_QUERY = 12   # 10 queries x 12 = up to 120 raw hits

# --- Source 2: RSS feeds (structured, reliable, high volume) ---
RSS_FEEDS = [
    # SAP official newsroom
    "https://news.sap.com/feed/",
    "https://feeds.feedburner.com/TechCrunch/",                     # tech news
    # SAP finance headlines
    "https://finance.yahoo.com/rss/headline?s=SAP",
]
RSS_KEYWORD_FILTER = ["sap", "erp", "cloud",
                      "enterprise", "s/4hana", "joule", "ai"]

# --- Source 3: Wikipedia (one-time background context seed) ---
WIKI_PAGES = [
    "SAP SE",
    "SAP S/4HANA",
    "Enterprise resource planning",
    "Cloud computing",
    "Oracle Corporation",
    "Salesforce",
]

# Sources and Documents collected

MIN_DOCUMENTS = 100
MIN_SOURCES = 3
