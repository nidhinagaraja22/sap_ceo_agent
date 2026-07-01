"""
Builds the full intelligence report once and saves it to JSON.

The slow work (LLM intelligence, FinBERT sentiment, tension scan) runs a single time here
and the result goes to data/processed/report.json. The dashboard just loads that file, so it
opens instantly and never has to wait on the model during a demo.

Re-run this whenever you collect fresh data:
    python -m src.build_report
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.intelligence import build_intelligence
from src.sentiment import score_documents
from src.contradiction import scan_tensions
from src.recommendations import build_recommendations, ceo_briefing
from config.sources import COMPANY

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "processed" / "docs_clean.json"
OUT = ROOT / "data" / "processed" / "report.json"


def company_overview():
    docs = json.loads(DOCS.read_text(encoding="utf-8"))
    by_src = {}
    for d in docs:
        by_src[d["source_type"]] = by_src.get(d["source_type"], 0) + 1
    return {
        "company": COMPANY,
        "industry": "Enterprise Software / Cloud ERP",
        "n_documents": len(docs),
        "n_sources": len(by_src),
        "sources_breakdown": by_src,
        "last_update": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def main():
    print("building intelligence report (this runs the LLM + FinBERT — give it a few min)...")

    print("  [1/6] company overview")
    overview = company_overview()

    print("  [2/6] strategic intelligence (opportunities / risks / trends)")
    intelligence = build_intelligence()

    print("  [3/6] market sentiment (FinBERT)")
    sentiment = score_documents()

    print("  [4/6] strategic tensions (contradiction detector)")
    tensions = scan_tensions()

    print("  [5/6] strategic recommendations (rubric Task 6)")
    recommendations = build_recommendations()

    print("  [6/6] CEO briefing (what happened / why / next)")
    briefing = ceo_briefing(intelligence, sentiment, tensions)

    report = {
        "overview": overview,
        "intelligence": intelligence,
        "sentiment": sentiment,
        "tensions": tensions,
        "recommendations": recommendations,
        "briefing": briefing,
        "generated_at": datetime.now().isoformat(),
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    o, i, s = overview, intelligence, sentiment["summary"]
    print("\n===== REPORT BUILT =====")
    print(f"  company   : {o['company']} ({o['n_documents']} docs, {o['n_sources']} sources)")
    print(f"  opps/risks/trends: {len(i['opportunities'])}/{len(i['risks'])}/{len(i['trends'])}")
    print(f"  sentiment : net {s['net']:+.3f}  (pos {s['pct']['positive']}% / neg {s['pct']['negative']}%)")
    print(f"  tensions  : {len(tensions)}")
    print(f"  recommendations: {len(recommendations)}")
    print(f"  briefing  : {'yes' if briefing else 'no'}")
    print(f"  saved -> {OUT}")


if __name__ == "__main__":
    main()
