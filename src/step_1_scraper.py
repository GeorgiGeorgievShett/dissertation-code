#!/usr/bin/env python3
"""
Scrape Google Play reviews for specific apps (UK banks) with resume, date filtering,
and output to CSV + XLSX. Schema matches your dissertation pipeline.

Fields written:
- reviewId, bank, content, score, at (UTC ISO), replyContent, repliedAt (UTC ISO),
  reviewCreatedVersion, thumbsUpCount
- username handling: dropped by default (to avoid PII in the repo); can be kept or hashed via flags.

Usage examples
--------------
# Scrape all four (from apps.yml) since 2024-01-01, no username, up to 30k per app:
python src2/scraper.py --config config/apps.yml --out_dir data/raw --since 2024-01-01 --max_reviews 30000

# Scrape just Revolut and Wise, newest-first, throttle a bit:
python src2/scraper.py --apps revolutScrape wiseScrape --out_dir data/raw --sleep_ms 150

# Resume and append to existing CSVs:
python src2/scraper.py --config config/apps.yml --out_dir data/raw --append
"""

from __future__ import annotations
import argparse
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from tqdm import tqdm

# pip install google-play-scraper
from google_play_scraper import Sort, reviews, app as gp_app

try:
    import yaml
except Exception:
    yaml = None

# Default app ids (if you don’t use a YAML config)
DEFAULT_APPS = {
    "lloydsScrape": "com.grppl.android.shell.CMBlloydsTSB73",
    "nationwideScrape": "co.uk.Nationwide.Mobile",
    "revolutScrape": "com.revolut.revolut",
    "wiseScrape": "com.transferwise.android",
}

def parse_args():
    ap = argparse.ArgumentParser(description="Scrape Google Play reviews for UK banking apps.")
    ap.add_argument("--config", type=str, default=None, help="YAML config with app ids (config/apps.yml)")
    ap.add_argument("--apps", nargs="*", default=None, help="Subset of app keys to scrape (e.g., revolutScrape wiseScrape)")
    ap.add_argument("--out_dir", type=str, required=True, help="Output folder for CSV/XLSX")
    ap.add_argument("--since", type=str, default=None, help="Only keep reviews on/after this date (YYYY-MM-DD)")
    ap.add_argument("--until", type=str, default=None, help="Only keep reviews on/before this date (YYYY-MM-DD)")
    ap.add_argument("--lang", type=str, default="en_GB", help="Locale (e.g., en_GB)")
    ap.add_argument("--country", type=str, default="gb", help="Country code (e.g., gb)")
    ap.add_argument("--max_reviews", type=int, default=None, help="Max reviews per app (approximate)")
    ap.add_argument("--sleep_ms", type=int, default=120, help="Sleep between page fetches (ms)")
    ap.add_argument("--keep_usernames", action="store_true", help="Keep userName in output (default: drop)")
    ap.add_argument("--hash_usernames", action="store_true", help="Hash userName (SHA256) instead of dropping")
    ap.add_argument("--append", action="store_true", help="Append to existing CSV (skip known reviewIds)")

    # robust sort (no hard choices; we resolve safely at runtime)
    ap.add_argument(
        "--sort",
        default="NEWEST",
        help="Sort order: NEWEST, RATING, or MOST_RELEVANT (HELPFULNESS is an alias for MOST_RELEVANT)"
    )

    # streaming & reliability controls
    ap.add_argument("--checkpoint_every", type=int, default=2000, help="Write to disk every N new reviews")
    ap.add_argument("--max_pages", type=int, default=None, help="Stop after N pages (for testing)")
    ap.add_argument("--max_retries", type=int, default=5, help="Max retries per page on errors")
    ap.add_argument("--backoff_ms", type=int, default=500, help="Initial backoff in ms (doubles each retry)")
    return ap.parse_args()

def load_apps(config_path: Optional[str], subset: Optional[List[str]]) -> Dict[str,str]:
    if config_path:
        if yaml is None:
            raise SystemExit("pyyaml not installed. pip install pyyaml or omit --config.")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        apps = (cfg.get("apps") or {}) if isinstance(cfg, dict) else {}
        if not apps:
            raise SystemExit("No 'apps' mapping found in config.")
    else:
        apps = DEFAULT_APPS

    if subset:
        missing = [k for k in subset if k not in apps]
        if missing:
            raise SystemExit(f"Unknown app keys in --apps: {missing}. Known: {list(apps.keys())}")
        apps = {k: apps[k] for k in subset}
    return apps

def dt_parse_utc(x) -> datetime:
    if isinstance(x, datetime):
        return x.astimezone(timezone.utc)
    # google_play_scraper returns tz-aware datetimes; just ensure UTC
    return pd.to_datetime(x, utc=True).to_pydatetime().astimezone(timezone.utc)

def _resolve_sort(sort_name: str):
    """
    Map CLI string to a google_play_scraper.Sort enum safely.
    Supports: NEWEST, RATING, MOST_RELEVANT. Treat HELPFULNESS as alias for MOST_RELEVANT.
    Falls back to NEWEST if unknown/unavailable.
    """
    name = (sort_name or "NEWEST").upper()
    available = {a for a in dir(Sort) if a.isupper()}  # e.g., {'NEWEST','RATING','MOST_RELEVANT'}
    if name in available:
        return getattr(Sort, name)
    if name == "HELPFULNESS" and "MOST_RELEVANT" in available:
        return getattr(Sort, "MOST_RELEVANT")
    return getattr(Sort, "NEWEST")

def dt_to_iso_utc(x) -> str:
    """
    Convert anything (str/datetime/Timestamp/None) to ISO-8601 UTC string.
    Returns "" if it can't parse.
    """
    if x is None or x == "" or (isinstance(x, float) and pd.isna(x)):
        return ""
    try:
        ts = pd.to_datetime(x, utc=True, errors="coerce")  # makes tz-aware in UTC
        if pd.isna(ts):
            return ""
        return ts.isoformat()
    except Exception:
        return ""


def normalize_frame(rows: List[dict], bank_key: str, keep_usernames: bool, hash_usernames: bool) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["reviewId","bank","content","score","at","replyContent","repliedAt",
                                     "reviewCreatedVersion","thumbsUpCount","userName"])
    df = pd.DataFrame(rows)

    # Standardize columns; some may be missing if Play doesn’t include (handle safely)
    cols = {
        "reviewId": "reviewId",
        "content": "content",
        "score": "score",
        "at": "at",
        "replyContent": "replyContent",
        "repliedAt": "repliedAt",
        "reviewCreatedVersion": "reviewCreatedVersion",
        "thumbsUpCount": "thumbsUpCount"
    }
    out = pd.DataFrame()
    for src, dst in cols.items():
        out[dst] = df[src] if src in df.columns else None

    # Username handling
    if keep_usernames:
        user = df["userName"] if "userName" in df.columns else ""
        if hash_usernames:
            user = user.fillna("").astype(str).apply(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest() if s else "")
        out["userName"] = user
    else:
        out["userName"] = ""  # keep a blank column for positional compatibility if you like

    # Bank label
    out["bank"] = bank_key

    # Timestamps to UTC ISO8601
    for c in ["at","repliedAt"]:
        if c in out.columns:
            out[c] = out[c].apply(dt_to_iso_utc)

    return out[["reviewId","bank","userName","content","score","at","replyContent","repliedAt","reviewCreatedVersion","thumbsUpCount"]]

def date_filter(df: pd.DataFrame, since: Optional[str], until: Optional[str]) -> pd.DataFrame:
    if not since and not until:
        return df
    tmp = df.copy()
    tmp["_at"] = pd.to_datetime(tmp["at"], errors="coerce", utc=True)
    if since:
        tmp = tmp[tmp["_at"] >= pd.Timestamp(since, tz="UTC")]
    if until:
        # include reviews on that date
        tmp = tmp[tmp["_at"] <= (pd.Timestamp(until, tz="UTC") + pd.Timedelta(days=1))]
    tmp = tmp.drop(columns=["_at"])
    return tmp

def read_existing(out_csv: Path) -> pd.DataFrame:
    if out_csv.exists():
        try:
            return pd.read_csv(out_csv)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()

def fetch_reviews_streaming(app_id: str,
                            bank_key: str,
                            lang: str,
                            country: str,
                            out_csv: Path,
                            out_xlsx: Path,
                            keep_usernames: bool,
                            hash_usernames: bool,
                            since: Optional[str],
                            until: Optional[str],
                            sleep_ms: int,
                            sort: str,
                            max_reviews: Optional[int],
                            append: bool,
                            checkpoint_every: int = 2000,
                            max_pages: Optional[int] = None,
                            max_retries: int = 5,
                            backoff_ms: int = 500) -> int:
    """
    Streams pages of reviews, writes incremental checkpoints to CSV/XLSX, and resumes if --append is on.
    Returns total rows written (approx; if --append, this is unique seen count).
    """
    order = _resolve_sort(sort)

    # Pre-compute date cutoffs for fast page-level filtering
    since_ts = pd.Timestamp(since, tz="UTC") if since else None
    until_ts = (pd.Timestamp(until, tz="UTC") + pd.Timedelta(days=1)) if until else None

    # resume set
    existing = read_existing(out_csv) if append else pd.DataFrame()
    seen = set(existing["reviewId"].astype(str)) if not existing.empty and "reviewId" in existing.columns else set()

    total_written = 0
    buffer: List[dict] = []
    token = None
    page = 0
    prev_token = None
    same_token_hits = 0
    zero_new_pages = 0

    pbar = tqdm(total=max_reviews or 0, disable=(max_reviews is None), desc=f"fetch {app_id}")

    def flush_buffer():
        nonlocal buffer, total_written, seen
        if not buffer:
            return
        df = normalize_frame(buffer, bank_key, keep_usernames, hash_usernames)
        buffer.clear()

        # de-dup vs seen (resume-safe)
        if seen:
            df = df[~df["reviewId"].astype(str).isin(seen)]
        if df.empty:
            return

        # append to disk (preserve existing if --append)
        if append and out_csv.exists():
            df_out = pd.concat([read_existing(out_csv), df], ignore_index=True)
        else:
            df_out = df
        df_out.to_csv(out_csv, index=False, encoding="utf-8")

        # best-effort xlsx
        try:
            with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
                df_out.to_excel(xw, index=False, sheet_name="reviews")
        except Exception as e:
            print(f"[warn] XLSX write failed ({e}) — CSV is written.")

        # update seen + counters
        new_ids = df["reviewId"].astype(str).tolist()
        added = len(new_ids)
        seen.update(new_ids)
        total_written += added            

        # update bar
        if max_reviews:
            pbar.n = min(total_written, max_reviews)
            pbar.refresh()

    while True:
        if max_reviews and total_written >= max_reviews:
            print("[info] reached max_reviews; stopping.")
            break
        if max_pages and page >= max_pages:
            print("[info] reached max_pages; stopping.")
            break

        # network call with retry/backoff
        retries = 0
        while True:
            try:
                batch, token = reviews(
                    app_id,
                    lang=lang,
                    country=country,
                    sort=order,
                    count=200,
                    continuation_token=token,
                )
                break
            except Exception as e:
                retries += 1
                if retries > max_retries:
                    print(f"[error] Max retries exceeded on page {page}: {e}")
                    flush_buffer()
                    pbar.close()
                    return total_written
                sleep_for = (backoff_ms * (2 ** (retries - 1))) / 1000.0
                print(f"[warn] fetch page {page} failed ({e}); retry {retries}/{max_retries} in {sleep_for:.1f}s")
                time.sleep(sleep_for)

        if since_ts is not None or until_ts is not None:
            ts = pd.to_datetime([r.get("at") for r in batch], utc=True, errors="coerce")
            keep = pd.Series(True, index=range(len(batch)))
            if since_ts is not None:
                keep &= (ts >= since_ts)
            if until_ts is not None:
                keep &= (ts <= until_ts)
            kept = [r for r, m in zip(batch, keep) if bool(m)]

            # If sorted NEWEST and nothing in this page meets --since,
            # all later pages will be even older → stop early.
            if not kept and (order == getattr(Sort, "NEWEST")) and (since_ts is not None):
                print("[info] hit --since cutoff under NEWEST; stopping.")
                break

            batch = kept

        # De-dup already-seen (resume)
        if seen:
            batch = [r for r in batch if str(r.get("reviewId","")) not in seen]

        # If nothing left in this page after date filter + de-dup, consider early-stop
        if not batch:
            zero_new_pages += 1
            print(f"[page {page+1}] 0 new (after de-dup); consecutive_zero_pages={zero_new_pages} | seen={len(seen)}")
            if append and order == getattr(Sort, "NEWEST") and zero_new_pages >= 3:
                print("[info] no new reviews across 3 consecutive pages under NEWEST; assuming up-to-date; stopping.")
                break
            if not token:
                print("[info] empty batch; stopping.")
                break
            if sleep_ms and sleep_ms > 0:
                time.sleep(sleep_ms / 1000.0)
            continue
        else:
            zero_new_pages = 0

        # (keep these lines as they were)
        buffer.extend(batch)
        page += 1
        print(f"[page {page}] got {len(batch)} new; buffer={len(buffer)} total_written≈{total_written}")

        # checkpoint to disk periodically
        if len(buffer) >= checkpoint_every:
            flush_buffer()

        # token guard (avoid loops on identical tokens)
        if token == prev_token:
            same_token_hits += 1
            if same_token_hits >= 2:
                print("[warn] same continuation token repeated; stopping to avoid loop.")
                break
        else:
            same_token_hits = 0
            prev_token = token

        if not token:
            print("[info] no continuation token; stopping.")
            break

        # gentle rate limit
        if sleep_ms and sleep_ms > 0:
            time.sleep(sleep_ms / 1000.0)

    # final flush
    flush_buffer()
    pbar.close()
    return total_written

def main():
    args = parse_args()

    apps = load_apps(args.config, args.apps)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    cfg_lang = args.lang
    cfg_country = args.country

    for bank_key, pkg in apps.items():
        print(f"\n=== {bank_key} | {pkg} ===")

        # Optional: app metadata (nice for logs / provenance)
        try:
            meta = gp_app(pkg, lang=cfg_lang, country=cfg_country)
            print(f"App: {meta.get('title')} | Installs: {meta.get('installs')} | Score: {meta.get('score')}")
        except Exception as e:
            print(f"[warn] could not fetch app meta: {e}")

        out_csv = out_dir / f"{bank_key}.csv"
        out_xlsx = out_dir / f"{bank_key}.xlsx"

        written = fetch_reviews_streaming(
            app_id=pkg,
            bank_key=bank_key,
            lang=cfg_lang,
            country=cfg_country,
            out_csv=out_csv,
            out_xlsx=out_xlsx,
            keep_usernames=args.keep_usernames,
            hash_usernames=args.hash_usernames,
            since=args.since,
            until=args.until,
            sleep_ms=args.sleep_ms,
            sort=args.sort,
            max_reviews=args.max_reviews,
            append=args.append,
            checkpoint_every=args.checkpoint_every,
            max_pages=args.max_pages,
            max_retries=args.max_retries,
            backoff_ms=args.backoff_ms,
        )
        print(f"Wrote ~{written:,} rows → {out_csv}")
        if out_xlsx.exists():
            print(f"Wrote {out_xlsx}")

if __name__ == "__main__":
    main()

"""
Running example:
.\venv\Scripts\python.exe src\step_1_scraper.py `    
>>   --config config\apps.yml `
>>   --out_dir data\raw `
>>   --since 2024-01-01 `                                  
>>   --sleep_ms 150 `
>>   --max_reviews 20000 `
>>   --sort NEWEST `
>>   --append
"""