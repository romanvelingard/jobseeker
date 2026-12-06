import sys
import os
import json
import re
import smtplib
import time
import argparse
import glob
from datetime import datetime, timezone, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import concurrent.futures
import requests
import yaml
import pandas as pd
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from jobspy import scrape_jobs
from google import genai
from google.genai import types


from scorer import score_jobs, extract_skills_summary

# Ensure UTF-8 output encoding for Windows stdout/stderr to support multi-language characters
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Load environment variables from .env file if available
load_dotenv()

# ==========================================
# 1. LOAD CONFIGURATION FILES & HISTORY
# ==========================================
SEEN_JOBS_FILE = "seen_jobs.json"
QUOTA_EXHAUSTED_FLAG = [False]

def load_seen_jobs(profile_key: str, ignore_days: int = 7) -> tuple[set, dict, dict]:
    """
    Loads historical seen job URLs for a specific profile_key and prunes entries older than ignore_days.
    Supports backward compatibility: automatically migrates legacy flat dict format to profile-keyed dict format.
    Returns (active_urls_set_for_profile, pruned_profile_map, full_seen_json_data).
    """
    full_data = {}
    if os.path.exists(SEEN_JOBS_FILE):
        try:
            with open(SEEN_JOBS_FILE, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
                if isinstance(raw_data, dict):
                    # Check if legacy flat dict format where values are ISO timestamp strings
                    is_legacy_flat = any(isinstance(v, str) for v in raw_data.values())
                    if is_legacy_flat:
                        # Migrate flat dictionary to profile-keyed dict format under "procurement"
                        procurement_dict = {}
                        for k, v in raw_data.items():
                            if isinstance(v, str):
                                procurement_dict[k] = v
                            elif isinstance(v, dict):
                                full_data[k] = v
                        if procurement_dict:
                            full_data["procurement"] = procurement_dict
                    else:
                        full_data = raw_data
                elif isinstance(raw_data, list):
                    # Legacy list format migration
                    now_str = datetime.now(timezone.utc).isoformat()
                    full_data = {"procurement": {url: now_str for url in raw_data}}
        except Exception as e:
            print(f"[!] Error loading {SEEN_JOBS_FILE}: {e}", flush=True)

    profile_map = full_data.get(profile_key, {})
    if not isinstance(profile_map, dict):
        profile_map = {}

    cutoff = datetime.now(timezone.utc) - timedelta(days=ignore_days) if ignore_days > 0 else None
    active_urls = set()
    pruned_profile_map = {}

    for url, ts_str in profile_map.items():
        try:
            ts = datetime.fromisoformat(ts_str)
            if cutoff is None or ts >= cutoff:
                active_urls.add(url)
                pruned_profile_map[url] = ts_str
        except Exception:
            active_urls.add(url)
            pruned_profile_map[url] = ts_str

    full_data[profile_key] = pruned_profile_map
    return active_urls, pruned_profile_map, full_data


def save_seen_jobs(full_data: dict):
    """Saves profile-keyed timestamped seen job URLs to seen_jobs.json."""
    try:
        with open(SEEN_JOBS_FILE, "w", encoding="utf-8") as f:
            json.dump(full_data, f, indent=2, sort_keys=True)
        total_urls = sum(len(v) for v in full_data.values() if isinstance(v, dict))
        print(f"[+] Saved {total_urls} historical job URLs across {len(full_data)} profile(s) to {SEEN_JOBS_FILE}", flush=True)
    except Exception as e:
        print(f"[!] Error saving {SEEN_JOBS_FILE}: {e}", flush=True)


def load_yaml_file(filepath: str, default_dict: dict) -> dict:
    """Helper to load a YAML file with a fallback dictionary."""
    data = default_dict.copy()
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    data.update(loaded)
            print(f"[+] Loaded configuration from {filepath}", flush=True)
        except Exception as e:
            print(f"[!] Error reading {filepath}: {e}", flush=True)
    else:
        print(f"[!] Warning: Configuration file {filepath} not found. Using defaults.", flush=True)
    return data


def fetch_fresh_proxies(max_verified: int = 5, validate: bool = True) -> list[str]:
    """
    Fetches fresh elite/anonymous free proxies from ProxyScrape and validates them directly
    against LinkedIn's job endpoint. Returns only verified working proxy URLs formatted as 'http://ip:port'.
    """
    api_url = (
        "https://api.proxyscrape.com/v4/free-proxy-list/get?"
        "request=display_proxies&proxy_format=ipport&format=text"
        "&protocol=http&anonymity=elite"
    )
    print("[*] Requesting fresh proxy pool from ProxyScrape...", flush=True)
    try:
        resp = requests.get(api_url, timeout=8)
        if resp.status_code != 200:
            print(f"[!] ProxyScrape returned status code {resp.status_code}", flush=True)
            return []
        raw_list = [p.strip() for p in resp.text.strip().splitlines() if p.strip()]
        print(f"[+] Fetched {len(raw_list)} candidate proxies from ProxyScrape.", flush=True)
    except Exception as e:
        print(f"[!] Error fetching proxies from ProxyScrape: {e}", flush=True)
        return []

    if not raw_list:
        return []

    if not validate:
        return [f"http://{p}" for p in raw_list[:max_verified]]

    print(f"[*] Validating candidate proxies against LinkedIn (target: {max_verified} responsive endpoints)...", flush=True)

    def check_proxy(p: str) -> str | None:
        url = f"http://{p}"
        try:
            # Test proxy directly against LinkedIn's public endpoint
            test_url = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search?keywords=buyer&location=Europe&start=0"
            r = requests.get(test_url, proxies={"http": url, "https": url}, timeout=3.5)
            if r.status_code == 200 and len(r.text) > 300:
                return url
        except Exception:
            pass
        return None

    verified = []
    # Test top candidates concurrently
    with concurrent.futures.ThreadPoolExecutor(max_workers=30) as executor:
        futures = [executor.submit(check_proxy, p) for p in raw_list[:60]]
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            if res:
                verified.append(res)
                if len(verified) >= max_verified:
                    break

    if verified:
        print(f"[+] Verified {len(verified)} live proxies responding 200 OK from LinkedIn.", flush=True)
    else:
        print("[!] No candidate public proxies passed live LinkedIn verification. Operating via direct connection.", flush=True)

    return verified


def update_settings_yaml_proxies(filepath: str, new_proxies: list[str]):
    """Updates the scraper.proxies list in settings.yaml while preserving all comments and structure."""
    if not os.path.exists(filepath) or not new_proxies:
        return
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            lines = f.readlines()

        new_lines = []
        in_proxies_block = False

        for line in lines:
            stripped = line.strip()
            if line.startswith("  proxies:"):
                new_lines.append("  proxies:\n")
                for p in new_proxies:
                    new_lines.append(f'    - "{p}"\n')
                in_proxies_block = True
            elif in_proxies_block:
                if stripped.startswith("-") or stripped == "[]":
                    continue  # skip old proxy items
                elif stripped == "" or not line.startswith("    "):
                    in_proxies_block = False
                    new_lines.append(line)
                else:
                    new_lines.append(line)
            else:
                new_lines.append(line)

        with open(filepath, "w", encoding="utf-8") as f:
            f.writelines(new_lines)
        print(f"[+] Updated {len(new_proxies)} fresh proxies in {filepath}", flush=True)
    except Exception as e:
        print(f"[!] Note: Could not update {filepath} with fresh proxies: {e}", flush=True)


def extract_linkedin_job_id(url: str) -> str | None:
    """Extracts numeric LinkedIn job ID from various URL formats."""
    if not url:
        return None
    m = re.search(r'/jobs/view/(\d+)', url)
    if m:
        return m.group(1)
    m = re.search(r'currentJobId=(\d+)', url)
    if m:
        return m.group(1)
    m = re.search(r'\b(\d{9,11})\b', url)
    if m:
        return m.group(1)
    return None


def fetch_linkedin_description(url: str, proxies: list[str] = None, timeout: int = 6) -> str:
    """
    Fetches full job description on-demand for a single LinkedIn job posting.
    Uses browser headers and queries the lightweight guest job posting API.
    Rotates through available proxies if direct request encounters 429 rate limiting.
    """
    job_id = extract_linkedin_job_id(url)
    if not job_id:
        return ""

    headers = {
        "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "accept-language": "en-US,en;q=0.9",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    }
    endpoints = [
        f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}",
        f"https://www.linkedin.com/jobs/view/{job_id}"
    ]

    # 1. Try direct connection
    for ep in endpoints:
        try:
            resp = requests.get(ep, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                markup = soup.find("div", class_="show-more-less-html__markup")
                if not markup:
                    markup = soup.find("section", class_="description") or soup.find("div", class_="description__text")
                if markup:
                    text = markup.get_text(separator=" ", strip=True)
                    text = re.sub(r"\s+", " ", text).strip()
                    if len(text) > 20:
                        return text
            elif resp.status_code == 429:
                break
        except Exception:
            continue

    # 2. If direct hit 429 or timed out, try via configured/fresh proxies
    if proxies:
        for p in proxies:
            p_clean = str(p).strip()
            if not p_clean:
                continue
            if not p_clean.startswith("http"):
                p_clean = f"http://{p_clean}"
            proxy_dict = {"http": p_clean, "https": p_clean}
            for ep in endpoints:
                try:
                    resp = requests.get(ep, headers=headers, proxies=proxy_dict, timeout=timeout)
                    if resp.status_code == 200:
                        soup = BeautifulSoup(resp.text, "html.parser")
                        markup = soup.find("div", class_="show-more-less-html__markup")
                        if not markup:
                            markup = soup.find("section", class_="description") or soup.find("div", class_="description__text")
                        if markup:
                            text = markup.get_text(separator=" ", strip=True)
                            text = re.sub(r"\s+", " ", text).strip()
                            if len(text) > 20:
                                return text
                except Exception:
                    continue

    return ""


def load_profile_and_settings(profile_filepath: str, settings_filepath: str = "settings.yaml", cli_email_to: str = None) -> tuple[dict, dict]:

    """
    Loads application settings and job definition search profile.
    Merges profile-specific parameters such as recipient email(s), email subject prefix, and HTML report output filename.
    """
    default_settings = {
        "scraper": {
            "sites": ["linkedin", "glassdoor", "indeed", "zip_recruiter"],
            "hours_old": 24,
            "results_wanted": 20,
            "delay_seconds": 3.0,
            "profile_delay_seconds": 120,
            "fetch_description": True,
            "auto_refresh_proxies": False,
            "proxies": []
        },
        "email": {"smtp_server": "smtp.gmail.com", "smtp_port": 587, "use_tls": True, "email_to": "", "email_from": ""},
        "llm": {"model": "gemini-3.8-flash", "enabled": True},
        "reports": {"save_local_html": True, "local_filename": "jobs_report.html"},
        "history": {"ignore_days": 7}
    }
    app_settings = load_yaml_file(settings_filepath, default_settings)

    # Check if auto proxy refresh is requested (via settings.yaml or REFRESH_PROXIES env var)
    scraper_cfg = app_settings.get("scraper", {})
    auto_refresh = scraper_cfg.get("auto_refresh_proxies", False) or os.getenv("REFRESH_PROXIES", "false").lower() in ("true", "1", "yes")
    if auto_refresh:
        max_auto = int(scraper_cfg.get("max_auto_proxies", 5))
        fresh = fetch_fresh_proxies(max_verified=max_auto, validate=True)
        if fresh:
            scraper_cfg["proxies"] = fresh
            app_settings["scraper"] = scraper_cfg
            update_settings_yaml_proxies(settings_filepath, fresh)
        else:
            scraper_cfg["proxies"] = []
            app_settings["scraper"] = scraper_cfg

    default_job_config = {
        "name": "",
        "jobs": [],
        "locations": [],
        "keywords": [],
        "industries": [],
        "exclude": []
    }
    job_config = load_yaml_file(profile_filepath, default_job_config)

    # Recipient email resolution hierarchy:
    # 1. CLI explicit argument (--email-to)
    # 2. Search profile YAML file (email_to / recipients / email.email_to)
    # 3. Environment variable EMAIL_TO
    # 4. settings.yaml email.email_to
    profile_email_to = (
        job_config.get("email_to")
        or job_config.get("recipients")
        or (job_config.get("email", {}).get("email_to") if isinstance(job_config.get("email"), dict) else None)
    )

    resolved_email_to = None
    if cli_email_to:
        resolved_email_to = cli_email_to
    elif profile_email_to:
        resolved_email_to = profile_email_to
    elif os.getenv("EMAIL_TO"):
        resolved_email_to = os.getenv("EMAIL_TO")
    else:
        resolved_email_to = app_settings.get("email", {}).get("email_to", "")

    email_cfg = app_settings.get("email", {}).copy()
    email_cfg["email_to"] = resolved_email_to
    app_settings["email"] = email_cfg

    # Resolve local HTML report filename
    profile_filename = (
        job_config.get("local_filename")
        or (job_config.get("reports", {}).get("local_filename") if isinstance(job_config.get("reports"), dict) else None)
    )
    if not profile_filename:
        base_name = os.path.splitext(os.path.basename(profile_filepath))[0]
        profile_filename = f"jobs_report_{base_name}.html"

    reports_cfg = app_settings.get("reports", {}).copy()
    reports_cfg["local_filename"] = profile_filename
    app_settings["reports"] = reports_cfg

    return job_config, app_settings


def parse_job_entries(job_config: dict) -> list[dict]:
    """
    Parses jobs from job_config, supporting flat lists, structured lists, and jobs_by_location dictionary.
    Returns a list of dicts: [{'title': str, 'locations': list[str] | None}]
    """
    entries = []
    
    # 1. Parse 'jobs_by_location' section if present
    jobs_by_loc = job_config.get("jobs_by_location")
    if isinstance(jobs_by_loc, dict):
        for loc_key, title_list in jobs_by_loc.items():
            if isinstance(title_list, list):
                for t in title_list:
                    if loc_key.lower() in ("global", "all"):
                        entries.append({"title": str(t), "locations": None})
                    else:
                        entries.append({"title": str(t), "locations": [loc_key]})

    # 2. Parse standard 'jobs' list
    raw_jobs = job_config.get("jobs")
    if isinstance(raw_jobs, list):
        for item in raw_jobs:
            if isinstance(item, dict):
                t = item.get("title")
                locs = item.get("locations")
                if t:
                    entries.append({"title": str(t), "locations": locs if isinstance(locs, list) else None})
            elif isinstance(item, str):
                entries.append({"title": item, "locations": None})

    return entries


def resolve_target_locations(entry: dict, global_locations: list[str]) -> list[str]:
    """
    Resolves exact target locations for a job entry based on explicit setting or language script detection.
    """
    explicit_locs = entry.get("locations")
    if explicit_locs and isinstance(explicit_locs, list):
        target = explicit_locs
    else:
        title = entry.get("title", "").strip()
        # 1. Hebrew script detection -> Israel
        if re.search(r'[\u0590-\u05FF]', title):
            target = ["Israel"]
        # 2. Ukrainian / Cyrillic script detection -> Ukraine
        elif re.search(r'[\u0400-\u04FF]', title):
            target = ["Ukraine"]
        # 3. Polish script detection (diacritics or Polish-specific keywords) -> Poland
        elif (re.search(r'[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]', title) or 
              re.search(r'\b(ds\.|kierownik|kupiec|zakupów|zaopatrzenia|dostawców|sprzedaży|inżynier)\b', title, re.IGNORECASE)):
            target = ["Poland"]
        else:
            target = global_locations

    if global_locations:
        global_lower = [g.lower() for g in global_locations]
        matched = [l for l in target if l.lower() in global_lower]
        return matched
    return target


def send_telegram_message(bot_token: str, chat_id: str, message: str):
    """Sends notification message to your Telegram channel/DM."""
    if not bot_token or not chat_id:
        print("[Telegram] Missing token or chat ID. Skipping alert.", flush=True)
        return
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": False
    }
    try:
        requests.post(url, json=payload, timeout=15)
        print("[Telegram] Alert sent successfully.", flush=True)
    except Exception as e:
        print(f"[Telegram] Error sending message: {e}", flush=True)


def build_html_report(matched_jobs: list, job_config: dict = None) -> str:
    """Generates an HTML report containing a responsive table tailored to the active profile."""
    table_rows = []
    for job in matched_jobs:
        job_id = job.get("id", "")
        title = job.get("title", "N/A")
        company = job.get("company", "N/A")
        location = job.get("location", "N/A")
        country = job.get("country", "N/A")
        site = str(job.get("site", "")).strip().capitalize()
        desc = job.get("short_description", "")
        url = job.get("url", "#")
        
        site_badge = f'<span style="display: inline-block; background-color: #eff6ff; color: #1d4ed8; font-size: 11px; font-weight: 600; padding: 2px 6px; border-radius: 4px; margin-left: 6px; border: 1px solid #bfdbfe;">{site}</span>' if site else ''
        link_html = f'<a href="{url}" target="_blank" style="color: #2563eb; text-decoration: none; font-weight: bold; display: inline-block;">View Job</a>' if url and url != "#" else 'N/A'
        
        row_html = f"""
        <tr style="border-bottom: 1px solid #e5e7eb;">
            <td style="padding: 10px; text-align: center; font-weight: bold; color: #4b5563; word-break: break-word;">{job_id}</td>
            <td style="padding: 10px; font-weight: 600; color: #111827; word-break: break-word;">{title} {site_badge}</td>
            <td style="padding: 10px; color: #374151; word-break: break-word;">{company}</td>
            <td style="padding: 10px; color: #6b7280; font-size: 13px; word-break: break-word;">{location}</td>
            <td style="padding: 10px; color: #4b5563; font-size: 13px; font-weight: 500; word-break: break-word;">{country}</td>
            <td style="padding: 10px; color: #4b5563; font-size: 13px; word-break: break-word; line-height: 1.4;">{desc}</td>
            <td style="padding: 10px; text-align: center; word-break: break-word;">{link_html}</td>
        </tr>
        """
        table_rows.append(row_html)
        
    rows_content = "\n".join(table_rows) if table_rows else """
    <tr>
        <td colspan="7" style="padding: 20px; text-align: center; color: #6b7280;">No matching job vacancies found for today.</td>
    </tr>
    """

    jobs_list = []
    locations_list = []
    profile_name = ""
    if job_config:
        profile_name = job_config.get("name", "")
        raw_jobs = job_config.get("jobs", []) or []
        for item in raw_jobs:
            jt = item.get("title") if isinstance(item, dict) else str(item)
            if jt:
                jobs_list.append(jt)
        locations_list = job_config.get("locations", []) or []

    jobs_str = ", ".join(jobs_list[:5]) + (f" (+{len(jobs_list)-5} more)" if len(jobs_list) > 5 else "") if jobs_list else "All Configured Roles"
    locations_str = ", ".join(locations_list) if locations_list else "All Active Locations"

    header_title = f"🎯 Daily Job Vacancies Report"
    if profile_name:
        header_title += f" — {profile_name}"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{header_title}</title>
    </head>
    <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background-color: #f9fafb; margin: 0; padding: 10px;">
        <div style="width: 100%; max-width: 1000px; margin: 0 auto; background: #ffffff; border-radius: 8px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); border: 1px solid #e5e7eb; box-sizing: border-box;">
            <div style="background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%); color: #ffffff; padding: 20px; text-align: center; border-top-left-radius: 8px; border-top-right-radius: 8px;">
                <h1 style="margin: 0; font-size: 20px; font-weight: 700;">{header_title}</h1>
                <p style="margin: 6px 0 0 0; font-size: 13px; opacity: 0.9;">Found {len(matched_jobs)} matching positions for <strong>{jobs_str}</strong> in <strong>{locations_str}</strong></p>
            </div>
            
            <div style="padding: 10px; overflow-x: auto; width: 100%; box-sizing: border-box;">
                <table style="width: 100%; table-layout: fixed; border-collapse: collapse; text-align: left; font-size: 13px;">
                    <thead>
                        <tr style="background-color: #f3f4f6; color: #374151; font-weight: 600; text-transform: uppercase; font-size: 11px; letter-spacing: 0.05em;">
                            <th style="padding: 10px; border-bottom: 2px solid #e5e7eb; width: 5%; text-align: center;">ID</th>
                            <th style="padding: 10px; border-bottom: 2px solid #e5e7eb; width: 20%;">Position Name</th>
                            <th style="padding: 10px; border-bottom: 2px solid #e5e7eb; width: 14%;">Company</th>
                            <th style="padding: 10px; border-bottom: 2px solid #e5e7eb; width: 13%;">Location</th>
                            <th style="padding: 10px; border-bottom: 2px solid #e5e7eb; width: 8%;">Country</th>
                            <th style="padding: 10px; border-bottom: 2px solid #e5e7eb; width: 32%;">Skills & Summary</th>
                            <th style="padding: 10px; border-bottom: 2px solid #e5e7eb; width: 8%; text-align: center;">Link</th>
                        </tr>
                    </thead>
                    <tbody>
                        {rows_content}
                    </tbody>
                </table>
            </div>
            
            <div style="background-color: #f9fafb; padding: 12px; border-top: 1px solid #e5e7eb; text-align: center; font-size: 12px; color: #9ca3af; border-bottom-left-radius: 8px; border-bottom-right-radius: 8px;">
                Automated Job Finder • Running Daily
            </div>
        </div>
    </body>
    </html>
    """
    return html


def send_email_report(subject: str, html_body: str, app_settings: dict) -> bool:
    """Sends HTML email report via SMTP using settings & env variable overrides."""
    EMAIL_CFG = app_settings.get("email", {}) if app_settings else {}
    smtp_server = os.getenv("SMTP_SERVER") or EMAIL_CFG.get("smtp_server", "smtp.gmail.com")
    
    smtp_port_raw = os.getenv("SMTP_PORT")
    if smtp_port_raw and str(smtp_port_raw).strip().isdigit():
        smtp_port = int(str(smtp_port_raw).strip())
    else:
        smtp_port = int(EMAIL_CFG.get("smtp_port", 587))

    smtp_username = os.getenv("SMTP_USERNAME")
    smtp_password = os.getenv("SMTP_PASSWORD")
    raw_email_to = EMAIL_CFG.get("email_to", "") or os.getenv("EMAIL_TO", "")
    email_from = os.getenv("EMAIL_FROM") or EMAIL_CFG.get("email_from", smtp_username)
    use_tls_val = os.getenv("SMTP_USE_TLS") or str(EMAIL_CFG.get("use_tls", True))
    use_tls = str(use_tls_val).lower() in ("true", "1", "yes")

    if isinstance(raw_email_to, list):
        recipients = [str(addr).strip() for addr in raw_email_to if str(addr).strip()]
    elif isinstance(raw_email_to, str):
        recipients = [addr.strip() for addr in raw_email_to.split(",") if addr.strip()]
    else:
        recipients = []

    if not smtp_server or not smtp_username or not smtp_password or not recipients or "your_email" in str(smtp_username) or "your_app_password" in str(smtp_password):
        print("[Email] SMTP configuration incomplete or default placeholders present. Skipping email send.", flush=True)
        return False

    to_header = ", ".join(recipients)
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = email_from
    msg["To"] = to_header

    # Attach HTML part
    part_html = MIMEText(html_body, "html", "utf-8")
    msg.attach(part_html)

    try:
        print(f"[*] Connecting to SMTP server {smtp_server}:{smtp_port}...", flush=True)
        server = smtplib.SMTP(smtp_server, smtp_port, timeout=30)
        if use_tls:
            server.starttls()
        server.login(smtp_username, smtp_password)
        server.sendmail(email_from, recipients, msg.as_string())
        server.quit()
        print(f"[+] Email report sent successfully to {to_header}!", flush=True)
        return True
    except Exception as e:
        print(f"[!] Failed to send email: {e}", flush=True)
        return False


# ==========================================
# REFACTORED PIPELINE STEPS
# ==========================================

def step1_scrape_all_jobs(job_config: dict, app_settings: dict) -> list[dict]:
    """Step 1: Performs search according to job list and location scoping."""
    job_entries = parse_job_entries(job_config)
    locations_list = job_config.get("locations", []) or []
    scraper_cfg = app_settings.get("scraper", {})
    sites = scraper_cfg.get("sites", ["linkedin"])
    hours_old = int(os.getenv("HOURS_OLD", scraper_cfg.get("hours_old", 24)))
    results_wanted = int(os.getenv("RESULTS_WANTED", scraper_cfg.get("results_wanted", 20)))
    delay_seconds = float(os.getenv("SCRAPER_DELAY_SECONDS", scraper_cfg.get("delay_seconds", 2.0)))
    fetch_desc = bool(scraper_cfg.get("fetch_description", True))

    # Proxy configuration: check environment variables first, then settings.yaml
    proxy_env = os.getenv("SCRAPER_PROXIES") or os.getenv("PROXY_URL") or os.getenv("HTTPS_PROXY")
    proxies_cfg = scraper_cfg.get("proxies")
    if proxy_env:
        proxies = [p.strip() for p in proxy_env.split(",") if p.strip()]
    elif isinstance(proxies_cfg, list):
        proxies = [str(p).strip() for p in proxies_cfg if str(p).strip()]
    elif isinstance(proxies_cfg, str) and proxies_cfg.strip():
        proxies = [proxies_cfg.strip()]
    else:
        proxies = None

    if proxies:
        print(f"[*] Proxy enabled with {len(proxies)} endpoint(s).", flush=True)

    print(f"[*] STEP 1: Scrape & Search positions across locations: {locations_list}", flush=True)
    raw_found_jobs = []

    SUPPORTED_INDEED_COUNTRIES = {
        "argentina", "australia", "austria", "bahrain", "belgium", "brazil", "canada",
        "chile", "china", "colombia", "costa rica", "czech republic", "denmark", "ecuador",
        "egypt", "finland", "france", "germany", "greece", "hong kong", "hungary", "india",
        "indonesia", "ireland", "israel", "italy", "japan", "kuwait", "luxembourg", "malaysia",
        "mexico", "morocco", "netherlands", "new zealand", "nigeria", "norway", "oman",
        "pakistan", "panama", "peru", "philippines", "poland", "portugal", "qatar", "romania",
        "saudi arabia", "singapore", "south africa", "south korea", "spain", "sweden",
        "switzerland", "taiwan", "thailand", "türkiye", "turkey", "ukraine",
        "united arab emirates", "uae", "uk", "usa", "uruguay", "venezuela", "vietnam"
    }

    for entry in job_entries:
        search_term = entry.get("title", "")
        if not search_term:
            continue

        target_locs = resolve_target_locations(entry, locations_list)
        if not target_locs:
            print(f"[*] Skipping '{search_term}' (no target location match in active list {locations_list}).", flush=True)
            continue

        for loc in target_locs:
            active_sites = [s.strip().lower() for s in sites if s]
            loc_clean = loc.lower().strip()
            indeed_country = None

            if "indeed" in active_sites:
                if loc_clean in ["usa", "us", "united states"]:
                    indeed_country = "usa"
                elif loc_clean in ["uk", "united kingdom", "great britain"]:
                    indeed_country = "uk"
                elif loc_clean in ["uae", "united arab emirates"]:
                    indeed_country = "united arab emirates"
                elif loc_clean in ["turkey", "türkiye"]:
                    indeed_country = "türkiye"
                elif loc_clean in SUPPORTED_INDEED_COUNTRIES:
                    indeed_country = loc_clean
                else:
                    # Broad region search like 'Europe', 'EMEA': Indeed requires a specific country domain
                    active_sites = [s for s in active_sites if s != "indeed"]

            if "zip_recruiter" in active_sites:
                if loc_clean not in ["usa", "us", "united states", "uk", "united kingdom", "canada"]:
                    # ZipRecruiter is primarily supported in US, UK, and Canada
                    active_sites = [s for s in active_sites if s != "zip_recruiter"]

            if not active_sites:
                continue

            # Resolve target results_wanted for this specific location if configured
            loc_results_wanted = results_wanted
            results_by_loc = scraper_cfg.get("results_wanted_by_location", {})
            if isinstance(results_by_loc, dict):
                for k, v in results_by_loc.items():
                    if k.lower() == loc.lower():
                        loc_results_wanted = int(v)
                        break

            print(f"[*] Scanning {active_sites} for '{search_term}' in '{loc}' (target: {loc}, wanted: {loc_results_wanted}, hours_old: {hours_old})...", flush=True)
            scrape_args = {
                "site_name": active_sites,
                "search_term": search_term,
                "location": loc,
                "results_wanted": loc_results_wanted,
                "hours_old": hours_old,
            }
            if indeed_country:
                scrape_args["country_indeed"] = indeed_country
            if proxies:
                scrape_args["proxies"] = proxies

            try:
                # Support both JobSpy 1.4.x+ and older versions
                try:
                    jobs = scrape_jobs(**scrape_args, fetch_description=fetch_desc)
                except TypeError:
                    jobs = scrape_jobs(**scrape_args, linkedin_fetch_description=fetch_desc)
            except Exception as e:
                print(f"[!] Scraping failed for '{search_term}' in '{loc}': {e}", flush=True)
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
                continue

            if delay_seconds > 0:
                time.sleep(delay_seconds)

            if jobs is None or jobs.empty:
                print(f"[-] No new jobs found for '{search_term}' in '{loc}'.", flush=True)
                continue

            # Ensure total combined jobs across all queried boards does not exceed loc_results_wanted
            if len(jobs) > loc_results_wanted:
                jobs = jobs.head(loc_results_wanted)

            print(f"[+] Scraped {len(jobs)} jobs for '{search_term}' in '{loc}'.", flush=True)

            for _, row in jobs.iterrows():
                job_url = str(row.get("job_url", "")).strip()
                title = str(row.get("title", "Unknown Title"))
                company = str(row.get("company", "Unknown Company"))
                job_loc = str(row.get("location", loc))
                raw_desc = row.get("description")
                if raw_desc is None or (isinstance(raw_desc, float) and (raw_desc != raw_desc or pd.isna(raw_desc))):
                    desc = ""
                else:
                    desc = str(raw_desc).strip()
                    if desc.lower() in ("none", "nan", "null"):
                        desc = ""
                site_source = str(row.get("site", "linkedin")).strip().capitalize()


                raw_found_jobs.append({
                    "title": title,
                    "company": company,
                    "location": job_loc if job_loc and job_loc != "nan" else loc,
                    "country": loc,
                    "desc": desc,
                    "url": job_url,
                    "site": site_source
                })

    print(f"[+] STEP 1 Complete: Total raw jobs collected = {len(raw_found_jobs)}", flush=True)
    return raw_found_jobs


def step2_filter_seen_jobs(found_jobs: list[dict], profile_key: str, ignore_days: int) -> tuple[list[dict], set, dict, dict]:
    """Step 2 & 3: Creates list of found jobs and removes jobs sent already for this profile in the last 7 days."""
    seen_urls, profile_map, full_seen_data = load_seen_jobs(profile_key=profile_key, ignore_days=ignore_days)
    print(f"[*] STEP 2 & 3: Loaded {len(seen_urls)} job URLs seen within the last {ignore_days} days for profile '{profile_key}'.", flush=True)

    unseen_jobs = []
    run_urls = set()

    for job in found_jobs:
        u = job.get("url", "")
        if u and (u in seen_urls or u in run_urls):
            continue
        if u:
            run_urls.add(u)
        unseen_jobs.append(job)

    print(f"[+] STEP 2 & 3 Complete: {len(unseen_jobs)} unseen jobs remaining for profile '{profile_key}'.", flush=True)
    return unseen_jobs, seen_urls, profile_map, full_seen_data


def is_valid_role_title(title: str, job_config: dict) -> bool:
    """
    Validates that a job title actually matches the active search profile's target domain roles.
    Prevents irrelevant roles (e.g. Mechanical/DevOps/Software/R&D leads) from entering the scoring pipeline.
    """
    if not title:
        return False

    t_lower = title.lower()

    # 1. Direct match with any target job title in job_config
    raw_jobs = job_config.get("jobs", []) or []
    target_titles = []
    for item in raw_jobs:
        jt = item.get("title") if isinstance(item, dict) else str(item)
        if jt:
            target_titles.append(str(jt).lower())

    for jt in target_titles:
        if len(jt) <= 4:
            if re.search(r'\b' + re.escape(jt) + r'\b', t_lower):
                return True
        elif jt in t_lower or (len(t_lower) >= 5 and t_lower in jt):
            return True

    # 2. Detect profile domain type from target_titles using word-boundary checks
    target_text = " ".join(target_titles)

    def has_domain_term(text: str, terms: list[str]) -> bool:
        for term in terms:
            if len(term) <= 4:
                if re.search(r'\b' + re.escape(term) + r'\b', text):
                    return True
            elif term in text:
                return True
        return False

    qa_Check_terms = ["qa", "quality", "test", "testing", "automation", "איכות", "בדיקות", "אוטומציה"]
    proc_check_terms = ["procurement", "purchasing", "sourcing", "buyer", "supply chain", "vendor", "supplier", "קניין", "רכש", "kupiec", "zakupów"]
    sec_platform_check_terms = [
        "ciso", "vciso", "infosec", "security", "cyber", "cybersecurity", "devsecops",
        "devops", "sre", "site reliability", "platform", "infrastructure", "cloud",
        "cio", "cto", "אבטחת מידע", "סייבר", "תשתיות"
    ]

    is_qa_profile = has_domain_term(target_text, qa_Check_terms)
    is_procurement_profile = has_domain_term(target_text, proc_check_terms)
    is_sec_platform_profile = has_domain_term(target_text, sec_platform_check_terms)

    if is_sec_platform_profile and not is_qa_profile:
        sec_platform_role_terms = [
            "ciso", "vciso", "infosec", "security", "cyber", "cybersecurity", "devsecops",
            "devops", "sre", "site reliability", "platform", "infrastructure", "cloud",
            "cio", "cto", "mis", "it", "r&d", "ai", "אבטחת מידע", "סייבר", "תשתיות", "מערכות מידע"
        ]
        return has_domain_term(t_lower, sec_platform_role_terms)

    if is_qa_profile:
        qa_role_terms = [
            "qa", "quality", "test", "testing", "automation", "validation", "v&v",
            "איכות", "בדיקות", "אוטומציה"
        ]
        return has_domain_term(t_lower, qa_role_terms)

    if is_procurement_profile:
        proc_role_terms = [
            "procurement", "purchasing", "sourcing", "buyer", "supply chain", "vendor", "supplier",
            "category manager", "inventory", "materials manager",
            "קניין", "רכש", "שרשרת אספקה", "ספקים", "מלאי",
            "kupiec", "zakupów", "zaopatrzenia", "logistyka", "planowanie",
            "закупівель", "постачання"
        ]
        return has_domain_term(t_lower, proc_role_terms)

    # 3. Fallback for custom profiles: check non-generic domain tokens from target jobs
    generic_words = {"director", "manager", "head", "vp", "senior", "lead", "leader", "specialist", "coordinator", "officer", "executive", "דירקטור", "מנהל", "סמנכ\"ל", "רכז", "מתאם", "of", "and", "&"}
    for jt in target_titles:
        tokens = [w.strip().lower() for w in re.findall(r'[\w\"]+', jt) if w.strip().lower() not in generic_words and len(w.strip()) >= 3]
        for token in tokens:
            if len(token) <= 3:
                if re.search(r'\b' + re.escape(token) + r'\b', t_lower):
                    return True
            elif token in t_lower:
                return True

    return False


def step3_filter_exclusions(jobs_list: list[dict], exclude_list: list, job_config: dict = None) -> list[dict]:
    """Step 4: Removes jobs matching exclusion criteria or having non-matching position titles."""
    print(f"[*] STEP 4: Applying {len(exclude_list)} exclusion rules & position title validation...", flush=True)
    filtered_jobs = []

    # Dealbreaker terms that apply to job description as well as title
    desc_dealbreakers = {"unpaid", "internship", "student", "pure manual", "unpaid internship", "north district", "northern district"}

    for job in jobs_list:
        title = job.get("title", "")
        title_lower = title.lower()
        desc_lower = job.get("desc", "").lower()
        loc_lower = job.get("location", "").lower()

        # Title role validation check
        if job_config and not is_valid_role_title(title, job_config):
            continue

        excluded = False
        for ex in exclude_list:
            ex_lower = ex.lower().strip()
            if not ex_lower:
                continue

            # Word boundary matching on title/location to prevent substring false positives
            pattern = r'\b' + re.escape(ex_lower) + r'\b'
            if re.search(pattern, title_lower) or re.search(pattern, loc_lower):
                excluded = True
                break

            # Check description only for general dealbreaker terms
            if any(db in ex_lower for db in desc_dealbreakers) and re.search(pattern, desc_lower):
                excluded = True
                break

        if not excluded:
            filtered_jobs.append(job)

    print(f"[+] STEP 4 Complete: Filtered out {len(jobs_list) - len(filtered_jobs)} invalid/excluded jobs. Remaining = {len(filtered_jobs)}", flush=True)
    return filtered_jobs


def step3b_enrich_candidate_descriptions(candidate_jobs: list[dict], app_settings: dict, max_enrich: int = 30) -> list[dict]:
    """
    Step 4b: Enriches missing job descriptions on-demand (especially for LinkedIn jobs).
    Targeting only qualified candidate positions avoids bulk IP rate limiting.
    """
    if not candidate_jobs:
        return candidate_jobs

    proxies = app_settings.get("scraper", {}).get("proxies") or []
    if isinstance(proxies, str):
        proxies = [proxies]

    missing_desc_jobs = []
    for job in candidate_jobs:
        desc = (job.get("desc") or "").strip()
        if not desc or desc.lower() in ("none", "nan", "null"):
            job["desc"] = ""  # Normalize to clean empty string
            url = job.get("url", "")
            if "linkedin.com" in url.lower() or job.get("site", "").lower() == "linkedin":
                missing_desc_jobs.append(job)

    if not missing_desc_jobs:
        return candidate_jobs

    enrich_count = min(len(missing_desc_jobs), max_enrich)
    print(f"[*] STEP 4b: Enriching descriptions on-demand for {enrich_count} candidate LinkedIn position(s)...", flush=True)

    success_count = 0
    for idx, job in enumerate(missing_desc_jobs[:enrich_count], 1):
        url = job.get("url", "")
        title = job.get("title", "Unknown")
        company = job.get("company", "Unknown")
        desc = fetch_linkedin_description(url, proxies=proxies, timeout=6)
        if desc:
            job["desc"] = desc
            success_count += 1
            print(f"    [{idx}/{enrich_count}] Enriched description for '{title}' at {company} ({len(desc)} chars)", flush=True)
        time.sleep(0.4)

    print(f"[+] STEP 4b Complete: Successfully enriched {success_count}/{enrich_count} descriptions.", flush=True)
    return candidate_jobs


def step4_score_jobs(jobs_list: list[dict], client: genai.Client, job_config: dict, app_settings: dict, last_request_time: list[float], quota_exhausted_flag: list[bool]) -> list[dict]:
    """Step 5: Gives score for each job left by country and by industry via dedicated scorer module."""
    print(f"[*] STEP 5: Scoring {len(jobs_list)} candidate jobs by country & industry...", flush=True)
    scored = score_jobs(client, jobs_list, job_config, app_settings, last_request_time, quota_exhausted_flag)
    print(f"[+] STEP 5 Complete: Scored {len(scored)} jobs.", flush=True)
    return scored


def step5_select_top_jobs(scored_jobs: list[dict], max_results: int = 30) -> list[dict]:
    """Step 6: Prepares final list ordered by country tier and composite score."""
    print(f"[*] STEP 6: Selecting top {max_results} jobs...", flush=True)
    
    def get_country_tier(c_str: str) -> int:
        c = str(c_str or "").lower()
        if "israel" in c:
            return 0
        elif "poland" in c:
            return 1
        else:
            return 2

    sorted_scored = sorted(scored_jobs, key=lambda j: (get_country_tier(j.get("country", "")), -j.get("score", 0.0)))
    top_jobs = sorted_scored[:max_results]

    final_list = []
    for idx, j in enumerate(top_jobs, 1):
        eval_res = j.get("eval_result", {})
        short_desc = eval_res.get("short_description", "")
        if not short_desc or "overview: none" in short_desc.lower() or short_desc.strip().lower() in ("none", "nan"):
            short_desc = extract_skills_summary(j.get("desc", ""), j.get("title", ""))

        final_list.append({
            "id": idx,
            "title": j.get("title", "Unknown Title"),
            "company": j.get("company", "Unknown Company"),
            "location": j.get("location", j.get("country", "N/A")),
            "country": j.get("country", "N/A"),
            "site": j.get("site", ""),
            "short_description": short_desc,
            "url": j.get("url", "#"),
            "verdict": eval_res.get("verdict", ""),
            "score": j.get("score", 0.0)
        })

    print(f"[+] STEP 6 Complete: Final report selection contains {len(final_list)} top-scoring positions.", flush=True)
    return final_list



def step6_dispatch_reports(final_jobs: list[dict], profile_key: str, profile_map: dict, full_seen_data: dict, ignore_days: int, app_settings: dict, job_config: dict):
    """Dispatches reports and updates profile-keyed seen_jobs history."""
    print(f"[*] Dispatching final reports for profile '{profile_key}'...", flush=True)
    
    # 1. Update profile_map history for top selected jobs under this profile key
    now_str = datetime.now(timezone.utc).isoformat()
    for j in final_jobs:
        u = j.get("url")
        if u:
            profile_map[u] = now_str

    full_seen_data[profile_key] = profile_map
    save_seen_jobs(full_seen_data)

    # 2. Build HTML report tailored to profile
    html_report = build_html_report(final_jobs, job_config=job_config)

    # 3. Save local HTML report if configured
    reports_cfg = app_settings.get("reports", {})
    if reports_cfg.get("save_local_html", True):
        filename = reports_cfg.get("local_filename", "jobs_report.html")
        report_filepath = os.path.abspath(filename)
        with open(report_filepath, "w", encoding="utf-8") as f:
            f.write(html_report)
        print(f"[+] Local HTML report saved to: file:///{report_filepath.replace('\\', '/')}", flush=True)

    # 4. Dispatch Email Report
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    profile_prefix = job_config.get("email_subject_prefix") or (f"[{job_config.get('name')}]" if job_config.get("name") else "")
    prefix_str = f"{profile_prefix} " if profile_prefix else ""

    if final_jobs:
        subject = f"🎯 {prefix_str}Daily Job Vacancies: {len(final_jobs)} new matches for {today_str}".strip()
    else:
        subject = f"ℹ️ {prefix_str}Daily Job Vacancies: No new matches for {today_str}".strip()

    send_email_report(subject, html_report, app_settings=app_settings)

    # 5. Dispatch Telegram Notifications
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN")
    tg_chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if tg_token and tg_chat_id and final_jobs:
        print("[*] Sending Telegram notifications...", flush=True)
        for match in final_jobs:
            msg = (
                f"🎯 *New Job Match #{match['id']} (Score: {match['score']:.0f})*\n\n"
                f"*{match['title']}* at *{match['company']}*\n"
                f"📍 Location: {match['location']} ({match['country']})\n"
                f"🔗 [Job Link]({match['url']})\n\n"
                f"📝 {match['short_description']}"
            )
            send_telegram_message(tg_token, tg_chat_id, msg)

    print(f"[+] Pipeline Execution Finished Successfully for Profile '{profile_key}'!", flush=True)


def is_profile_enabled(profile_filepath: str) -> bool:
    """Returns False if the profile YAML explicitly sets enabled: false; defaults to True."""
    if not os.path.exists(profile_filepath):
        return False
    try:
        with open(profile_filepath, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if isinstance(data, dict) and "enabled" in data:
            val = data["enabled"]
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                return val.strip().lower() not in ("false", "0", "no", "off")
            return bool(val)
    except Exception as e:
        print(f"[!] Warning: Could not read enabled status from {profile_filepath}: {e}", flush=True)
    return True


def run_pipeline(profile_filepath: str, settings_filepath: str = "settings.yaml", cli_email_to: str = None):
    """Executes full search and report dispatch pipeline for a single profile."""
    if not is_profile_enabled(profile_filepath):
        print(f"[*] Skipping disabled profile: {profile_filepath} (enabled: false)", flush=True)
        return

    print(f"\n========================================================", flush=True)
    print(f"🚀 STARTING PIPELINE RUN FOR PROFILE: {profile_filepath}", flush=True)
    print(f"========================================================\n", flush=True)

    job_config, app_settings = load_profile_and_settings(profile_filepath, settings_filepath, cli_email_to)

    base_file = os.path.basename(profile_filepath)
    profile_key = os.path.splitext(base_file)[0].lower()
    if profile_key == "job_definition":
        profile_key = "procurement"

    profile_name = job_config.get("name", base_file)
    recipients = app_settings.get("email", {}).get("email_to", "Not configured")
    print(f"[*] Profile Key: {profile_key}", flush=True)
    print(f"[*] Profile Name: {profile_name}", flush=True)
    print(f"[*] Recipient Email(s): {recipients}", flush=True)
    print(f"[*] Local HTML Output: {app_settings.get('reports', {}).get('local_filename')}\n", flush=True)

    llm_cfg = app_settings.get("llm", {})
    llm_provider = str(llm_cfg.get("provider", "gemini")).lower()
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    client = None
    if llm_provider == "gemini":
        if gemini_api_key:
            client = genai.Client(api_key=gemini_api_key)
        else:
            print("[!] GEMINI_API_KEY not set. Job evaluation running in local fallback mode.", flush=True)

    history_cfg = app_settings.get("history", {})
    ignore_days = int(os.getenv("IGNORE_DAYS", history_cfg.get("ignore_days", 7)))
    scraper_cfg = app_settings.get("scraper", {})
    max_results = int(os.getenv("RESULTS_WANTED", scraper_cfg.get("results_wanted", 30)))

    exclude_list = job_config.get("exclude", []) or []
    last_request_time = [0.0]

    # 1. Scrape jobs matching search profile criteria
    found_jobs = step1_scrape_all_jobs(job_config, app_settings)

    # 2 & 3. Filter jobs already seen for this profile
    unseen_jobs, seen_urls, profile_map, full_seen_data = step2_filter_seen_jobs(found_jobs, profile_key=profile_key, ignore_days=ignore_days)

    # 4. Remove jobs matching exclusions or invalid position titles
    candidate_jobs = step3_filter_exclusions(unseen_jobs, exclude_list, job_config)

    # 4b. Enrich missing job descriptions (e.g. LinkedIn) for candidate positions
    candidate_jobs = step3b_enrich_candidate_descriptions(candidate_jobs, app_settings)

    # 5. Score candidate jobs
    scored_jobs = step4_score_jobs(candidate_jobs, client, job_config, app_settings, last_request_time, QUOTA_EXHAUSTED_FLAG)


    # 6. Prepare top selected jobs
    final_jobs = step5_select_top_jobs(scored_jobs, max_results=max_results)

    # Dispatch final reports & persist profile seen history
    step6_dispatch_reports(final_jobs, profile_key, profile_map, full_seen_data, ignore_days, app_settings, job_config)

    print(f"\n[+] Finished execution for profile: {profile_name}\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Job Seeker Multi-Profile Automated Finder")
    parser.add_argument(
        "-p", "--profile", "--job-def", "--config",
        nargs="*",
        dest="profiles",
        help="Path to search profile YAML file(s) or directory. Can pass multiple profiles."
    )
    parser.add_argument(
        "-a", "--all-profiles",
        action="store_true",
        help="Run all search profile YAML files located inside profiles/ directory."
    )
    parser.add_argument(
        "-s", "--settings",
        default="settings.yaml",
        help="Path to global application settings YAML file (default: settings.yaml)."
    )
    parser.add_argument(
        "-e", "--email-to",
        help="Override recipient email address(es) for this run (comma-separated)."
    )
    args = parser.parse_args()

    profiles_to_run = []

    if args.all_profiles:
        if os.path.exists("profiles"):
            profiles_to_run = sorted(glob.glob("profiles/*.yaml") + glob.glob("profiles/*.yml"))
        if not profiles_to_run:
            print("[!] Warning: --all-profiles specified but no YAML files found in profiles/ directory.", flush=True)
    elif args.profiles:
        for item in args.profiles:
            if os.path.isdir(item):
                profiles_to_run.extend(sorted(glob.glob(os.path.join(item, "*.yaml")) + glob.glob(os.path.join(item, "*.yml"))))
            elif os.path.exists(item):
                profiles_to_run.append(item)
            else:
                print(f"[!] Warning: Profile file '{item}' not found.", flush=True)
    else:
        # Default behavior when no profile arguments are specified:
        env_job_def = os.getenv("JOB_DEF_FILE")
        if env_job_def and os.path.exists(env_job_def):
            profiles_to_run.append(env_job_def)
        elif os.path.exists("profiles"):
            found = sorted(glob.glob("profiles/*.yaml") + glob.glob("profiles/*.yml"))
            if found:
                profiles_to_run = found

        if not profiles_to_run:
            if os.path.exists("job_definition.yaml"):
                profiles_to_run.append("job_definition.yaml")
            else:
                print("[!] Error: No search profile configuration files found.", flush=True)
                return

    # Deduplicate profile paths while preserving order
    seen_paths = set()
    unique_profiles = []
    for path in profiles_to_run:
        norm = os.path.abspath(path)
        if norm not in seen_paths:
            seen_paths.add(norm)
            unique_profiles.append(path)

    active_profiles = []
    for path in unique_profiles:
        if is_profile_enabled(path):
            active_profiles.append(path)
        else:
            print(f"[*] Skipping disabled profile: {path} (enabled: false)", flush=True)

    if not active_profiles:
        print("[!] No enabled search profiles to execute.", flush=True)
        return

    print(f"[*] Identified {len(active_profiles)} enabled search profile(s) to execute:", flush=True)
    for p in active_profiles:
        print(f"    - {p}", flush=True)

    # Resolve timeout/delay between profiles (default: 120 seconds / 2 minutes)
    global_settings = load_yaml_file(args.settings, {})
    cfg_profile_delay = global_settings.get("scraper", {}).get("profile_delay_seconds", 120)
    profile_delay_seconds = float(os.getenv("PROFILE_DELAY_SECONDS", cfg_profile_delay if cfg_profile_delay is not None else 120))

    for idx, profile_path in enumerate(active_profiles):
        if idx > 0 and profile_delay_seconds > 0:
            print(f"\n[*] Waiting {profile_delay_seconds:.0f} seconds (2 min timeout) before starting next profile...", flush=True)
            time.sleep(profile_delay_seconds)
        try:
            run_pipeline(profile_path, settings_filepath=args.settings, cli_email_to=args.email_to)
        except Exception as e:
            print(f"[!] Error running profile '{profile_path}': {e}", flush=True)


if __name__ == "__main__":
    main()
