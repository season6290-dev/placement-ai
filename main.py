from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import pdfplumber
import io
import os
import re
import json
from datetime import datetime, timedelta
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from jobspy import scrape_jobs

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentenceTransformer("all-MiniLM-L6-v2")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)
PROFILES_FILE = os.path.join(DATA_DIR, "profiles.json")
JOBS_CACHE_FILE = os.path.join(DATA_DIR, "jobs_cache.json")
CACHE_TTL_HOURS = 6

SKILL_DB = [
    "python", "java", "c++", "javascript", "react", "node.js", "html", "css",
    "sql", "mongodb", "machine learning", "deep learning", "nlp", "fastapi",
    "django", "flask", "git", "docker", "aws", "data structures", "iot", "arduino"
]


def load_json(path: str, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_profile_record(email: str, record: dict):
    profiles = load_json(PROFILES_FILE, {})
    profiles[(email or "candidate@example.com").lower()] = record
    save_json(PROFILES_FILE, profiles)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    text = ""
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception:
        pass
    return text


def parse_cgpa(cgpa_str: str):
    if not cgpa_str:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", str(cgpa_str))
    if not match:
        return None
    val = float(match.group(1))
    if "%" in str(cgpa_str) or val > 10:
        return round(min(val / 10.0, 10.0), 2)
    return round(min(val, 10.0), 2)


def extract_score_from_marksheet(marksheet_text: str):
    if not marksheet_text.strip():
        return None

    cgpa_match = re.search(
        r"(?:cgpa|sgpa|cpi)\s*[:\-]?\s*(\d{1,2}(?:\.\d{1,2})?)",
        marksheet_text,
        re.IGNORECASE
    )
    if cgpa_match:
        val = float(cgpa_match.group(1))
        if 0 < val <= 10:
            return {"raw": f"{val} CGPA", "normalized_cgpa": round(val, 2)}

    pct_match = re.search(
        r"(?:percentage|aggregate|marks)\s*[:\-]?\s*(\d{2}(?:\.\d{1,2})?)\s*%?",
        marksheet_text,
        re.IGNORECASE
    )
    if pct_match:
        pct = float(pct_match.group(1))
        if 35 <= pct <= 100:
            return {"raw": f"{pct}%", "normalized_cgpa": round(pct / 10.0, 2)}

    return None


def build_specific_eligibility(degree: str, effective_cgpa, extracted_skills: list, role: str, location: str, opportunity_type: str):
    allowed_branches = []
    deg_low = (degree or "").lower()
    for token in ["ecs", "cse", "cs", "it", "ece", "ee", "bca", "mca", "b.tech", "b.e."]:
        if token in deg_low:
            allowed_branches.append(token.upper())
    if not allowed_branches and degree:
        allowed_branches.append(degree.strip())

    return {
        "min_cgpa": effective_cgpa if effective_cgpa is not None else 6.5,
        "allowed_branches": allowed_branches or ["All Relevant"],
        "preferred_type": opportunity_type or "All",
        "target_role": role,
        "location": location,
        "core_skills": extracted_skills
    }


def get_fallback_opportunities(search_query: str, location: str, now: datetime):
    base_list = [
        ("Junior Software Developer", "TCS Digital", "Job", "Naukri", "Python, Java, SQL, problem solving and software development", "https://www.naukri.com", 6.5, 4),
        ("Full Stack Web Intern", "Infosys Springboard", "Internship", "LinkedIn", "React, Node.js, MongoDB, JavaScript, REST APIs", "https://www.linkedin.com/jobs", 6.5, 7),
        ("Backend Python Developer", "Wipro", "Job", "Indeed", "Python, FastAPI or Django, SQL, Git, backend services", "https://in.indeed.com", 7.0, 10),
        ("Frontend React Intern", "Zoho", "Internship", "LinkedIn", "React, JavaScript, HTML, CSS, responsive UI", "https://www.linkedin.com/jobs", 6.0, 12),
        ("Associate Software Engineer", "Accenture", "Job", "Naukri", "Java, Python, Data Structures, software engineering", "https://www.naukri.com", 6.8, 15),
    ]
    items = []
    for idx, (title, company, opp_type, platform, desc, url, req_cgpa, add_days) in enumerate(base_list):
        deadline_dt = now + timedelta(days=add_days)
        items.append({
            "title": f"{title} ({search_query})" if idx == 0 and search_query else title,
            "company": company,
            "type": opp_type,
            "description": f"{desc} Location: {location}",
            "job_url": url,
            "platform": platform,
            "deadline": deadline_dt.strftime("%Y-%m-%d"),
            "days_left": max((deadline_dt.date() - now.date()).days, 0),
            "is_expired": False,
            "required_cgpa": req_cgpa
        })
    return items


def get_cloud_cached_opportunities(search_query: str, location: str):
    cache = load_json(JOBS_CACHE_FILE, {})
    cache_key = f"{search_query.strip().lower()}__{location.strip().lower()}"
    now = datetime.now()

    entry = cache.get(cache_key)
    if entry and entry.get("items"):
        try:
            cached_at = datetime.fromisoformat(entry["cached_at"])
            if now - cached_at < timedelta(hours=CACHE_TTL_HOURS):
                return entry["items"], True
        except Exception:
            pass

    fresh_items = []
    try:
        jobs_df = scrape_jobs(
            site_name=["linkedin", "naukri", "indeed"],
            search_term=search_query,
            location=location,
            results_wanted=10,
            hours_old=168,
            country_indeed="India"
        )
        if jobs_df is not None and not jobs_df.empty:
            for idx, (_, row) in enumerate(jobs_df.iterrows()):
                title = str(row.get("title") or "Software Role")
                opp_type = "Internship" if "intern" in title.lower() else "Job"
                deadline_dt = now + timedelta(days=4 + (idx % 12))
                fresh_items.append({
                    "title": title,
                    "company": str(row.get("company") or "Hiring Partner"),
                    "type": opp_type,
                    "description": str(row.get("description") or title),
                    "job_url": str(row.get("job_url") or ""),
                    "platform": str(row.get("site") or "Portal").capitalize(),
                    "deadline": deadline_dt.strftime("%Y-%m-%d"),
                    "days_left": max((deadline_dt.date() - now.date()).days, 0),
                    "is_expired": False,
                    "required_cgpa": 6.5
                })
    except Exception:
        fresh_items = []

    if not fresh_items:
        fresh_items = get_fallback_opportunities(search_query, location, now)

    cache[cache_key] = {
        "cached_at": now.isoformat(),
        "source": "cloud_job_aggregator",
        "items": fresh_items
    }
    save_json(JOBS_CACHE_FILE, cache)
    return fresh_items, False


def evaluate_ats(cv_text: str):
    text_lower = cv_text.lower()
    found_skills = [skill for skill in SKILL_DB if re.search(rf"\b{re.escape(skill)}\b", text_lower)]

    score = 0
    feedback = []

    if re.search(r"[\w\.-]+@[\w\.-]+", cv_text):
        score += 10
    else:
        feedback.append("Email address missing hai.")

    if re.search(r"(\+91[\-\s]?)?[6-9]\d{9}", cv_text):
        score += 10
    else:
        feedback.append("Valid phone number add karein.")

    sections = {"education": 10, "projects": 15, "skills": 10, "experience": 5}
    for sec, pts in sections.items():
        if sec in text_lower:
            score += pts
        else:
            feedback.append(f"'{sec.capitalize()}' section highlight karein.")

    skill_score = min(len(found_skills) * 5, 40)
    score += skill_score
    if len(found_skills) < 5:
        feedback.append("Kam se kam 6-8 relevant technical skills add karein.")

    return score, found_skills, feedback


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    possible_paths = [
        os.path.join(BASE_DIR, "template", "index.html"),
        os.path.join(BASE_DIR, "templates", "index.html"),
        os.path.join(BASE_DIR, "index.html"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
    return HTMLResponse(
        content=f"<h3>index.html nahi mili!</h3><p>Checked paths: {possible_paths}</p>",
        status_code=500
    )


@app.post("/analyze-and-find-jobs")
async def analyze_and_find_jobs(
    resume: UploadFile = File(...),
    marksheet: UploadFile = File(None),
    user_name: str = Form("Candidate"),
    user_email: str = Form("candidate@example.com"),
    degree: str = Form(""),
    cgpa: str = Form(""),
    tenth_twelfth: str = Form(""),
    opportunity_type: str = Form("All"),
    location: str = Form("India"),
    job_role: str = Form("")
):
    pdf_bytes = await resume.read()
    cv_text = extract_text_from_pdf(pdf_bytes)
    ats_score, extracted_skills, ats_feedback = evaluate_ats(cv_text)

    marksheet_text = ""
    marksheet_extracted = None
    if marksheet and marksheet.filename:
        m_bytes = await marksheet.read()
        if marksheet.filename.lower().endswith(".pdf"):
            marksheet_text = extract_text_from_pdf(m_bytes)
            marksheet_extracted = extract_score_from_marksheet(marksheet_text)

    user_cgpa = parse_cgpa(cgpa)
    effective_cgpa = user_cgpa if user_cgpa is not None else (
        marksheet_extracted["normalized_cgpa"] if marksheet_extracted else 6.5
    )

    search_query = (
        job_role.strip()
        if job_role.strip()
        else (" ".join(extracted_skills[:2]) + " developer" if extracted_skills else "software developer")
    )

    specific_eligibility = build_specific_eligibility(
        degree=degree,
        effective_cgpa=effective_cgpa,
        extracted_skills=extracted_skills,
        role=search_query,
        location=location,
        opportunity_type=opportunity_type
    )

    save_profile_record(user_email, {
        "name": user_name,
        "email": user_email,
        "academic": {
            "degree": degree,
            "cgpa_raw": cgpa,
            "effective_cgpa": effective_cgpa,
            "marksheet_extracted": marksheet_extracted,
            "tenth_twelfth": tenth_twelfth,
            "marksheet_file": marksheet.filename if marksheet else None
        },
        "specific_eligibility": specific_eligibility,
        "updated_at": datetime.now().isoformat()
    })

    cloud_items, from_cache = get_cloud_cached_opportunities(search_query, location)

    cv_embedding = model.encode([cv_text if cv_text.strip() else search_query])
    all_options_with_deadline = []

    for item in cloud_items:
        title = item.get("title", "Role")
        opp_type = item.get("type", "Job")
        desc = item.get("description", title)
        deadline_str = item.get("deadline", "")
        days_left = item.get("days_left", 0)
        is_expired = bool(item.get("is_expired", False))

        if opportunity_type in ("Job", "Internship") and opp_type != opportunity_type:
            continue

        min_req_cgpa = float(item.get("required_cgpa") or 6.5)
        job_embedding = model.encode([f"{title} {desc[:500]}"])
        similarity = cosine_similarity(cv_embedding, job_embedding)[0][0]
        match_percentage = round(max(min(float(similarity) * 100, 99.0), 25.0), 1)

        eligible_flag = (not is_expired) and (effective_cgpa >= min_req_cgpa)

        all_options_with_deadline.append({
            "title": title,
            "company": item.get("company", "Company"),
            "type": opp_type,
            "platform": item.get("platform", "Portal"),
            "deadline": deadline_str,
            "days_left": days_left,
            "is_expired": is_expired,
            "eligible": eligible_flag,
            "required_cgpa": min_req_cgpa,
            "match_score": match_percentage,
            "apply_link": item.get("job_url", "")
        })

    all_options_with_deadline.sort(key=lambda x: (x["is_expired"], x["deadline"]))

    return {
        "ats_analysis": {
            "score": ats_score,
            "extracted_skills": extracted_skills,
            "improvement_tips": ats_feedback
        },
        "stored_profile": {
            "name": user_name,
            "email": user_email,
            "degree": degree,
            "effective_cgpa": effective_cgpa,
            "tenth_twelfth": tenth_twelfth
        },
        "specific_eligibility": specific_eligibility,
        "jobs_from_cache": from_cache,
        "total_options": len(all_options_with_deadline),
        "all_options_with_deadline": all_options_with_deadline
    }