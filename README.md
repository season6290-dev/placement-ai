# Smart Placement Preparation System

A student placement preparation web app built with FastAPI. It reviews a resume, checks academic eligibility, searches for job opportunities, and ranks them by resume-to-job similarity.

## Features

- Candidate profile and academic details
- PDF resume and marksheet upload
- ATS-style resume score with extracted skills and improvement tips
- CGPA-based eligibility check
- Job and internship search by role, location, and opportunity type
- Job filters, match score, deadline, and application link
- Local JSON profile storage and a six-hour job results cache

## Tech stack

- Python and FastAPI
- Sentence Transformers (`all-MiniLM-L6-v2`) for resume/job text embeddings
- scikit-learn cosine similarity for job matching
- JobSpy for job search results
- HTML, Tailwind CSS, and JavaScript for the web interface

## Run on Windows

Open Command Prompt in the project folder. The folder should contain `main.py`, `requirements.txt`, and `template\index.html`.

Create the virtual environment once, then activate it:

```cmd
py -m venv venv
venv\Scripts\activate
```

Install the project packages and start the server:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open <http://127.0.0.1:8000> in your browser. Keep the terminal open while using the app. Press `Ctrl+C` in the terminal to stop the server.

The first start may take longer while the sentence-transformer model downloads.

## Data and privacy

The app writes profile and job cache data under `data/`. Do not commit candidate resumes, marksheets, profile JSON, credentials, or `.env` files. Keep `data/`, `venv/`, and `.env` in `.gitignore`.

## Notes

- The ATS-style score is a project heuristic. It does not reproduce a specific employer's ATS.
- Job results depend on the selected sites being reachable. The app can show fallback demo opportunities when live search returns no results; treat those as sample data.
- The displayed deadlines for fallback opportunities are demo values, not verified employer deadlines.
