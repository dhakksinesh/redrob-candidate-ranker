# Redrob Candidate Ranker

> **Redrob Track 01 - The Data & AI Challenge - Intelligent Candidate Discovery** — AI ranking system for the Senior AI Engineer (Founding Team) role.

Ranks candidates the way a great recruiter would — not by matching keywords, but by actually understanding who fits the role. It reads the full picture: career history, skills, behavioral signals, and platform activity — then delivers a shortlist a recruiter can trust.

---

## How It Works

The system is a **fully offline, deterministic hybrid ranker**. No LLMs are called at runtime. No network access is required during ranking. It scores all 100,000 candidates in under 5 minutes on a standard CPU.

### Scoring Dimensions

| Dimension | Weight | What it measures |
|-----------|--------|-----------------|
| Career Evidence | 22% | Retrieval, ranking, search, embeddings, vector search, NLP in job history |
| Skill Depth | 14% | Proficiency level, duration, endorsements, and assessment scores |
| Title Fit | 11% | Seniority and role alignment (ML, AI, backend, platform) |
| Experience | 10% | Years of experience vs 5–9 year sweet spot for this role |
| Product Evidence | 10% | Production shipping, real users, deployed at scale |
| Evaluation | 8% | NDCG, MRR, MAP, A/B testing, offline benchmarks |
| Product Company | 7% | SaaS, fintech, edtech, AI/ML, internet vs consulting/services |
| Behavioral Signals | 10% | Open to work, response rate, GitHub activity, interview completion |
| Logistics | 8% | Location (Pune/Noida preferred), notice period, work mode, salary |

### Honeypot & Heuristic Filters

The system detects and disqualifies or penalizes:

- **Honeypot profiles** — logical impossibilities such as a role starting before the company's founding, skill duration exceeding total career length, or multiple "expert" skills with zero duration
- **Consulting-only histories** — entire career in TCS, Infosys, Accenture, Wipro, etc. with no product-company exposure
- **Academic-only profiles** — lab/university researchers with no evidence of shipping to real users
- **LangChain-only wrappers** — candidates whose "AI" experience is <12 months of OpenAI API calls via LangChain with no ML foundations
- **Non-coding managers** — senior leads in purely management roles for 18+ months with no hands-on coding signals
- **CV/speech-only AI** — computer vision or speech recognition specialists with no NLP or information retrieval exposure

---

## Project Structure

```
redrob-candidate-ranker/
├── rank.py                  # CLI entry point — generates submission.csv
├── scoring.py               # Core engine: feature extraction, scoring, penalties, reasoning
├── app.py                   # Streamlit recruiter UI
├── submission.csv           # Pre-generated submission (top 100 candidates)
├── submission_metadata.yaml # Challenge metadata
├── requirements.txt         # Python dependencies
├── .gitignore               # Excludes large dataset files
└── dataset/
    ├── candidates.jsonl         # Not in repo (487 MB)
    ├── sample_candidates.json   # 50-candidate sandbox for UI testing
    └── validate_submission.py   # Official challenge validator
```

---

## Live Demo

Try the recruiter UI live — no setup required:

🔗 **[Redrob Candidate Ranker Live](https://redrob-candidate-ranker-dkxy.streamlit.app)**

---

## Prerequisites

Before setting up the project, make sure you have the following installed:

- **Python 3.10+** — [Download](https://www.python.org/downloads/)
- **Git** — [Download](https://git-scm.com/downloads)
- **pip** — comes bundled with Python

---

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dhakksinesh/redrob-candidate-ranker.git
cd redrob-candidate-ranker
```

### 2. Create a Virtual Environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit UI

```bash
streamlit run app.py
```

### 5. Reproduce the Submission CSV (CLI)

**Windows**
```powershell
python rank.py --candidates dataset/candidates.jsonl --out submission.csv --top-k 100
```

**macOS / Linux**
```bash
python3 rank.py --candidates dataset/candidates.jsonl --out submission.csv --top-k 100
```

### 6. Validate the Submission

**Windows**
```powershell
python dataset/validate_submission.py submission.csv
```

**macOS / Linux**
```bash
python3 dataset/validate_submission.py submission.csv
```

---

## CLI Options

```
python rank.py [OPTIONS]

Options:
  --candidates   Path to candidates JSONL file  [default: dataset/candidates.jsonl]
  --out          Output CSV path                [default: submission.csv]
  --top-k        Number of candidates to rank   [default: 100]
```

---

## Output Format

`submission.csv` contains exactly 100 rows:

```
candidate_id,rank,score,reasoning
```

- **rank** — 1 through 100, monotonically non-increasing by score
- **score** — float in [0.0, 1.0], 6 decimal places
- **reasoning** — factual, grounded explanation derived from the candidate's actual profile data

---

## Why No Runtime LLM

The challenge requires CPU-only ranking under 5 minutes with no network access during scoring. Running a hosted LLM over 100K candidates is disallowed. Running a local LLM at that scale is impractical within the time budget.

This system instead distills the job description into an interpretable, weighted scoring model and generates factual reasoning from extracted evidence — no black-box inference, fully reproducible, deterministic output.

---

## Tech Stack

- **Python 3.13** — standard library only for the ranking engine
- **Streamlit ≥ 1.35** — recruiter UI
- **Input:** JSONL (candidates) → **Output:** CSV (ranked shortlist)
- **CPU only** — no GPU, no network calls during ranking