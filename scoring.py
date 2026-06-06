from __future__ import annotations

import csv
import heapq
import json
import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable


REFERENCE_DATE = date(2026, 6, 6)

CONSULTING_COMPANIES = {
    "accenture",
    "capgemini",
    "cognizant",
    "infosys",
    "mindtree",
    "tcs",
    "wipro",
    "hcl",
    "tech mahindra",
    "l&t",
    "lnt",
    "ltimindtree",
    "deloitte",
    "pwc",
    "ey",
    "kpmg",
    "dxc",
    "ntt",
}

PRODUCT_INDUSTRIES = {
    "adtech",
    "ai/ml",
    "e-commerce",
    "edtech",
    "fintech",
    "food delivery",
    "hr tech",
    "insurance tech",
    "internet",
    "saas",
    "software",
    "transportation",
}

PREFERRED_LOCATIONS = (
    "pune",
    "noida",
    "delhi",
    "gurgaon",
    "mumbai",
    "hyderabad",
    "bangalore",
    "bengaluru",
)

TECH_TITLES = (
    "ai engineer",
    "machine learning",
    "ml engineer",
    "data scientist",
    "data engineer",
    "backend engineer",
    "software engineer",
    "full stack",
    "cloud engineer",
    "devops",
    "platform engineer",
)

NON_TECH_TITLES = (
    "accountant",
    "civil engineer",
    "content writer",
    "customer support",
    "graphic designer",
    "hr manager",
    "marketing manager",
    "mechanical engineer",
    "operations manager",
    "sales executive",
)

MUST_HAVE_TERMS = {
    "retrieval": 1.0,
    "ranking": 1.0,
    "search": 0.85,
    "recommendation": 0.9,
    "recommender": 0.9,
    "matching": 0.65,
    "embedding": 1.0,
    "embeddings": 1.0,
    "vector search": 1.0,
    "semantic search": 1.0,
    "hybrid search": 1.0,
    "python": 0.55,
    "evaluation": 0.7,
    "a/b": 0.65,
    "ab test": 0.65,
    "offline benchmark": 0.75,
    "ndcg": 1.0,
    "mrr": 1.0,
    "map": 0.75,
}

VECTOR_TERMS = {
    "faiss": 1.0,
    "milvus": 1.0,
    "pinecone": 1.0,
    "qdrant": 1.0,
    "weaviate": 1.0,
    "elasticsearch": 0.85,
    "opensearch": 0.85,
    "solr": 0.6,
    "vector database": 1.0,
    "vector db": 1.0,
}

ML_TERMS = {
    "llm": 0.75,
    "llms": 0.75,
    "fine-tuning": 0.75,
    "finetuning": 0.75,
    "lora": 0.65,
    "qlora": 0.65,
    "peft": 0.65,
    "nlp": 0.75,
    "transformers": 0.65,
    "sentence-transformers": 0.75,
    "xgboost": 0.5,
    "learning to rank": 0.9,
    "ltr": 0.6,
    "mlops": 0.55,
    "model serving": 0.55,
    "inference": 0.45,
}

PRODUCT_TERMS = {
    "production": 1.0,
    "deployed": 0.75,
    "real users": 1.0,
    "user-facing": 0.9,
    "scale": 0.5,
    "latency": 0.45,
    "monitoring": 0.4,
    "shipped": 0.75,
    "owned": 0.45,
    "pm": 0.35,
    "product": 0.55,
}

WEAK_AI_TERMS = {
    "chatgpt",
    "prompt",
    "langchain",
    "tutorial",
    "productivity",
    "content creation",
}

CV_SPEECH_TERMS = {
    "computer vision",
    "image classification",
    "object detection",
    "speech recognition",
    "tts",
    "robotics",
}


@dataclass(frozen=True)
class CandidateResult:
    candidate_id: str
    score: float
    reasoning: str
    breakdown: dict[str, float]


def text_contains(text: str, term: str) -> bool:
    if "/" in term or "-" in term or " " in term:
        return term in text
    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def count_weighted_terms(text: str, terms: dict[str, float]) -> float:
    return sum(weight for term, weight in terms.items() if text_contains(text, term))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def load_candidates(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def candidate_text(candidate: dict[str, Any]) -> tuple[str, str, str]:
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    profile_parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
        profile.get("current_title", ""),
        profile.get("current_industry", ""),
    ]
    career_parts: list[str] = []
    for role in career:
        career_parts.extend(
            [
                role.get("title", ""),
                role.get("industry", ""),
                role.get("description", ""),
            ]
        )
    skill_parts = [skill.get("name", "") for skill in skills]
    return (
        " ".join(profile_parts).lower(),
        " ".join(career_parts).lower(),
        " ".join(skill_parts).lower(),
    )


def weighted_skill_score(candidate: dict[str, Any], desired_terms: set[str]) -> float:
    proficiency_weight = {
        "beginner": 0.25,
        "intermediate": 0.55,
        "advanced": 0.8,
        "expert": 1.0,
    }
    score = 0.0
    for skill in candidate.get("skills", []):
        name = str(skill.get("name", "")).lower()
        if not any(term in name for term in desired_terms):
            continue
        prof = proficiency_weight.get(skill.get("proficiency"), 0.35)
        duration = clamp(safe_float(skill.get("duration_months")) / 48.0)
        endorsements = clamp(math.log1p(safe_float(skill.get("endorsements"))) / math.log(61))
        score += 0.55 * prof + 0.3 * duration + 0.15 * endorsements
    return score


def score_behavior(signals: dict[str, Any]) -> float:
    last_active = parse_date(signals.get("last_active_date"))
    if last_active:
        days_inactive = max(0, (REFERENCE_DATE - last_active).days)
        recency = clamp(1.0 - days_inactive / 180.0)
    else:
        recency = 0.0

    response_rate = clamp(safe_float(signals.get("recruiter_response_rate")))
    response_speed = clamp(1.0 - safe_float(signals.get("avg_response_time_hours"), 240.0) / 240.0)
    profile_complete = clamp(safe_float(signals.get("profile_completeness_score")) / 100.0)
    open_to_work = 1.0 if signals.get("open_to_work_flag") else 0.0
    interview = clamp(safe_float(signals.get("interview_completion_rate")))
    offer_accept = safe_float(signals.get("offer_acceptance_rate"), -1.0)
    offer = 0.5 if offer_accept < 0 else clamp(offer_accept)
    github = safe_float(signals.get("github_activity_score"), -1.0)
    github_score = 0.35 if github < 0 else clamp(github / 100.0)
    saved = clamp(math.log1p(safe_float(signals.get("saved_by_recruiters_30d"))) / math.log(16))
    verified = (
        0.34 * bool(signals.get("verified_email"))
        + 0.33 * bool(signals.get("verified_phone"))
        + 0.33 * bool(signals.get("linkedin_connected"))
    )

    return (
        0.18 * recency
        + 0.17 * response_rate
        + 0.1 * response_speed
        + 0.13 * open_to_work
        + 0.09 * profile_complete
        + 0.11 * interview
        + 0.06 * offer
        + 0.08 * github_score
        + 0.04 * saved
        + 0.04 * verified
    )


def score_logistics(candidate: dict[str, Any]) -> float:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    location = str(profile.get("location", "")).lower()
    country = str(profile.get("country", "")).lower()
    notice = safe_float(signals.get("notice_period_days"), 180.0)

    if country == "india":
        if "pune" in location or "noida" in location:
            location_score = 1.0
        elif any(city in location for city in ["delhi", "gurgaon", "gurugram", "mumbai", "hyderabad"]):
            location_score = 0.8
        elif signals.get("willing_to_relocate"):
            location_score = 0.7
        else:
            location_score = 0.3
    else:
        if signals.get("willing_to_relocate"):
            location_score = 0.2
        else:
            location_score = 0.0

    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.7
    elif notice <= 90:
        notice_score = 0.4
    else:
        notice_score = 0.1

    work_mode = signals.get("preferred_work_mode")
    mode_score = {"hybrid": 1.0, "flexible": 0.85, "onsite": 0.75, "remote": 0.45}.get(work_mode, 0.5)

    salary = signals.get("expected_salary_range_inr_lpa", {})
    salary_mid = (safe_float(salary.get("min")) + safe_float(salary.get("max"))) / 2.0
    salary_score = 0.75 if 20 <= salary_mid <= 65 else 0.55
    if salary_mid and salary_mid < 12:
        salary_score = 0.45
    if salary_mid > 90:
        salary_score = 0.35

    return 0.48 * location_score + 0.28 * notice_score + 0.14 * mode_score + 0.1 * salary_score


def consulting_only(candidate: dict[str, Any]) -> bool:
    career = candidate.get("career_history", [])
    if not career:
        return False
    companies = {str(role.get("company", "")).lower() for role in career}
    industries = {str(role.get("industry", "")).lower() for role in career}
    service_roles = sum(
        1
        for role in career
        if str(role.get("company", "")).lower() in CONSULTING_COMPANIES
        or str(role.get("industry", "")).lower() in {"it services", "consulting"}
    )
    return service_roles == len(career) and not (industries & PRODUCT_INDUSTRIES) and bool(companies)


def check_is_honeypot(candidate: dict[str, Any]) -> bool:
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    expert_zero_low = sum(
        1
        for skill in skills
        if skill.get("proficiency") == "expert" and safe_float(skill.get("duration_months")) <= 1
    )
    if expert_zero_low >= 3:
        return True

    years_exp = safe_float(profile.get("years_of_experience"))
    for role in career:
        dur_months = safe_float(role.get("duration_months"))
        if dur_months / 12.0 > years_exp + 0.5:
            return True

    for skill in skills:
        dur_months = safe_float(skill.get("duration_months"))
        if dur_months / 12.0 > years_exp + 2.0:
            return True

    summary = profile.get("summary", "").lower()
    for role in career:
        desc = role.get("description", "").lower()
        comp = role.get("company", "").lower()
        full_text = f"{comp} {desc} {summary}"

        founding_year = None
        match = re.search(r"founded\s+(?:in\s+)?(\d{4})", full_text)
        if match:
            founding_year = int(match.group(1))
        else:
            match_ago = re.search(r"founded\s+(\d+)\s+years\s+ago", full_text)
            if match_ago:
                founding_year = 2026 - int(match_ago.group(1))

        if founding_year:
            start_date_str = role.get("start_date")
            if start_date_str:
                try:
                    start_yr = int(start_date_str.split("-")[0])
                    if start_yr < founding_year:
                        return True
                except (ValueError, IndexError):
                    pass

    return False


def is_academic_only(candidate: dict[str, Any]) -> bool:
    career = candidate.get("career_history", [])
    if not career:
        return False

    academic_keywords = {"university", "college", "institute of technology", "lab", "laboratory", "academia", "research center"}
    academic_roles = 0

    for role in career:
        company = str(role.get("company", "")).lower()
        desc = str(role.get("description", "")).lower()
        title = str(role.get("title", "")).lower()

        is_acad = any(word in company for word in academic_keywords) or any(word in title for word in ["postdoc", "postdoctoral", "phd scholar", "academic researcher"])
        has_prod = any(word in desc for word in ["production", "shipping", "shipped", "deployed", "users", "commercial"])

        if is_acad and not has_prod:
            academic_roles += 1

    return academic_roles == len(career)


def is_langchain_only(candidate: dict[str, Any]) -> bool:
    skills = candidate.get("skills", [])
    has_wrapper = False
    has_foundations = False

    wrapper_keywords = {"langchain", "chatgpt", "prompt engineering", "openai", "claude"}
    foundation_keywords = {"nlp", "machine learning", "information retrieval", "scikit-learn", "tensorflow", "pytorch", "embeddings", "vector search", "search", "recommendation"}

    for skill in skills:
        name = str(skill.get("name", "")).lower()
        dur = safe_float(skill.get("duration_months"))

        if any(kw in name for kw in wrapper_keywords):
            if dur <= 12:
                has_wrapper = True
        if any(kw in name for kw in foundation_keywords):
            if dur > 12:
                has_foundations = True

    return has_wrapper and not has_foundations


def is_non_coding_manager(candidate: dict[str, Any]) -> bool:
    career = candidate.get("career_history", [])
    if not career:
        return False

    current_role = None
    for role in career:
        if role.get("is_current") or role.get("end_date") is None:
            current_role = role
            break

    if not current_role:
        return False

    title = str(current_role.get("title", "")).lower()
    desc = str(current_role.get("description", "")).lower()
    dur = safe_float(current_role.get("duration_months"))

    if dur >= 18:
        is_manager_title = any(word in title for word in ["manager", "architect", "director", "tech lead", "lead engineer"]) and not any(word in title for word in ["developer", "programmer", "coder", "hands-on"])
        has_coding_sigs = any(word in desc for word in ["wrote", "coded", "implemented", "developed", "shipped", "built", "python", "programming", "coding", "hands-on"])
        has_mgmt_sigs = any(word in desc for word in ["managed", "led", "architected", "supervised", "strategy", "roadmap", "hired", "budget"])

        if is_manager_title and has_mgmt_sigs and not has_coding_sigs:
            return True

    return False


def score_candidate(candidate: dict[str, Any]) -> CandidateResult:
    if check_is_honeypot(candidate):
        return CandidateResult(
            candidate_id=candidate["candidate_id"],
            score=0.0,
            reasoning="Disqualified: Profile contains logical anomalies and date contradictions (suspected honeypot).",
            breakdown={
                "career": 0.0,
                "skills": 0.0,
                "title": 0.0,
                "experience": 0.0,
                "product": 0.0,
                "evaluation": 0.0,
                "behavior": 0.0,
                "logistics": 0.0,
                "penalty": 1.0,
            }
        )

    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    profile_text, career_text, skill_text = candidate_text(candidate)
    full_text = f"{profile_text} {career_text} {skill_text}"
    title = str(profile.get("current_title", "")).lower()
    years = safe_float(profile.get("years_of_experience"))
    career = candidate.get("career_history", [])

    experience_score = clamp(1.0 - abs(years - 7.0) / 7.0)
    if 5.0 <= years <= 9.0:
        experience_score = max(experience_score, 0.92)
    elif 4.0 <= years < 5.0 or 9.0 < years <= 11.0:
        experience_score = max(experience_score, 0.7)

    title_score = 0.0
    if any(term in title for term in TECH_TITLES):
        title_score += 0.7
    if any(term in title for term in ("ai", "machine learning", "ml", "data scientist")):
        title_score += 0.15

    if "senior" in title or "lead" in title or "principal" in title:
        title_score += 0.15
    if any(term in title for term in NON_TECH_TITLES):
        title_score -= 0.35
    title_score = clamp(title_score)

    must_have = MUST_HAVE_TERMS
    ml_terms = ML_TERMS

    must_career = count_weighted_terms(career_text, must_have)
    vector_career = count_weighted_terms(career_text, VECTOR_TERMS)
    ml_career = count_weighted_terms(career_text, ml_terms)
    product_career = count_weighted_terms(career_text, PRODUCT_TERMS)

    desired_skill_terms = {
        "retrieval", "ranking", "search", "embedding", "faiss", "milvus", "pinecone",
        "qdrant", "weaviate", "elasticsearch", "opensearch", "python", "nlp", "lora",
        "llm", "xgboost", "mlops"
    }

    skill_depth = weighted_skill_score(candidate, desired_skill_terms)
    assessments = signals.get("skill_assessment_scores") or {}
    assessment_hits = 0.0
    for name, score in assessments.items():
        lowered = str(name).lower()
        if any(term in lowered for term in desired_skill_terms):
            assessment_hits += clamp(safe_float(score) / 100.0)

    career_evidence = clamp((must_career + 0.9 * vector_career + 0.55 * ml_career) / 7.5)
    skill_evidence = clamp((skill_depth + 0.35 * assessment_hits) / 5.0)
    product_evidence = clamp(product_career / 3.5)

    product_industry = str(profile.get("current_industry", "")).lower() in PRODUCT_INDUSTRIES
    product_history = any(str(role.get("industry", "")).lower() in PRODUCT_INDUSTRIES for role in career)
    product_company_score = 0.35 + 0.35 * product_industry + 0.3 * product_history

    evaluation_score = clamp(count_weighted_terms(career_text, {
        "ndcg": 1.0,
        "mrr": 1.0,
        "map": 0.9,
        "a/b": 0.8,
        "ab test": 0.8,
        "offline benchmark": 0.8,
        "evaluation": 0.55,
        "relevance": 0.45,
    }) / 2.2)

    behavior = score_behavior(signals)
    logistics = score_logistics(candidate)

    penalty = 0.0
    if consulting_only(candidate):
        penalty += 0.16
    if any(term in full_text for term in WEAK_AI_TERMS) and career_evidence < 0.35:
        penalty += 0.1
    if any(term in skill_text for term in CV_SPEECH_TERMS) and not any(
        term in career_text for term in ("retrieval", "ranking", "search", "nlp", "recommend")
    ):
        penalty += 0.08
    if skill_evidence > 0.65 and career_evidence < 0.22:
        penalty += 0.2
    if title_score < 0.25 and career_evidence < 0.25:
        penalty += 0.18

    expert_zero_duration = sum(
        1
        for skill in candidate.get("skills", [])
        if skill.get("proficiency") == "expert" and safe_float(skill.get("duration_months")) <= 1
    )
    if expert_zero_duration >= 3:
        penalty += 0.25

    short_roles = [safe_float(role.get("duration_months")) for role in career if safe_float(role.get("duration_months")) > 0]
    if len(short_roles) >= 4 and sum(short_roles) / len(short_roles) < 18:
        penalty += 0.07

    last_active = parse_date(signals.get("last_active_date"))
    if last_active and (REFERENCE_DATE - last_active).days > 180:
        penalty += 0.08
    if safe_float(signals.get("recruiter_response_rate")) < 0.12:
        penalty += 0.06
    if safe_float(signals.get("notice_period_days")) >= 120:
        penalty += 0.05
    if str(profile.get("country", "")).lower() != "india":
        penalty += 0.05 if signals.get("willing_to_relocate") else 0.12

    if is_academic_only(candidate):
        penalty += 0.35
    if is_langchain_only(candidate):
        penalty += 0.25
    if is_non_coding_manager(candidate):
        penalty += 0.20

    base = (
        0.22 * career_evidence
        + 0.14 * skill_evidence
        + 0.11 * title_score
        + 0.1 * experience_score
        + 0.1 * product_evidence
        + 0.08 * evaluation_score
        + 0.07 * product_company_score
        + 0.1 * behavior
        + 0.08 * logistics
    )
    score = clamp(base - penalty)

    breakdown = {
        "career": round(career_evidence, 4),
        "skills": round(skill_evidence, 4),
        "title": round(title_score, 4),
        "experience": round(experience_score, 4),
        "product": round(product_evidence, 4),
        "evaluation": round(evaluation_score, 4),
        "behavior": round(behavior, 4),
        "logistics": round(logistics, 4),
        "penalty": round(penalty, 4),
    }
    return CandidateResult(
        candidate_id=candidate["candidate_id"],
        score=round(score, 6),
        reasoning=build_reasoning(candidate, breakdown),
        breakdown=breakdown,
    )


def strongest_skills(candidate: dict[str, Any], limit: int = 4) -> list[str]:
    proficiency_rank = {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}
    ranked = sorted(
        candidate.get("skills", []),
        key=lambda skill: (
            proficiency_rank.get(skill.get("proficiency"), 0),
            safe_float(skill.get("duration_months")),
            safe_float(skill.get("endorsements")),
        ),
        reverse=True,
    )
    return [str(skill.get("name")) for skill in ranked[:limit] if skill.get("name")]


def build_reasoning(candidate: dict[str, Any], breakdown: dict[str, float]) -> str:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    title = profile.get("current_title", "Candidate")
    years = safe_float(profile.get("years_of_experience"))
    location = profile.get("location", "unknown location")
    skills = strongest_skills(candidate)
    skill_text = ", ".join(skills[:3]) if skills else "relevant technical skills"
    response = safe_float(signals.get("recruiter_response_rate"))
    notice = safe_float(signals.get("notice_period_days"))
    open_text = "open to work" if signals.get("open_to_work_flag") else "not marked open to work"

    strengths = []
    if breakdown["career"] >= 0.65:
        strengths.append("strong career evidence for retrieval/ranking systems")
    elif breakdown["career"] >= 0.35:
        strengths.append("some career evidence for search or ML systems")
    if breakdown["product"] >= 0.5 or breakdown["evaluation"] >= 0.5:
        strengths.append("signals around production shipping or evaluation")
    if breakdown["behavior"] >= 0.6:
        strengths.append("healthy platform engagement")
    if not strengths:
        strengths.append("adjacent technical signals")

    concerns = []
    if consulting_only(candidate):
        concerns.append("consulting-heavy history")
    if notice >= 120:
        concerns.append(f"{int(notice)} day notice")
    if response < 0.18:
        concerns.append(f"low recruiter response rate ({response:.2f})")
    if not signals.get("open_to_work_flag"):
        concerns.append("availability is weaker")

    sentence = (
        f"{title} with {years:.1f} years in {location}; strongest visible skills include {skill_text}. "
        f"Fit is driven by {', '.join(strengths)}; {open_text}, response rate {response:.2f}, notice {int(notice)} days."
    )
    if concerns:
        sentence += f" Concern: {', '.join(concerns[:2])}."
    return sentence


def rank_candidates(candidates_path: str | Path, top_k: int = 100) -> list[CandidateResult]:
    heap: list[tuple[float, str, CandidateResult]] = []
    for candidate in load_candidates(candidates_path):
        result = score_candidate(candidate)
        item = (result.score, _reverse_id_key(result.candidate_id), result)
        if len(heap) < top_k:
            heapq.heappush(heap, item)
        else:
            if item > heap[0]:
                heapq.heapreplace(heap, item)
    results = [item[2] for item in heap]
    results.sort(key=lambda result: (-result.score, result.candidate_id))
    return results


def _reverse_id_key(candidate_id: str) -> str:
    return "".join(chr(255 - ord(char)) for char in candidate_id)


def write_submission(results: list[CandidateResult], out_path: str | Path) -> None:
    with Path(out_path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, result in enumerate(results, start=1):
            writer.writerow([result.candidate_id, rank, f"{result.score:.6f}", result.reasoning])
