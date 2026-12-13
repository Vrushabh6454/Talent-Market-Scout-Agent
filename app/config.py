"""Configuration constants, thresholds, country rules, and skill aliases."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# Graph & pipeline thresholds
MIN_RELEVANT_POSTINGS = 20
TARGET_POSTINGS = 150
HARD_CAP_POSTINGS = 300
BATCH_SIZE = 40
MIN_SALARIES_FOR_BAND = 5
MAX_CLARIFY_ROUNDS = 2
MAX_BROADEN_RETRIES = 2
MAX_FETCH_TOOL_CALLS = 8
MAX_BATCH_CONCURRENCY = 2

# Adzuna API settings
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
ADZUNA_TIMEOUT_SECONDS = 15.0
ADZUNA_MIN_INTERVAL_SECONDS = 0.5
ADZUNA_MAX_RETRIES = 3
ADZUNA_RESULTS_PER_PAGE = 50


@dataclass(frozen=True)
class CountrySalaryRule:
    """Local currency and annualization thresholds for an Adzuna country."""

    currency: str
    hourly_max: float
    monthly_max: float
    plausible_annual_min: float
    plausible_annual_max: float


COUNTRY_SALARY_RULES: dict[str, CountrySalaryRule] = {
    "in": CountrySalaryRule("INR", hourly_max=5_000, monthly_max=150_000, plausible_annual_min=120_000, plausible_annual_max=30_000_000),
    "us": CountrySalaryRule("USD", hourly_max=300, monthly_max=15_000, plausible_annual_min=15_000, plausible_annual_max=1_000_000),
    "gb": CountrySalaryRule("GBP", hourly_max=250, monthly_max=12_000, plausible_annual_min=12_000, plausible_annual_max=800_000),
    "ca": CountrySalaryRule("CAD", hourly_max=300, monthly_max=15_000, plausible_annual_min=18_000, plausible_annual_max=1_000_000),
    "au": CountrySalaryRule("AUD", hourly_max=350, monthly_max=18_000, plausible_annual_min=20_000, plausible_annual_max=1_200_000),
    "de": CountrySalaryRule("EUR", hourly_max=250, monthly_max=12_000, plausible_annual_min=15_000, plausible_annual_max=800_000),
    "fr": CountrySalaryRule("EUR", hourly_max=250, monthly_max=12_000, plausible_annual_min=15_000, plausible_annual_max=800_000),
    "nl": CountrySalaryRule("EUR", hourly_max=250, monthly_max=12_000, plausible_annual_min=15_000, plausible_annual_max=800_000),
    "at": CountrySalaryRule("EUR", hourly_max=250, monthly_max=12_000, plausible_annual_min=15_000, plausible_annual_max=800_000),
    "es": CountrySalaryRule("EUR", hourly_max=200, monthly_max=10_000, plausible_annual_min=12_000, plausible_annual_max=600_000),
    "it": CountrySalaryRule("EUR", hourly_max=200, monthly_max=10_000, plausible_annual_min=12_000, plausible_annual_max=600_000),
    "sg": CountrySalaryRule("SGD", hourly_max=300, monthly_max=15_000, plausible_annual_min=18_000, plausible_annual_max=1_000_000),
    "nz": CountrySalaryRule("NZD", hourly_max=300, monthly_max=15_000, plausible_annual_min=20_000, plausible_annual_max=900_000),
    "br": CountrySalaryRule("BRL", hourly_max=500, monthly_max=25_000, plausible_annual_min=15_000, plausible_annual_max=2_000_000),
    "pl": CountrySalaryRule("PLN", hourly_max=500, monthly_max=30_000, plausible_annual_min=24_000, plausible_annual_max=2_000_000),
    "za": CountrySalaryRule("ZAR", hourly_max=2_000, monthly_max=100_000, plausible_annual_min=60_000, plausible_annual_max=8_000_000),
}

DEFAULT_SALARY_RULE = CountrySalaryRule(
    currency="USD",
    hourly_max=300,
    monthly_max=15_000,
    plausible_annual_min=15_000,
    plausible_annual_max=1_000_000,
)

# Canonical skill alias map (keys must be lowercase)
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "sql": "SQL",
    "tsql": "SQL",
    "t-sql": "SQL",
    "pl/sql": "SQL",
    "nosql": "NoSQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "python": "Python",
    "python3": "Python",
    "py": "Python",
    "r": "R",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "golang": "Go",
    "go": "Go",
    "c#": "C#",
    "csharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
    "linux": "Linux",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "kafka": "Apache Kafka",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "dbt": "dbt",
    "etl": "ETL",
    "elt": "ETL",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "pandas": "pandas",
    "numpy": "NumPy",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "llm": "LLMs",
    "llms": "LLMs",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "statistics": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
}


@dataclass(frozen=True)
class Settings:
    """Runtime credentials and model settings loaded from environment variables."""

    adzuna_app_id: str
    adzuna_app_key: str
    llm_provider: str
    llm_model: str
    llm_fallback_model: str
    llm_api_key: str


def get_settings() -> Settings:
    """Read current environment settings (safe to call in tests after monkeypatching)."""
    load_dotenv(override=False)
    return Settings(
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "google_genai").strip() or "google_genai",
        llm_model=os.getenv("LLM_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash",
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
    )
