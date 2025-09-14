"""
Configuration settings for the Financial Q&A System
"""


COMPANY_CIKS = {
    "GOOGL": "1652044",
    "MSFT": "789019", 
    "NVDA": "1045810"
}


YEARS = [2022, 2023, 2024]


SEC_BASE_URL = "https://www.sec.gov/Archives/edgar/data"


CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


TOP_K = 5


EMBEDDING_MODEL = "all-MiniLM-L6-v2"


LLM_MODEL = "gpt-3.5-turbo"
MAX_TOKENS = 1000
TEMPERATURE = 0.1

