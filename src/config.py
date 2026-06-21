from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_NAME = "Wix/WixQA"
CORPUS_CONFIG = "wix_kb_corpus"
QA_CONFIG = "wixqa_simulated"
DATASET_SPLIT = "train"

EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

DEFAULT_TOP_K_VALUES = [1, 3, 5, 10]
DEFAULT_HYBRID_BM25_WEIGHT = 0.5
DEFAULT_HYBRID_DENSE_WEIGHT = 0.5

