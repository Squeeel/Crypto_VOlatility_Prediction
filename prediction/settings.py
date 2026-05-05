from pathlib import Path

ROOT = Path(__file__).parent.parent

DATA_DIR   = ROOT / "Data"
MODEL_DIR  = ROOT / "modeles"
OUTPUT_DIR = ROOT / "resultats"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PAIRS       = ["BTCUSDT", "ETHUSDT"]
N_TARGETS   = len(PAIRS)
TARGET_COLS = [f"{p}_vol_cible_bps" for p in PAIRS]

# Features qui restent telles quelles (déjà bornées [-1,+1] ou z-scorées en rolling).
# Tout le reste passe par RobustScaler (médiane + IQR) calé sur le train.
PASSTHROUGH_PATTERNS = (
    "_taker_buy_ratio", "_mfi_centered", "_position_range_1d",
    "_zscore_",
    "btceth_return_corr_", "btceth_leadlag_", "btceth_vol_rank_",
    "minute_of_day_", "day_of_week_", "is_weekend",
)


def split_feature_groups(feature_cols: list[str]) -> tuple[list[str], list[str]]:
    """Sépare les features en (passthrough, à standardiser).
    Pour comprendre l'attribution : ouvrir PASSTHROUGH_PATTERNS ci-dessus.
    """
    passthrough = [c for c in feature_cols if any(p in c for p in PASSTHROUGH_PATTERNS)]
    to_scale    = [c for c in feature_cols if c not in passthrough]
    return passthrough, to_scale

CONTEXT_LENGTH          = 252
BATCH_SIZE              = 512
HIDDEN_SIZE             = 128
DROPOUT_LSTM            = 0.2
DROPOUT_MLP             = 0.5
LEARNING_RATE           = 1e-3
EPOCHS                  = 100
EARLY_STOPPING_PATIENCE = 10

N_TRIALS        = 50
N_EPOCHS_OPTUNA = 50

SEED = 42

DEBUG = False 
