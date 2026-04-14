"""Default hyperparameters and paths for the LOO classification pipeline."""
from pathlib import Path

# ---- Data ----
DATA_DIR = Path(
    '/hpc/group/tdunn/Bryan_Rigs/BigOpenField/2504_mir_loader/'
    'dataset_paper/data_sum_for_yuxuan'
)
SESSION_INDEX = 6  # which session in manifest['sessions'] to use

# ---- Sequence construction ----
SEQ_LEN = 200
STRIDE = 10          # overlap stride used for training sequence augmentation

# ---- LOO cross-validation ----
TEST_CLIP_FRAMES = 200
BUFFER_FRAMES = 400

# ---- Training ----
EPOCHS_PER_FOLD = 10
BATCH_SIZE = 256
LR = 1e-3
HIDDEN_SIZE = 128    # LSTM hidden size (ignored for linear model)

# ---- Evaluation ----
N_PERMUTATIONS = 200
N_PERM_CLASS = 200

# ---- Roll test (negative control) ----
# If enabled, labels are circularly shifted by ROLL_SHIFT frames before training.
# A properly working model should collapse to chance level under this shift.
ROLL_SHIFT = 5000

# ---- Model choice ----
# One of: "lstm", "linear"
DEFAULT_MODEL = "lstm"
