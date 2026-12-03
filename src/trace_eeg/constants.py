"""Fixed inference dimensions and the published six-route order."""

ROUTES = ("A", "E", "M", "T", "C", "R")
DOMAIN_LOW = 0.05
DOMAIN_HIGH = 20.95
DEGREE = 31

OPENBMI_CHANNELS = (
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
)
OPENBMI_NUM_CHANNELS = len(OPENBMI_CHANNELS)
WINDOW_SAMPLES = 1000
TOPOLOGY_INIT_SEED = 2_026_081_901
