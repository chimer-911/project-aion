"""
AION OMEGA — Configuration (Final v2)
Every hyperparameter for the entire system.
"""
import numpy as np

# ============================================================
#  WORLD
# ============================================================
WORLD_W = 800
WORLD_H = 600
FOOD_INITIAL = 50
HAZARD_INITIAL = 4
FOOD_ENERGY_BERRY = 30.0
FOOD_ENERGY_RICH = 50.0
HAZARD_DAMAGE = 10.0
FOOD_SMELL_RADIUS = 80.0
HAZARD_SMELL_RADIUS = 60.0
FOOD_MIN = 20

# Lenia
LENIA_W = 128
LENIA_H = 96
LENIA_DT = 0.1
LENIA_R = 10
LENIA_MU = 0.15
LENIA_SIGMA = 0.017
LENIA_UPDATE_INTERVAL = 3

# Day/Night
DAY_LENGTH = 600
NIGHT_MOVE_PENALTY = 1.5
NIGHT_SMELL_PENALTY = 0.6

# Pheromone field
PHEROMONE_W = 100
PHEROMONE_H = 75
PHEROMONE_DECAY = 0.97

# ============================================================
#  ORGANISM BODY
# ============================================================
N_SEGMENTS = 5
SEGMENT_RADIUS = 4.0
SEGMENT_SPACING = 6.0
MOVE_SPEED = 2.0
TURN_SPEED = 0.15
ENERGY_INITIAL = 200.0
ENERGY_MAX = 200.0
ENERGY_MOVE_COST = 0.04
ENERGY_IDLE_COST = 0.01
ENERGY_GESTATION_COST = 0.03
SENSOR_RANGE = 100.0
N_CHEMO_RAYS = 12
N_HAZARD_RAYS = 6
COLLISION_RADIUS = 8.0

# ============================================================
#  BRAIN — 102 Izhikevich Neurons
# ============================================================
N_NEURONS = 102

# Region definitions: (start, end) — end is exclusive
R_CHEMO = (0, 12)        # 12 chemosensory
R_HAZARD = (12, 18)      # 6 hazard sense
R_MECHANO = (18, 22)     # 4 mechanosensory
R_PROPRIO = (22, 30)     # 8 proprioceptive (incl arousal #28, gestation #29)
R_INTER = (30, 58)       # 28 interneurons
R_MOTOR = (58, 78)       # 20 motor (5 per action)
R_REWARD = (78, 82)      # 4 reward/dopamine
R_PAIN = (82, 86)        # 4 pain/aversion
R_MATE_SIG = (86, 92)    # 6 mating signal output
R_SELF = (92, 102)       # 10 self-model

REGIONS = {
    'chemo': R_CHEMO, 'hazard': R_HAZARD, 'mechano': R_MECHANO,
    'proprio': R_PROPRIO, 'inter': R_INTER, 'motor': R_MOTOR,
    'reward': R_REWARD, 'pain': R_PAIN, 'mate_sig': R_MATE_SIG,
    'self': R_SELF,
}

MOTOR_START = 58
NEURONS_PER_ACTION = 5
N_ACTIONS = 4
N_SENSORY = 30  # first 30 neurons are sensory input

# Izhikevich types: (a, b, c, d)
IZH_RS = (0.02, 0.2, -65.0, 8.0)
IZH_FS = (0.1, 0.2, -65.0, 2.0)
IZH_IB = (0.02, 0.2, -55.0, 4.0)
IZH_CH = (0.02, 0.2, -50.0, 2.0)
IZH_TYPES = [IZH_RS, IZH_FS, IZH_IB, IZH_CH]

# STDP
STDP_TAU_PLUS = 20.0
STDP_TAU_MINUS = 20.0
STDP_A_PLUS = 0.01
STDP_A_MINUS = 0.012
ELIGIBILITY_DECAY = 0.995
DOPAMINE_DECAY = 0.95
W_MAX = 5.0
W_MIN = -5.0
NOISE_STD = 2.0

# ============================================================
#  AROUSAL & REPRODUCTION
# ============================================================
MATURITY_AGE = 200
AROUSAL_RISE_RATE = 0.002
AROUSAL_DECAY = 0.997
MATING_COOLDOWN = 100
COERCION_COOLDOWN_VICTIM = 150

# Mutual mating
MUTUAL_AROUSAL_THRESH = 0.6
MUTUAL_DISTANCE = 15.0
MUTUAL_ENERGY_COST = 40.0
MUTUAL_DOPAMINE = 0.4
MUTUAL_MATE_SIGNAL_THRESH = 2  # spikes per 20 ticks

# Coercion
COERCE_AROUSAL_THRESH = 0.8
COERCE_ENERGY_RATIO = 1.5
COERCE_DISTANCE = 10.0
COERCE_AGGRESSOR_COST = 50.0
COERCE_VICTIM_COST = 30.0
COERCE_DOPAMINE_AGGRESSOR = 0.2
COERCE_PAIN_VICTIM = 0.3
COERCE_MUTATION_MULTIPLIER = 2.0

# Parthenogenesis
PARTHENO_ENERGY_THRESH = 170.0
PARTHENO_ISOLATION_TICKS = 300
PARTHENO_ISOLATION_DIST = 100.0
PARTHENO_COST = 60.0
PARTHENO_MUTATION_MULT = 1.5

# Gestation
GESTATION_TICKS = 50
GESTATION_SPEED_MULT = 0.7
OFFSPRING_ENERGY = 50.0

# ============================================================
#  EVOLUTION (NEAT-inspired)
# ============================================================
POP_INITIAL = 20
POP_MAX = 40
MUT_WEIGHT_PERTURB = 0.8
MUT_WEIGHT_RANDOM = 0.1
MUT_ADD_CONN = 0.08
MUT_DEL_CONN = 0.04
MUT_ADD_NODE = 0.03
MUT_NEURON_TYPE = 0.02
MUT_REENABLE = 0.05
MUT_WEIGHT_STD = 0.3
SPECIES_DIST_THRESH = 3.0
SPECIES_C1 = 1.0
SPECIES_C2 = 1.0
SPECIES_C3 = 0.4

# ============================================================
#  CONSCIOUSNESS METRICS
# ============================================================
PHI_SAMPLE = 16
PHI_INTERVAL = 50
PHI_PARTITIONS = 500
CRITICALITY_WINDOW = 200

# ============================================================
#  VISUALIZATION
# ============================================================
SCREEN_W = 1500
SCREEN_H = 900
WORLD_PANEL_W = 850
WORLD_PANEL_H = 850
DASH_X = 860
DASH_W = 630
FPS = 30
FONT_SM = 11
FONT_MD = 14
FONT_LG = 18

C_BG = (10, 12, 18)
C_WORLD_BG = (12, 20, 16)
C_FOOD = (50, 220, 80)
C_FOOD_RICH = (60, 220, 220)
C_HAZARD = (220, 50, 40)
C_WALL = (80, 80, 90)
C_TEXT = (190, 200, 210)
C_DIM = (90, 100, 110)
C_PANEL = (18, 20, 28)
C_BORDER = (40, 45, 60)
C_DOPAMINE_POS = (80, 220, 80)
C_DOPAMINE_NEG = (220, 60, 60)
C_AROUSAL = (220, 100, 220)

REGION_COLORS = {
    'chemo': (80, 200, 255), 'hazard': (255, 140, 80),
    'mechano': (255, 200, 80), 'proprio': (200, 150, 255),
    'inter': (150, 255, 150), 'motor': (255, 100, 100),
    'reward': (255, 255, 100), 'pain': (255, 60, 60),
    'mate_sig': (255, 150, 220), 'self': (220, 180, 255),
}

LINEAGE_COLORS = [
    (255,100,100),(100,255,100),(100,100,255),(255,255,100),
    (255,100,255),(100,255,255),(255,180,100),(180,100,255),
    (100,255,180),(255,150,150),(150,255,150),(150,150,255),
    (200,200,100),(200,100,200),(100,200,200),(255,200,150),
    (200,150,255),(150,255,200),(220,180,140),(140,220,180),
]

MOTOR_DECODE_INTERVAL = 4
MATE_SIGNAL_WINDOW = 20
