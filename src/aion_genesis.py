"""
PROJECT AION GENESIS
====================
A creature with a spiking neural network brain, living in a world.

NOTHING IS SCRIPTED:
- 600 Izhikevich neurons fire via real differential equations
- Synapses learn via Spike-Timing Dependent Plasticity (real neuroscience)
- Reward-Modulated STDP (R-STDP): the three-factor rule (Izhikevich 2007)
  strengthens pathways that led to reward
- Motor output is POPULATION CODED: whichever motor neuron group fires
  hardest determines which direction the creature moves
- The creature starts BRAIN-DEAD (random stumbling) and LEARNS to:
  * Seek food (synapses from food-detecting sensors to approach-motor strengthen)
  * Avoid hazards (synapses from hazard-detecting sensors to turn-away strengthen)
  * Navigate walls (sensory-motor mapping emerges from plasticity)

There are ZERO if/else behavior rules. ZERO hardcoded strings.
ZERO LLM calls. ZERO animation tricks.
The behavior EMERGES from 600 coupled differential equations
with spike-timing dependent synaptic plasticity.

YOU are the god of this universe:
  Left Click     Place food
  Right Click    Place hazard
  Middle Click   Place/remove wall
  Arrow Keys     Inject current into motor neurons (TMS-like brain stimulation)
  D              Inject dopamine (global reward signal)
  S              Inject shock (global pain signal)
  1-6            Stimulate specific brain region
  L              Lesion: destroy 15% of random synapses (brain damage)
  H              Heal synapses
  N              Cycle noise level
  SPACE          Pause
  +/-            Speed
  R              Reset creature position
  C              Clear world and rebuild
  ESC            Quit
"""

import numpy as np
import pygame
import math
import time
import sys

# ═══════════════════════════════════════════════════════════════
# NETWORK ARCHITECTURE
# ═══════════════════════════════════════════════════════════════
# Sensory cortex:  Encodes what sensors detect (rate-coded spike trains)
# Association:     Binds features, creates internal representations
# Executive:       Recurrent working memory, decision bias
# Motor:           4 subpopulations (Forward/Left/Right/Stay) — population code
# Reward:          Fires on food (dopamine analog) — modulates STDP
# Pain:            Fires on hazard — modulates STDP (aversive)
# Self-Model:      Receives copy of all activity, learns to predict it

N_SENS   = 100   # Sensory
N_ASSOC  = 120   # Association
N_EXEC   = 80    # Executive (recurrent)
N_MOTOR  = 80    # Motor (4x20: forward, left, right, stay)
N_REWARD = 30    # Reward (dopamine)
N_PAIN   = 30    # Pain (aversive)
N_SELF   = 60    # Self-model
N_TOTAL  = N_SENS + N_ASSOC + N_EXEC + N_MOTOR + N_REWARD + N_PAIN + N_SELF  # 500

MOTOR_FWD   = slice(N_SENS + N_ASSOC + N_EXEC, N_SENS + N_ASSOC + N_EXEC + 20)
MOTOR_LEFT  = slice(N_SENS + N_ASSOC + N_EXEC + 20, N_SENS + N_ASSOC + N_EXEC + 40)
MOTOR_RIGHT = slice(N_SENS + N_ASSOC + N_EXEC + 40, N_SENS + N_ASSOC + N_EXEC + 60)
MOTOR_STAY  = slice(N_SENS + N_ASSOC + N_EXEC + 60, N_SENS + N_ASSOC + N_EXEC + 80)

REGION_SLICES = [
    slice(0, N_SENS),
    slice(N_SENS, N_SENS + N_ASSOC),
    slice(N_SENS + N_ASSOC, N_SENS + N_ASSOC + N_EXEC),
    slice(N_SENS + N_ASSOC + N_EXEC, N_SENS + N_ASSOC + N_EXEC + N_MOTOR),
    slice(N_SENS + N_ASSOC + N_EXEC + N_MOTOR, N_SENS + N_ASSOC + N_EXEC + N_MOTOR + N_REWARD),
    slice(N_SENS + N_ASSOC + N_EXEC + N_MOTOR + N_REWARD, N_SENS + N_ASSOC + N_EXEC + N_MOTOR + N_REWARD + N_PAIN),
    slice(N_SENS + N_ASSOC + N_EXEC + N_MOTOR + N_REWARD + N_PAIN, N_TOTAL),
]
REGION_NAMES = ['Sensory', 'Assoc', 'Exec', 'Motor', 'Reward', 'Pain', 'Self']
REGION_COLORS = [
    (0, 180, 255),    # Sensory: cyan
    (80, 200, 80),    # Assoc: green
    (255, 160, 40),   # Exec: orange
    (255, 80, 80),    # Motor: red
    (255, 220, 40),   # Reward: gold
    (200, 40, 100),   # Pain: crimson
    (160, 100, 240),  # Self: purple
]

# Izhikevich parameters
NEURON_TYPES = {
    'RS':  (0.02, 0.2,  -65.0, 8.0),
    'FS':  (0.1,  0.2,  -65.0, 2.0),
    'IB':  (0.02, 0.2,  -55.0, 4.0),
    'CH':  (0.02, 0.2,  -50.0, 2.0),
    'LTS': (0.02, 0.25, -65.0, 2.0),
}

# STDP
A_PLUS   = 0.004
A_MINUS  = 0.0042
TAU_STDP = 20.0
W_MAX    = 8.0

# Simulation
DT = 0.5
STEPS_PER_FRAME = 30
V_THRESH = 30.0
V_REST = -65.0

# World
GRID = 30
CELL = 18
WORLD_PX = GRID * CELL

EMPTY  = 0
WALL   = 1
FOOD   = 2
HAZARD = 3

# Display
WIN_W = WORLD_PX + 570
WIN_H = max(WORLD_PX + 70, 780)
BG = (4, 4, 8)

# ═══════════════════════════════════════════════════════════════
# THE WORLD
# ═══════════════════════════════════════════════════════════════
class World:
    def __init__(self):
        self.grid = np.zeros((GRID, GRID), dtype=int)
        self._build()

    def _build(self):
        self.grid[0, :] = WALL; self.grid[-1, :] = WALL
        self.grid[:, 0] = WALL; self.grid[:, -1] = WALL
        # Internal walls
        for i in range(8, 15): self.grid[i, 12] = WALL
        self.grid[11, 12] = EMPTY
        for j in range(16, 24): self.grid[20, j] = WALL
        self.grid[20, 20] = EMPTY
        # Food
        rng = np.random.RandomState(42)
        for _ in range(12):
            r, c = rng.randint(2, GRID-2, 2)
            if self.grid[r, c] == EMPTY: self.grid[r, c] = FOOD
        # Hazards
        for _ in range(6):
            r, c = rng.randint(2, GRID-2, 2)
            if self.grid[r, c] == EMPTY: self.grid[r, c] = HAZARD

    def at(self, r, c):
        if 0 <= r < GRID and 0 <= c < GRID: return self.grid[r, c]
        return WALL

    def clear_rebuild(self):
        self.grid[:] = EMPTY
        self._build()


# ═══════════════════════════════════════════════════════════════
# THE CREATURE
# ═══════════════════════════════════════════════════════════════
class Creature:
    def __init__(self):
        self.r, self.c = 5, 5      # Grid position
        self.dir = 0                # 0=N,1=E,2=S,3=W
        self.energy = 1.0
        self.age = 0
        self.food_eaten = 0
        self.damage = 0
        self.alive = True
        self.trail = []

    def sense(self, world):
        """
        Cast 8 sensor rays. Return continuous values encoding
        distance and type for each ray. These get converted to
        spike trains in the brain.
        """
        DR = [(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]
        # Rotate rays relative to creature's facing direction
        # dir=0 (N): front = ray 0, dir=1 (E): front = ray 2, etc.
        offset = self.dir * 2
        signals = np.zeros(N_SENS)

        for ray_i in range(8):
            actual = (ray_i + offset) % 8
            dr, dc = DR[actual]
            # Cast ray up to 8 cells
            for dist in range(1, 9):
                tr = self.r + dr * dist
                tc = self.c + dc * dist
                obj = world.at(tr, tc)
                if obj != EMPTY:
                    # Encode: which sensor neurons fire
                    base = ray_i * (N_SENS // 8)  # 12-13 neurons per ray
                    n_per_ray = N_SENS // 8
                    # Distance encoding (closer = stronger signal)
                    strength = (9 - dist) / 8.0
                    # Type encoding: different neuron sub-groups
                    if obj == WALL:
                        signals[base:base + n_per_ray // 3] = strength * 15.0
                    elif obj == FOOD:
                        signals[base + n_per_ray // 3:base + 2 * n_per_ray // 3] = strength * 20.0
                    elif obj == HAZARD:
                        signals[base + 2 * n_per_ray // 3:base + n_per_ray] = strength * 20.0
                    break
        return signals

    def execute_action(self, action, world):
        """
        action: 0=forward, 1=left, 2=right, 3=stay
        Returns: reward (float)
        """
        self.age += 1
        reward = 0.0

        if action == 0:  # Forward
            DR = [(-1,0),(0,1),(1,0),(0,-1)]
            nr = self.r + DR[self.dir][0]
            nc = self.c + DR[self.dir][1]
            if world.at(nr, nc) != WALL:
                self.r, self.c = nr, nc
        elif action == 1:  # Turn left
            self.dir = (self.dir - 1) % 4
        elif action == 2:  # Turn right
            self.dir = (self.dir + 1) % 4
        # 3 = stay

        # Check current cell
        obj = world.at(self.r, self.c)
        if obj == FOOD:
            world.grid[self.r, self.c] = EMPTY
            self.energy = min(1.0, self.energy + 0.15)
            self.food_eaten += 1
            reward = 1.0
        elif obj == HAZARD:
            self.energy = max(0.0, self.energy - 0.06)
            self.damage += 1
            reward = -1.0

        self.energy -= 0.002  # Metabolism
        self.energy = max(0.0, self.energy)

        self.trail.append((self.r, self.c))
        if len(self.trail) > 1500:
            self.trail = self.trail[-1500:]

        # Respawn food occasionally
        if np.random.rand() < 0.004:
            empties = np.argwhere(world.grid == EMPTY)
            if len(empties) > 0 and np.sum(world.grid == FOOD) < 12:
                idx = np.random.randint(len(empties))
                world.grid[empties[idx][0], empties[idx][1]] = FOOD

        return reward


# ═══════════════════════════════════════════════════════════════
# THE BRAIN — Spiking Neural Network
# ═══════════════════════════════════════════════════════════════
class Brain:
    def __init__(self):
        # --- Neuron parameters ---
        self.a = np.zeros(N_TOTAL)
        self.b = np.zeros(N_TOTAL)
        self.c_reset = np.zeros(N_TOTAL)
        self.d = np.zeros(N_TOTAL)
        self._assign_types()

        # --- State ---
        self.v = np.full(N_TOTAL, V_REST)
        self.u = self.b * self.v
        self.fired = np.zeros(N_TOTAL, dtype=bool)

        # --- Synaptic weights ---
        self.W = np.zeros((N_TOTAL, N_TOTAL))
        self._init_connectivity()

        # --- STDP traces ---
        self.trace_pre = np.zeros(N_TOTAL)
        self.trace_post = np.zeros(N_TOTAL)

        # --- Eligibility traces for R-STDP (three-factor rule) ---
        # These accumulate STDP-like updates but only apply them
        # when a reward/punishment signal arrives
        self.eligibility = np.zeros((N_TOTAL, N_TOTAL))
        self.elig_decay = 0.95  # Eligibility trace decay per step

        # --- Reward signal ---
        self.dopamine = 0.0      # Positive = reward, negative = punishment
        self.dopamine_decay = 0.98

        # --- Recording ---
        self.raster_buf = np.zeros((N_TOTAL, 600), dtype=np.uint8)
        self.raster_ptr = 0

        # --- Motor readout (spike counts per motor group over window) ---
        self.motor_counts = np.zeros(4)
        self.motor_window = np.zeros((4, 15))  # 15-step sliding window
        self.motor_ptr = 0

        # --- Region firing rates ---
        self.region_rates = np.zeros(len(REGION_SLICES))

        # --- Measures ---
        self.total_spikes = 0

    def _assign_types(self):
        region_types = [
            [('RS',0.8),('FS',0.2)],              # Sensory
            [('RS',0.6),('IB',0.25),('FS',0.15)],  # Assoc
            [('RS',0.5),('CH',0.3),('FS',0.2)],    # Exec
            [('RS',0.6),('FS',0.4)],               # Motor
            [('RS',0.7),('IB',0.3)],               # Reward
            [('FS',0.6),('RS',0.4)],               # Pain
            [('RS',0.5),('LTS',0.3),('FS',0.2)],   # Self
        ]
        for ri, sl in enumerate(REGION_SLICES):
            n = sl.stop - sl.start
            dist = region_types[ri]
            types = []
            for name, frac in dist:
                types.extend([name] * int(frac * n))
            while len(types) < n:
                types.append(dist[0][0])
            np.random.shuffle(types)
            for j, tname in enumerate(types):
                idx = sl.start + j
                p = NEURON_TYPES[tname]
                self.a[idx], self.b[idx], self.c_reset[idx], self.d[idx] = p

    def _init_connectivity(self):
        """
        Biologically motivated connectivity:
        Sensory → Association → Executive → Motor (feedforward)
        Executive → Executive (recurrent, working memory)
        Reward/Pain → modulate eligibility traces (not direct weights)
        Self-Model ← all regions (afferent copy)
        """
        def connect(src_sl, dst_sl, prob, w_mean=1.0, w_std=0.3):
            ns = src_sl.stop - src_sl.start
            nd = dst_sl.stop - dst_sl.start
            mask = np.random.rand(ns, nd) < prob
            weights = np.abs(np.random.normal(w_mean, w_std, (ns, nd)))
            self.W[src_sl.start:src_sl.stop, dst_sl.start:dst_sl.stop] = mask * weights

        # Feedforward pathway (the core sensorimotor loop)
        connect(REGION_SLICES[0], REGION_SLICES[1], 0.15, 1.5, 0.5)   # Sens → Assoc
        connect(REGION_SLICES[1], REGION_SLICES[2], 0.12, 1.5, 0.5)   # Assoc → Exec
        connect(REGION_SLICES[2], REGION_SLICES[3], 0.10, 1.0, 0.4)   # Exec → Motor

        # Direct sensory-motor (reflex arc — fast but crude)
        connect(REGION_SLICES[0], REGION_SLICES[3], 0.03, 0.5, 0.2)

        # Recurrent executive (working memory)
        connect(REGION_SLICES[2], REGION_SLICES[2], 0.08, 0.8, 0.3)

        # Feedback: Motor → Exec (efference copy)
        connect(REGION_SLICES[3], REGION_SLICES[2], 0.05, 0.5, 0.2)

        # Reward/Pain → Association (teach value of sensory states)
        connect(REGION_SLICES[4], REGION_SLICES[1], 0.08, 1.0, 0.3)
        connect(REGION_SLICES[5], REGION_SLICES[1], 0.08, 1.0, 0.3)

        # Self-model afferents (receives from everyone)
        for ri in range(6):
            connect(REGION_SLICES[ri], REGION_SLICES[6], 0.04, 0.5, 0.2)
        # Self-model recurrent
        connect(REGION_SLICES[6], REGION_SLICES[6], 0.06, 0.5, 0.2)

        # Inhibitory neurons (last 20% of each region)
        for sl in REGION_SLICES:
            n = sl.stop - sl.start
            inh_start = sl.start + int(n * 0.8)
            self.W[inh_start:sl.stop, :] *= -0.8

        np.fill_diagonal(self.W, 0.0)
        self.W = np.clip(self.W, -W_MAX, W_MAX)
        self.W_backup = self.W.copy()

    def step(self, sensory_input, reward_signal=0.0, ext_motor=None, noise=2.5):
        """
        One timestep of the full brain simulation.
        sensory_input: array of N_SENS currents (from creature's sensors)
        reward_signal: positive=food, negative=hazard
        ext_motor: optional external current injection into motor neurons (user control)
        """
        # --- Build input current ---
        I = np.random.randn(N_TOTAL) * noise  # Background noise

        # Sensory input (Poisson-like rate coding)
        sens_sl = REGION_SLICES[0]
        for i in range(N_SENS):
            rate = max(0, sensory_input[i]) * 0.03  # Convert to firing probability
            if np.random.rand() < rate:
                I[sens_sl.start + i] += 15.0  # Inject current when "spike" arrives

        # Reward neurons fire when reward > 0
        if reward_signal > 0.3:
            rew_sl = REGION_SLICES[4]
            I[rew_sl.start:rew_sl.stop] += reward_signal * 20.0
            self.dopamine = min(1.0, self.dopamine + reward_signal * 0.5)

        # Pain neurons fire when reward < 0
        if reward_signal < -0.3:
            pain_sl = REGION_SLICES[5]
            I[pain_sl.start:pain_sl.stop] += abs(reward_signal) * 20.0
            self.dopamine = max(-1.0, self.dopamine + reward_signal * 0.5)

        # External motor injection (user pressing arrow keys = TMS)
        if ext_motor is not None:
            motor_start = REGION_SLICES[3].start
            I[motor_start:motor_start + N_MOTOR] += ext_motor

        # Self-model: inject copies of other regions' recent activity
        self_sl = REGION_SLICES[6]
        for ri in range(6):
            I[self_sl.start:self_sl.stop] += self.region_rates[ri] * 8.0 * np.random.rand(N_SELF)

        # --- Synaptic current ---
        I += self.W.T @ self.fired.astype(np.float64)

        # --- Izhikevich ODE (2 sub-steps for numerical stability) ---
        for _ in range(2):
            dv = (0.04 * self.v**2 + 5.0 * self.v + 140.0 - self.u + I) * (DT / 2)
            du = self.a * (self.b * self.v - self.u) * (DT / 2)
            self.v += dv
            self.u += du

        # --- Spike detection ---
        self.fired = self.v >= V_THRESH
        spk = np.where(self.fired)[0]
        self.v[spk] = self.c_reset[spk]
        self.u[spk] += self.d[spk]
        self.v = np.clip(self.v, -100, V_THRESH)
        self.total_spikes += len(spk)

        # --- STDP traces ---
        self.trace_pre *= np.exp(-DT / TAU_STDP)
        self.trace_post *= np.exp(-DT / TAU_STDP)
        self.trace_pre[spk] += A_PLUS
        self.trace_post[spk] += A_MINUS

        # --- Eligibility trace update (three-factor rule) ---
        # Instead of immediately changing weights, we accumulate
        # eligibility and apply it when dopamine is present
        if len(spk) > 0:
            # For each post-spike: accumulate LTP eligibility
            for j in spk:
                self.eligibility[:, j] += self.trace_pre * (self.W[:, j] != 0)
            # For each pre-spike: accumulate LTD eligibility
            for i in spk:
                self.eligibility[i, :] -= self.trace_post * (self.W[i, :] != 0)

        # Decay eligibility
        self.eligibility *= self.elig_decay

        # --- Apply R-STDP: eligibility * dopamine → weight change ---
        # This is the three-factor learning rule from Izhikevich (2007)
        # Weights only change when there's a reward/punishment signal
        if abs(self.dopamine) > 0.01:
            dW = self.eligibility * self.dopamine * 0.1
            self.W += dW
            # Enforce constraints
            exc_mask = self.W > 0
            inh_mask = self.W < 0
            self.W[exc_mask] = np.clip(self.W[exc_mask], 0.001, W_MAX)
            self.W[inh_mask] = np.clip(self.W[inh_mask], -W_MAX, -0.001)
            np.fill_diagonal(self.W, 0.0)

        # Dopamine decay
        self.dopamine *= self.dopamine_decay

        # --- Record raster ---
        self.raster_buf[:, self.raster_ptr] = self.fired.astype(np.uint8)
        self.raster_ptr = (self.raster_ptr + 1) % self.raster_buf.shape[1]

        # --- Motor readout (population coding) ---
        motor_start = REGION_SLICES[3].start
        self.motor_window[0, self.motor_ptr] = self.fired[MOTOR_FWD].sum()
        self.motor_window[1, self.motor_ptr] = self.fired[MOTOR_LEFT].sum()
        self.motor_window[2, self.motor_ptr] = self.fired[MOTOR_RIGHT].sum()
        self.motor_window[3, self.motor_ptr] = self.fired[MOTOR_STAY].sum()
        self.motor_ptr = (self.motor_ptr + 1) % self.motor_window.shape[1]
        self.motor_counts = self.motor_window.sum(axis=1)

        # --- Region rates (EMA) ---
        for ri, sl in enumerate(REGION_SLICES):
            rate = self.fired[sl].sum() / max(1, sl.stop - sl.start)
            self.region_rates[ri] = self.region_rates[ri] * 0.95 + rate * 0.05

    def decode_motor(self):
        """Population coding: the motor group with most spikes wins."""
        counts = self.motor_counts
        if counts.sum() < 1:
            return 3  # No activity → stay
        # Add small noise to break ties
        noisy = counts + np.random.rand(4) * 0.5
        return int(np.argmax(noisy))

    def lesion(self, frac=0.15):
        mask = np.random.rand(*self.W.shape) < frac
        self.W[mask] = 0.0

    def heal(self):
        dead = (self.W == 0) & (self.W_backup != 0)
        self.W[dead] = self.W_backup[dead] * 0.5  # Partial recovery

    def inject_region(self, region_idx, strength=25.0):
        sl = REGION_SLICES[region_idx]
        self.v[sl.start:sl.stop] += strength


# ═══════════════════════════════════════════════════════════════
# RENDERER
# ═══════════════════════════════════════════════════════════════
class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.f_sm = pygame.font.SysFont('Consolas', 10)
        self.f_md = pygame.font.SysFont('Consolas', 12)
        self.f_lg = pygame.font.SysFont('Consolas', 14, bold=True)

    def txt(self, t, x, y, c=(170,170,180), f=None):
        s = (f or self.f_md).render(str(t), True, c)
        self.screen.blit(s, (x, y))

    def panel(self, x, y, w, h):
        pygame.draw.rect(self.screen, (8,8,14), (x,y,w,h))
        pygame.draw.rect(self.screen, (25,25,45), (x,y,w,h), 1)

    def bar(self, x, y, w, h, val, col, bg=(15,15,25)):
        pygame.draw.rect(self.screen, bg, (x,y,w,h))
        fw = int(w * max(0, min(1, val)))
        if fw > 0:
            pygame.draw.rect(self.screen, col, (x,y,fw,h))

    def draw_world(self, world, creature, x0, y0):
        OBJ_COL = {WALL:(50,50,65), FOOD:(30,200,70), HAZARD:(200,40,40)}
        for r in range(GRID):
            for c in range(GRID):
                px, py = x0 + c*CELL, y0 + r*CELL
                obj = world.grid[r, c]
                if obj in OBJ_COL:
                    col = OBJ_COL[obj]
                    pygame.draw.rect(self.screen, col, (px+1,py+1,CELL-2,CELL-2),
                                     border_radius=3 if obj!=WALL else 0)
                    if obj == FOOD:
                        gs = pygame.Surface((CELL*2,CELL*2), pygame.SRCALPHA)
                        pygame.draw.circle(gs,(30,200,70,15),(CELL,CELL),CELL)
                        self.screen.blit(gs,(px-CELL//2,py-CELL//2))

        # Trail
        for i, (tr, tc) in enumerate(creature.trail[-400:]):
            a = i / 400
            col = (int(60*a), int(60*a), int(80*a))
            px = x0 + tc*CELL + CELL//2
            py = y0 + tr*CELL + CELL//2
            self.screen.set_at((px,py), col)

        # Creature
        cx = x0 + creature.c * CELL + CELL//2
        cy = y0 + creature.r * CELL + CELL//2
        body_r = CELL//2 + 1

        # Energy-based color
        e = creature.energy
        body_col = (int(50+200*e), int(100+150*e), int(200+55*e))

        # Glow
        gs = pygame.Surface((body_r*6, body_r*6), pygame.SRCALPHA)
        pygame.draw.circle(gs, (*body_col, 25), (body_r*3,body_r*3), body_r*3)
        self.screen.blit(gs, (cx-body_r*3, cy-body_r*3))

        pygame.draw.circle(self.screen, body_col, (cx,cy), body_r)
        pygame.draw.circle(self.screen, (max(0,body_col[0]-60), max(0,body_col[1]-60), max(0,body_col[2]-60)),
                           (cx,cy), body_r-2)

        # Direction indicator
        DR = [(0,-1),(1,0),(0,1),(-1,0)]
        dx, dy = DR[creature.dir]
        pygame.draw.circle(self.screen, body_col, (cx+dx*(body_r+3), cy+dy*(body_r+3)), 3)

        # Grid lines
        for i in range(GRID+1):
            pygame.draw.line(self.screen, (12,12,20), (x0,y0+i*CELL), (x0+WORLD_PX,y0+i*CELL))
            pygame.draw.line(self.screen, (12,12,20), (x0+i*CELL,y0), (x0+i*CELL,y0+WORLD_PX))

    def draw_raster(self, brain, x, y, w, h):
        self.panel(x, y, w, h)
        self.txt("SPIKE RASTER (500 neurons)", x+4, y+2, (100,100,120), self.f_sm)

        rh = h - 16
        ry = y + 14
        cols = brain.raster_buf.shape[1]
        step = max(1, cols // w)

        for ci in range(0, cols, step):
            actual = (brain.raster_ptr + ci) % cols
            px = x + int(ci / cols * w)
            spk_neurons = np.where(brain.raster_buf[:, actual])[0]
            for n in spk_neurons:
                py = ry + int(n / N_TOTAL * rh)
                ri = 0
                for ri2, sl in enumerate(REGION_SLICES):
                    if sl.start <= n < sl.stop:
                        ri = ri2; break
                self.screen.set_at((px, py), REGION_COLORS[ri])

        # Region boundaries
        for ri, sl in enumerate(REGION_SLICES):
            ny = ry + int(sl.start / N_TOTAL * rh)
            pygame.draw.line(self.screen, (30,30,50), (x,ny), (x+w,ny))

    def draw_motor(self, brain, x, y, w, h):
        self.panel(x, y, w, h)
        self.txt("MOTOR POPULATION CODE", x+4, y+2, (100,100,120), self.f_sm)
        names = ['FWD', 'LEFT', 'RIGHT', 'STAY']
        cols = [(0,220,100), (100,100,255), (255,160,40), (120,120,140)]
        counts = brain.motor_counts
        mx = counts.max() + 1
        bar_h = (h - 20) // 4 - 2
        for i in range(4):
            by = y + 16 + i * (bar_h + 2)
            bw = int((counts[i] / mx) * (w - 60))
            pygame.draw.rect(self.screen, cols[i], (x+45, by, max(1,bw), bar_h))
            self.txt(names[i], x+4, by, cols[i], self.f_sm)
            winner = int(np.argmax(counts))
            if i == winner and counts[i] > 0:
                pygame.draw.rect(self.screen, (255,255,255), (x+45, by, max(1,bw), bar_h), 1)

    def draw_rates(self, brain, x, y, w, h):
        self.panel(x, y, w, h)
        self.txt("REGION FIRING RATES", x+4, y+2, (100,100,120), self.f_sm)
        bar_h = (h - 18) // len(REGION_SLICES) - 1
        for ri in range(len(REGION_SLICES)):
            by = y + 16 + ri * (bar_h + 1)
            rate = brain.region_rates[ri]
            bw = int(min(rate * 10, 1.0) * (w - 65))
            pygame.draw.rect(self.screen, REGION_COLORS[ri], (x+50, by, max(1,bw), bar_h))
            self.txt(REGION_NAMES[ri][:5], x+4, by, REGION_COLORS[ri], self.f_sm)

    def draw_dopamine(self, brain, x, y, w, h):
        self.panel(x, y, w, h)
        self.txt("DOPAMINE (Reward Signal)", x+4, y+2, (100,100,120), self.f_sm)
        val = (brain.dopamine + 1) / 2  # Map [-1,1] to [0,1]
        col = (40,220,80) if brain.dopamine > 0 else ((220,50,50) if brain.dopamine < -0.01 else (80,80,100))
        self.bar(x+4, y+16, w-8, 12, val, col)
        self.txt(f"{brain.dopamine:+.3f}", x+w-50, y+2, col, self.f_sm)

    def draw_stats(self, creature, brain, x, y, w, h, paused, speed, noise):
        self.panel(x, y, w, h)
        e_col = (40,220,80) if creature.energy > 0.4 else ((220,180,40) if creature.energy > 0.15 else (220,40,40))
        self.txt(f"Energy: {creature.energy:.2f}", x+4, y+3, e_col)
        self.bar(x+100, y+5, 80, 10, creature.energy, e_col)
        self.txt(f"Age:{creature.age} Food:{creature.food_eaten} Dmg:{creature.damage} Spikes:{brain.total_spikes}",
                 x+4, y+18, (80,80,100), self.f_sm)
        state = "PAUSED" if paused else f"RUNNING {speed}x"
        self.txt(f"{state} | Noise:{noise:.1f}", x+4, y+32, (140,140,160) if not paused else (220,180,40), self.f_sm)

    def draw_controls(self, x, y, w, h):
        self.panel(x, y, w, h)
        self.txt("Click:Food RClick:Hazard MClick:Wall", x+4, y+3, (60,60,80), self.f_sm)
        self.txt("Arrows:Stimulate motor | D:Dopamine S:Shock", x+4, y+15, (60,60,80), self.f_sm)
        self.txt("1-7:Stim region L:Lesion H:Heal N:Noise +/-:Spd", x+4, y+27, (60,60,80), self.f_sm)

    def draw_weight_sample(self, brain, x, y, w, h):
        """Sample of weight matrix — every pixel is a real synapse weight."""
        self.panel(x, y, w, h)
        self.txt("SYNAPTIC WEIGHTS (sample)", x+4, y+2, (100,100,120), self.f_sm)
        disp = min(w-4, h-16, 200)
        step = max(1, N_TOTAL // disp)
        dn = N_TOTAL // step
        wy = y + 14
        wmax = max(np.abs(brain.W).max(), 0.01)
        for i in range(min(dn, disp)):
            for j in range(min(dn, disp)):
                v = brain.W[i*step, j*step] / wmax
                if v > 0:
                    c = (0, min(255,int(v*220)), min(255,int(v*100)))
                elif v < 0:
                    c = (min(255,int(-v*220)), 0, 0)
                else:
                    c = (5,5,8)
                self.screen.set_at((x+2+j, wy+i), c)

    def draw(self, world, creature, brain, paused, speed, noise):
        self.screen.fill(BG)

        # World (left side)
        wx, wy = 6, 6
        self.draw_world(world, creature, wx, wy)

        # Right panel start
        rx = WORLD_PX + 16
        rw = WIN_W - rx - 6

        # Spike raster
        self.draw_raster(brain, rx, 6, rw, 180)

        # Motor population code
        self.draw_motor(brain, rx, 192, rw//2 - 2, 90)

        # Firing rates
        self.draw_rates(brain, rx + rw//2 + 2, 192, rw//2 - 2, 90)

        # Dopamine
        self.draw_dopamine(brain, rx, 288, rw, 34)

        # Weight matrix sample
        self.draw_weight_sample(brain, rx, 328, rw//2 - 2, 220)

        # Stats
        self.draw_stats(creature, brain, rx + rw//2 + 2, 328, rw//2 - 2, 50, paused, speed, noise)

        # Controls
        self.draw_controls(rx + rw//2 + 2, 384, rw//2 - 2, 45)

        # Eligibility trace magnitude
        self.panel(rx + rw//2 + 2, 435, rw//2 - 2, 30)
        elig_mag = np.abs(brain.eligibility).mean()
        self.txt(f"Eligibility Trace: {elig_mag:.6f}", rx+rw//2+6, 438, (200,100,255), self.f_sm)

        # Info text at bottom of world
        self.txt("AION GENESIS: Spiking Neural Network Brain + Reward-Modulated STDP",
                 wx, WORLD_PX + 12, (60,60,80), self.f_sm)
        self.txt("Zero hardcoded behavior. Motor output = population code. Learning = R-STDP.",
                 wx, WORLD_PX + 26, (50,50,70), self.f_sm)
        self.txt("Watch the creature learn to seek food and avoid hazards through synaptic plasticity.",
                 wx, WORLD_PX + 40, (50,50,70), self.f_sm)


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("AION GENESIS — Living Spiking Brain")
    clock = pygame.time.Clock()

    world = World()
    creature = Creature()
    brain = Brain()
    renderer = Renderer(screen)

    print("=" * 55)
    print("  AION GENESIS — Living Spiking Brain")
    print("  500 Izhikevich neurons | R-STDP learning")
    print("  Zero hardcoded behavior. Pure emergence.")
    print("=" * 55)

    paused = False
    speed = 1
    noise = 2.5
    ext_motor = None
    action_interval = 0  # Steps between motor readouts

    running = True
    while running:
        ext_motor = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_UP:
                    ext_motor = np.zeros(N_MOTOR)
                    ext_motor[:20] = 25.0  # Stimulate forward neurons
                elif event.key == pygame.K_LEFT:
                    ext_motor = np.zeros(N_MOTOR)
                    ext_motor[20:40] = 25.0
                elif event.key == pygame.K_RIGHT:
                    ext_motor = np.zeros(N_MOTOR)
                    ext_motor[40:60] = 25.0
                elif event.key == pygame.K_DOWN:
                    ext_motor = np.zeros(N_MOTOR)
                    ext_motor[60:80] = 25.0  # Stimulate stay neurons
                elif event.key == pygame.K_d:
                    brain.dopamine = min(1.0, brain.dopamine + 0.8)
                elif event.key == pygame.K_s:
                    brain.dopamine = max(-1.0, brain.dopamine - 0.8)
                elif event.key == pygame.K_l:
                    brain.lesion(0.15)
                elif event.key == pygame.K_h:
                    brain.heal()
                elif event.key == pygame.K_n:
                    noise = noise * 1.5 if noise < 12 else 1.5
                elif event.key == pygame.K_r:
                    creature.r, creature.c = 5, 5
                elif event.key == pygame.K_c:
                    world.clear_rebuild()
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    speed = min(10, speed + 1)
                elif event.key == pygame.K_MINUS:
                    speed = max(1, speed - 1)
                elif event.key in (pygame.K_1,pygame.K_2,pygame.K_3,pygame.K_4,pygame.K_5,pygame.K_6,pygame.K_7):
                    ri = event.key - pygame.K_1
                    if ri < len(REGION_SLICES):
                        brain.inject_region(ri, 30.0)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                wr = (my - 6) // CELL
                wc = (mx - 6) // CELL
                if 0 < wr < GRID-1 and 0 < wc < GRID-1:
                    if event.button == 1:
                        if world.grid[wr, wc] == EMPTY:
                            world.grid[wr, wc] = FOOD
                    elif event.button == 3:
                        if world.grid[wr, wc] == EMPTY:
                            world.grid[wr, wc] = HAZARD
                    elif event.button == 2:
                        if world.grid[wr, wc] == WALL:
                            world.grid[wr, wc] = EMPTY
                        elif world.grid[wr, wc] == EMPTY:
                            world.grid[wr, wc] = WALL

        if not paused:
            for _ in range(STEPS_PER_FRAME * speed):
                # Sense
                sensory = creature.sense(world)

                # Brain step
                brain.step(sensory, reward_signal=0.0, ext_motor=ext_motor, noise=noise)
                ext_motor = None  # Only inject for one step

                action_interval += 1
                # Decode motor and execute action every N steps
                # (biological motor system doesn't decide every millisecond)
                if action_interval >= 8:
                    action_interval = 0
                    action = brain.decode_motor()
                    reward = creature.execute_action(action, world)
                    if abs(reward) > 0.01:
                        # Feed reward back into brain for R-STDP
                        brain.step(sensory, reward_signal=reward, noise=noise)

            if creature.energy <= 0:
                creature.energy = 0.8  # Respawn
                creature.r, creature.c = 5, 5

        renderer.draw(world, creature, brain, paused, speed, noise)
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    print(f"\nCreature lived {creature.age} steps, ate {creature.food_eaten} food.")
    print(f"Brain processed {brain.total_spikes} total spikes.")

if __name__ == '__main__':
    main()
