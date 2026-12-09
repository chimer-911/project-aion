"""
AION OMEGA — Izhikevich Spiking Neuron Engine
Vectorized NumPy implementation for real-time simulation.
"""
import numpy as np
from omega.config import (
    N_NEURONS, N_SENSORY, MOTOR_START, NEURONS_PER_ACTION, N_ACTIONS,
    IZH_RS, IZH_FS, IZH_IB, IZH_CH, IZH_TYPES,
    STDP_TAU_PLUS, STDP_TAU_MINUS, STDP_A_PLUS, STDP_A_MINUS,
    ELIGIBILITY_DECAY, DOPAMINE_DECAY, W_MAX, W_MIN, NOISE_STD,
    R_CHEMO, R_HAZARD, R_MECHANO, R_PROPRIO, R_INTER, R_MOTOR,
    R_REWARD, R_PAIN, R_MATE_SIG, R_SELF, REGIONS,
    MOTOR_DECODE_INTERVAL, MATE_SIGNAL_WINDOW,
)


def _region_slice(r):
    return slice(r[0], r[1])


def make_default_params(rng=None):
    """Create default Izhikevich parameters for the seed brain."""
    if rng is None:
        rng = np.random.default_rng()
    N = N_NEURONS
    a = np.full(N, IZH_RS[0])
    b = np.full(N, IZH_RS[1])
    c = np.full(N, IZH_RS[2])
    d = np.full(N, IZH_RS[3])
    is_excitatory = np.ones(N, dtype=bool)

    # Interneurons: 40% fast-spiking inhibitory
    for i in range(R_INTER[0], R_INTER[1]):
        if rng.random() < 0.4:
            a[i], b[i], c[i], d[i] = IZH_FS
            is_excitatory[i] = False

    # Reward/Pain: intrinsically bursting
    for i in range(R_REWARD[0], R_PAIN[1]):
        a[i], b[i], c[i], d[i] = IZH_IB

    # Mating signal: chattering
    for i in range(R_MATE_SIG[0], R_MATE_SIG[1]):
        a[i], b[i], c[i], d[i] = IZH_CH

    return a, b, c, d, is_excitatory


def make_default_connectome(is_excitatory, rng=None):
    """Create seed connectome following the spec's connectivity table."""
    if rng is None:
        rng = np.random.default_rng()
    N = N_NEURONS
    w = np.zeros((N, N), dtype=np.float32)

    def _connect(src, dst, prob, wlo, whi):
        for i in range(src[0], src[1]):
            for j in range(dst[0], dst[1]):
                if i != j and rng.random() < prob:
                    val = rng.uniform(wlo, whi)
                    if not is_excitatory[i]:
                        val = -abs(val)
                    w[i, j] = val

    _connect(R_CHEMO, R_INTER, 0.35, 1.0, 3.5)
    _connect(R_HAZARD, R_INTER, 0.30, 1.0, 3.0)
    _connect(R_MECHANO, R_INTER, 0.30, 1.0, 3.0)
    _connect(R_PROPRIO, R_INTER, 0.25, 0.5, 2.0)
    _connect(R_INTER, R_INTER, 0.15, -1.5, 2.5)
    _connect(R_INTER, R_MOTOR, 0.40, 1.0, 4.0)
    _connect(R_INTER, R_MATE_SIG, 0.15, 0.3, 1.5)
    _connect(R_REWARD, (0, N), 0.10, 0.5, 1.5)
    _connect(R_PAIN, (0, N), 0.10, -1.5, -0.5)
    for rname, rng_tuple in REGIONS.items():
        if rname != 'self':
            _connect(rng_tuple, R_SELF, 0.20, 0.3, 1.5)

    # =================================================================
    # INNATE REFLEXES — pre-wired food-seeking and hazard-avoidance
    # These are like hardwired reflexes in a newborn animal brain.
    # Evolution (NEAT) and learning (STDP) can modify/override them.
    # =================================================================
    # Motor layout: 58-62=FWD, 63-67=LEFT, 68-72=RIGHT, 73-77=STAY
    FWD = slice(R_MOTOR[0], R_MOTOR[0] + 5)
    LEFT = slice(R_MOTOR[0] + 5, R_MOTOR[0] + 10)
    RIGHT = slice(R_MOTOR[0] + 10, R_MOTOR[0] + 15)

    # Chemo rays: 0=ahead, 3=left-ish, 6=behind, 9=right-ish (12 rays, 30deg each)
    # Front food smell (rays 0,1,11) → FORWARD strongly
    for ray in [0, 1, 11]:
        w[R_CHEMO[0] + ray, FWD] = rng.uniform(3.5, 5.0, 5).astype(np.float32)
    # Left food smell (rays 2,3,4) → TURN LEFT + a little forward
    for ray in [2, 3, 4]:
        w[R_CHEMO[0] + ray, LEFT] = rng.uniform(3.0, 5.0, 5).astype(np.float32)
        w[R_CHEMO[0] + ray, FWD] = rng.uniform(1.0, 2.0, 5).astype(np.float32)
    # Right food smell (rays 8,9,10) → TURN RIGHT + a little forward
    for ray in [8, 9, 10]:
        w[R_CHEMO[0] + ray, RIGHT] = rng.uniform(3.0, 5.0, 5).astype(np.float32)
        w[R_CHEMO[0] + ray, FWD] = rng.uniform(1.0, 2.0, 5).astype(np.float32)
    # Behind food (rays 5,6,7) → TURN LEFT (do a U-turn)
    for ray in [5, 6, 7]:
        w[R_CHEMO[0] + ray, LEFT] = rng.uniform(2.0, 3.5, 5).astype(np.float32)

    # Hazard: front danger → TURN HARD + suppress forward
    for ray in [0, 1, 5]:
        w[R_HAZARD[0] + ray, LEFT] = rng.uniform(3.0, 5.0, 5).astype(np.float32)
        w[R_HAZARD[0] + ray, RIGHT] = rng.uniform(3.0, 5.0, 5).astype(np.float32)
    # Hazard also inhibits FORWARD (flee!)
    for ray in [0, 1]:
        # Create inhibition on forward neurons from hazard (negative weight via interneurons)
        # Since hazard neurons are excitatory, we can't directly inhibit - we boost STAY instead
        w[R_HAZARD[0] + ray, slice(R_MOTOR[0] + 15, R_MOTOR[0] + 20)] = rng.uniform(2.0, 3.5, 5).astype(np.float32)

    # Hunger (proprio channel 0) → excites FORWARD strongly (go find food!)
    hunger_idx = R_PROPRIO[0]
    w[hunger_idx, FWD] = rng.uniform(3.0, 5.0, 5).astype(np.float32)

    # Low energy also drives random turns to explore
    w[hunger_idx, LEFT] = rng.uniform(1.0, 2.0, 5).astype(np.float32)

    # Arousal (proprio channel 6) → FORWARD (seek mates)
    arousal_idx = R_PROPRIO[0] + 6
    w[arousal_idx, FWD] = rng.uniform(2.0, 3.5, 5).astype(np.float32)

    # Minimal proprio bias to motor (just for baseline activity)
    w[R_PROPRIO[0]:R_PROPRIO[1], R_MOTOR[0]:R_MOTOR[1]] += rng.uniform(0.1, 0.3,
        (R_PROPRIO[1]-R_PROPRIO[0], R_MOTOR[1]-R_MOTOR[0])).astype(np.float32)

    return w


class Brain:
    """
    102-neuron Izhikevich spiking brain.
    All dynamics are vectorized NumPy. No Python loops in the hot path.
    """

    def __init__(self, genome=None, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        self.rng = rng
        self.N = N_NEURONS
        self.t = 0

        # State
        self.v = np.full(self.N, -65.0, dtype=np.float32)
        self.u = np.full(self.N, -14.0, dtype=np.float32)

        # Parameters from genome or defaults
        if genome is not None:
            self.a = genome['a'].astype(np.float32)
            self.b = genome['b'].astype(np.float32)
            self.c = genome['c'].astype(np.float32)
            self.d = genome['d'].astype(np.float32)
            self.w = genome['w'].astype(np.float32)
            self.is_excitatory = genome['is_excitatory'].copy()
            self.conn_mask = genome.get('conn_mask', (self.w != 0))
        else:
            self.a, self.b, self.c, self.d, self.is_excitatory = make_default_params(rng)
            self.a = self.a.astype(np.float32)
            self.b = self.b.astype(np.float32)
            self.c = self.c.astype(np.float32)
            self.d = self.d.astype(np.float32)
            self.w = make_default_connectome(self.is_excitatory, rng)
            self.conn_mask = (self.w != 0)

        # Spike state
        self.spikes = np.zeros(self.N, dtype=bool)
        self.spike_counts = np.zeros(self.N, dtype=np.int32)
        self.last_spike_t = np.full(self.N, -1000.0, dtype=np.float32)

        # R-STDP
        self.eligibility = np.zeros((self.N, self.N), dtype=np.float32)
        self.dopamine = 0.0

        # History for visualization
        self.spike_history = []
        self.max_history = 600

        # Firing rate sliding window
        self.rate_window = np.zeros((self.N, 30), dtype=np.float32)
        self.rate_idx = 0

        # Motor decode counter
        self.motor_tick = 0

        # Mating signal accumulator
        self.mate_signal_acc = np.zeros(R_MATE_SIG[1] - R_MATE_SIG[0], dtype=np.float32)
        self.mate_signal_tick = 0

    def step(self, I_sensory, reward=0.0, pain=0.0, arousal_current=0.0):
        """
        Run one tick of the brain.
        I_sensory: shape (N,) external current for sensory neurons.
        reward: scalar, positive dopamine signal.
        pain: scalar, negative dopamine signal.
        arousal_current: extra current injected into mating signal neurons.
        """
        self.t += 1

        # Synaptic current: I_syn[j] = sum_i(w[i,j] * spike[i])
        spike_float = self.spikes.astype(np.float32)
        I_syn = self.w.T @ spike_float

        # Build total current
        I_total = I_syn + I_sensory

        # Noise: LOW for motor (so reflexes dominate), normal elsewhere
        noise = self.rng.normal(0, NOISE_STD, self.N).astype(np.float32)
        noise[MOTOR_START:MOTOR_START + N_ACTIONS * NEURONS_PER_ACTION] *= 0.3  # reduce motor noise
        I_total += noise

        # Tonic current: moderate for interneurons, LOW for motor
        # Motor neurons should fire mainly from reflex/learned input, not tonic
        I_total[R_INTER[0]:R_INTER[1]] += 6.0  # interneurons
        I_total[R_REWARD[0]:R_PAIN[1]] += 5.0   # reward/pain
        I_total[R_MATE_SIG[0]:R_MATE_SIG[1]] += 3.0  # mate signal
        I_total[R_SELF[0]:R_SELF[1]] += 4.0     # self-model
        # Motor gets only 1.0 tonic — reflexes and interneurons drive it
        I_total[MOTOR_START:MOTOR_START + N_ACTIONS * NEURONS_PER_ACTION] += 1.0

        # Inject arousal into mating signal neurons
        I_total[R_MATE_SIG[0]:R_MATE_SIG[1]] += arousal_current

        # Izhikevich: two half-steps for numerical stability
        # Clamp voltage to prevent overflow before computation
        np.clip(self.v, -100.0, 35.0, out=self.v)
        dv = 0.04 * self.v * self.v + 5.0 * self.v + 140.0 - self.u + I_total
        self.v += 0.5 * dv
        np.clip(self.v, -100.0, 35.0, out=self.v)
        dv = 0.04 * self.v * self.v + 5.0 * self.v + 140.0 - self.u + I_total
        self.v += 0.5 * dv
        self.u += self.a * (self.b * self.v - self.u)

        # Fix any NaN from numerical issues
        nan_mask = np.isnan(self.v) | np.isinf(self.v)
        if nan_mask.any():
            self.v[nan_mask] = -65.0
            self.u[nan_mask] = -14.0

        # Spike detection
        self.spikes = self.v >= 30.0
        spiked_idx = np.where(self.spikes)[0]
        self.v[self.spikes] = self.c[self.spikes]
        self.u[self.spikes] += self.d[self.spikes]

        # Track spikes
        self.spike_counts += self.spikes.astype(np.int32)
        for idx in spiked_idx:
            self.spike_history.append((self.t, int(idx)))
        if len(self.spike_history) > self.max_history:
            self.spike_history = self.spike_history[-self.max_history:]

        self.rate_window[:, self.rate_idx % 30] = self.spikes.astype(np.float32)
        self.rate_idx += 1

        # Mating signal accumulation
        self.mate_signal_acc += self.spikes[R_MATE_SIG[0]:R_MATE_SIG[1]].astype(np.float32)
        self.mate_signal_tick += 1

        # --- R-STDP ---
        self.dopamine *= DOPAMINE_DECAY
        self.dopamine += reward * 0.5 - pain * 0.3

        # Update eligibility traces for spiking neurons
        if len(spiked_idx) > 0:
            for j in spiked_idx:
                # Pre-before-post (LTP)
                dt_pre = float(self.t) - self.last_spike_t
                valid = (dt_pre > 0) & (dt_pre < 50) & self.conn_mask[:, j]
                if np.any(valid):
                    self.eligibility[valid, j] += STDP_A_PLUS * np.exp(
                        -dt_pre[valid] / STDP_TAU_PLUS
                    )
            for j in spiked_idx:
                # Post-before-pre (LTD)
                dt_post = float(self.t) - self.last_spike_t
                valid = (dt_post > 0) & (dt_post < 50) & self.conn_mask[j, :]
                if np.any(valid):
                    self.eligibility[j, valid] -= STDP_A_MINUS * np.exp(
                        -dt_post[valid] / STDP_TAU_MINUS
                    )
            self.last_spike_t[self.spikes] = float(self.t)

        # Eligibility decay
        self.eligibility *= ELIGIBILITY_DECAY

        # Apply dopamine-gated weight change
        if abs(self.dopamine) > 0.005:
            dw = self.dopamine * self.eligibility * 0.05
            self.w += dw
            # Enforce Dale's law
            exc = self.is_excitatory
            self.w[exc] = np.clip(self.w[exc], 0.0, W_MAX)
            self.w[~exc] = np.clip(self.w[~exc], W_MIN, 0.0)
            # Keep zero connections zero
            self.w[~self.conn_mask] = 0.0

    def decode_motor(self):
        """Population coding: return action 0-3."""
        self.motor_tick += 1
        if self.motor_tick < MOTOR_DECODE_INTERVAL:
            return -1  # no decision this tick
        self.motor_tick = 0
        counts = np.zeros(N_ACTIONS, dtype=np.int32)
        for a in range(N_ACTIONS):
            s = MOTOR_START + a * NEURONS_PER_ACTION
            e = s + NEURONS_PER_ACTION
            counts[a] = self.spike_counts[s:e].sum()
        self.spike_counts[MOTOR_START:MOTOR_START + N_ACTIONS * NEURONS_PER_ACTION] = 0
        if counts.sum() == 0:
            return 3  # stay
        return int(np.argmax(counts))

    def get_mate_signal(self):
        """Get mating signal vector (6D firing rate)."""
        if self.mate_signal_tick >= MATE_SIGNAL_WINDOW:
            sig = self.mate_signal_acc.copy()
            self.mate_signal_acc[:] = 0
            self.mate_signal_tick = 0
            return sig
        return self.mate_signal_acc.copy()

    def get_mate_signal_rate(self):
        """Total mating neuron firing rate."""
        return self.mate_signal_acc.sum()

    def get_region_rates(self):
        """Mean firing rate per region."""
        rates = {}
        for name, (s, e) in REGIONS.items():
            rates[name] = float(self.rate_window[s:e].mean())
        return rates

    def inject_current(self, region_name, amount=15.0):
        if region_name in REGIONS:
            s, e = REGIONS[region_name]
            self.v[s:e] += amount

    def lesion(self, frac=0.3):
        mask = self.rng.random(self.w.shape) < frac
        self.w[mask] = 0.0
        self.conn_mask = (self.w != 0)

    def heal(self, frac=0.1):
        dead = (~self.conn_mask) & (self.rng.random(self.w.shape) < frac)
        n = dead.sum()
        if n > 0:
            self.w[dead] = self.rng.uniform(-0.5, 1.0, n).astype(np.float32)
            self.conn_mask = (self.w != 0)

    def export_genome(self):
        return {
            'a': self.a.copy(), 'b': self.b.copy(),
            'c': self.c.copy(), 'd': self.d.copy(),
            'w': self.w.copy(), 'is_excitatory': self.is_excitatory.copy(),
            'conn_mask': self.conn_mask.copy(),
        }

    @staticmethod
    def crossover(g1, g2, fitness1, fitness2, rng=None):
        """Sexual recombination of two genomes."""
        if rng is None:
            rng = np.random.default_rng()
        child = {}
        fitter, weaker = (g1, g2) if fitness1 >= fitness2 else (g2, g1)

        for key in ['a', 'b', 'c', 'd', 'is_excitatory']:
            mask = rng.random(fitter[key].shape) < 0.5
            child[key] = np.where(mask, g1[key], g2[key])

        # Weight crossover: matching connections from either parent
        # Disjoint/excess from fitter
        mask_w = rng.random(g1['w'].shape) < 0.5
        child['w'] = np.where(mask_w, g1['w'], g2['w'])
        # For connections that exist in only one parent, take from fitter
        only1 = (g1['conn_mask']) & (~g2['conn_mask'])
        only2 = (~g1['conn_mask']) & (g2['conn_mask'])
        if fitness1 >= fitness2:
            child['w'][only1] = g1['w'][only1]
            child['w'][only2] = 0.0
        else:
            child['w'][only2] = g2['w'][only2]
            child['w'][only1] = 0.0
        child['conn_mask'] = (child['w'] != 0)
        return child

    @staticmethod
    def mutate(genome, rate_mult=1.0, rng=None):
        """NEAT-inspired mutations on a genome."""
        if rng is None:
            rng = np.random.default_rng()
        g = {k: v.copy() for k, v in genome.items()}
        N = g['w'].shape[0]

        # Weight perturbation
        conn = g['conn_mask']
        n_conn = conn.sum()
        if n_conn > 0:
            perturb = rng.random(g['w'].shape) < (0.8 * rate_mult)
            perturb &= conn
            g['w'][perturb] += rng.normal(0, 0.3, perturb.sum()).astype(np.float32)

            randomize = rng.random(g['w'].shape) < (0.1 * rate_mult)
            randomize &= conn
            g['w'][randomize] = rng.uniform(-2.0, 2.0, randomize.sum()).astype(np.float32)

        # Add connection
        if rng.random() < 0.08 * rate_mult:
            i, j = rng.integers(0, N), rng.integers(0, N)
            if i != j and not g['conn_mask'][i, j]:
                val = rng.normal(0, 0.5)
                if not g['is_excitatory'][i]:
                    val = -abs(val)
                g['w'][i, j] = val
                g['conn_mask'][i, j] = True

        # Remove connection
        if rng.random() < 0.04 * rate_mult:
            existing = np.argwhere(g['conn_mask'])
            if len(existing) > 15:
                idx = rng.integers(0, len(existing))
                r, c_idx = existing[idx]
                g['w'][r, c_idx] = 0.0
                g['conn_mask'][r, c_idx] = False

        # Re-enable (randomly add back a connection)
        if rng.random() < 0.05 * rate_mult:
            dead = np.argwhere(~g['conn_mask'])
            if len(dead) > 0:
                idx = rng.integers(0, len(dead))
                r, c_idx = dead[idx]
                if r != c_idx:
                    g['w'][r, c_idx] = rng.normal(0, 0.3)
                    g['conn_mask'][r, c_idx] = True

        # Mutate neuron type
        for i in range(N):
            if rng.random() < 0.02 * rate_mult:
                new_type = IZH_TYPES[rng.integers(0, len(IZH_TYPES))]
                g['a'][i], g['b'][i], g['c'][i], g['d'][i] = new_type
                g['is_excitatory'][i] = (new_type != IZH_FS)

        # Clamp weights
        exc = g['is_excitatory']
        g['w'][exc] = np.clip(g['w'][exc], 0.0, W_MAX)
        g['w'][~exc] = np.clip(g['w'][~exc], W_MIN, 0.0)
        g['w'][~g['conn_mask']] = 0.0

        return g
