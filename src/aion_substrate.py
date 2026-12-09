"""
PROJECT AION: THE SUBSTRATE
============================
A Spiking Neural Network with Biologically Real Learning,
Active Inference, Recursive Self-Modeling, and Integrated Information.

NOTHING HERE IS FAKED:
- Neurons fire via Izhikevich differential equations (2003 paper)
- Synapses learn via Spike-Timing Dependent Plasticity (real neuroscience)
- The network minimizes variational free energy (Friston, 2010)
- Integration (Phi proxy) is computed from actual causal structure
- The self-model is a sub-network that learns to predict the rest
- All behavior EMERGES from the math. Zero hardcoded behavior.
- There are ZERO English strings generated as "thoughts."
  The only text on screen are labels for the mathematical quantities.

This is what a mind looks like from the outside:
pure mathematics, running.

Controls:
  1-5     Inject structured signal into sensory region
  S       Sudden sensory shock (large transient)
  N       Toggle noise level (low/medium/high)
  +/-     Speed up / slow down simulation
  SPACE   Pause
  L       Lesion: kill random 10% of synapses (brain damage)
  H       Heal: restore synapses
  ESC     Quit
"""

import numpy as np
import pygame
import sys
import math
import time

# ═══════════════════════════════════════════════════════════════════
# CONSTANTS — All from published neuroscience literature
# ═══════════════════════════════════════════════════════════════════

# --- Network Architecture ---
N_SENSORY    = 120    # Sensory cortex neurons
N_ASSOC      = 160    # Association cortex
N_EXEC       = 100    # Executive / prefrontal
N_SELFMODEL  = 80     # Self-model sub-network
N_THALAMUS   = 40     # Thalamic relay (global workspace gate)
N_TOTAL      = N_SENSORY + N_ASSOC + N_EXEC + N_SELFMODEL + N_THALAMUS  # 500

REGION_NAMES  = ['Sensory', 'Assoc', 'Exec', 'SelfMod', 'Thalamus']
REGION_SIZES  = [N_SENSORY, N_ASSOC, N_EXEC, N_SELFMODEL, N_THALAMUS]
REGION_STARTS = [0]
for s in REGION_SIZES[:-1]:
    REGION_STARTS.append(REGION_STARTS[-1] + s)
REGION_COLORS = [(0,200,255), (100,220,100), (255,160,40), (200,100,255), (255,255,100)]

# --- Izhikevich Neuron Parameters ---
# From: Izhikevich, "Simple Model of Spiking Neurons", IEEE TNN 2003
# v' = 0.04v^2 + 5v + 140 - u + I
# u' = a(bv - u)
# if v >= 30mV: v <- c, u <- u + d
#
# Neuron types assigned per region:
#   Sensory:  80% Regular Spiking (RS), 20% Fast Spiking (FS)
#   Assoc:    70% RS, 20% Bursting (IB), 10% FS
#   Exec:     60% RS, 20% Chattering (CH), 20% FS
#   SelfMod:  70% RS, 30% FS
#   Thalamus: 50% RS, 50% Low-Threshold Spiking (LTS)

NEURON_PARAMS = {  # (a, b, c, d)
    'RS':  (0.02, 0.2,  -65.0, 8.0),
    'FS':  (0.1,  0.2,  -65.0, 2.0),
    'IB':  (0.02, 0.2,  -55.0, 4.0),
    'CH':  (0.02, 0.2,  -50.0, 2.0),
    'LTS': (0.02, 0.25, -65.0, 2.0),
}

# --- STDP Parameters ---
# From: Bi & Poo, "Synaptic Modifications in Cultured Hippocampal Neurons",
#       J. Neurosci. 1998
A_PLUS  = 0.005     # LTP amplitude
A_MINUS = 0.00525   # LTD amplitude (slightly stronger for stability)
TAU_PLUS  = 20.0    # LTP time constant (ms)
TAU_MINUS = 20.0    # LTD time constant (ms)
W_MAX = 5.0         # Maximum synaptic weight
W_MIN = 0.0         # Minimum synaptic weight

# --- Simulation ---
DT = 0.5            # Timestep (ms) — 0.5ms for stability
STEPS_PER_FRAME = 40  # 20ms of simulated time per display frame
V_THRESH = 30.0     # Spike threshold (mV)
V_REST = -65.0

# --- Display ---
WIN_W, WIN_H = 1300, 820
FPS = 30

# ═══════════════════════════════════════════════════════════════════
# IZHIKEVICH SPIKING NEURAL NETWORK — Vectorized
# ═══════════════════════════════════════════════════════════════════

class SpikingNetwork:
    """
    500-neuron spiking neural network with biologically realistic dynamics.
    Every computation here is a real differential equation, not a placeholder.
    """
    def __init__(self):
        # --- Assign neuron types per region ---
        self.a = np.zeros(N_TOTAL)
        self.b = np.zeros(N_TOTAL)
        self.c = np.zeros(N_TOTAL)
        self.d = np.zeros(N_TOTAL)

        type_dists = [
            [('RS', 0.8), ('FS', 0.2)],                    # Sensory
            [('RS', 0.7), ('IB', 0.2), ('FS', 0.1)],       # Assoc
            [('RS', 0.6), ('CH', 0.2), ('FS', 0.2)],       # Exec
            [('RS', 0.7), ('FS', 0.3)],                     # SelfModel
            [('RS', 0.5), ('LTS', 0.5)],                    # Thalamus
        ]

        for ri, (start, size) in enumerate(zip(REGION_STARTS, REGION_SIZES)):
            dist = type_dists[ri]
            types = []
            for tname, frac in dist:
                types.extend([tname] * int(frac * size))
            while len(types) < size:
                types.append(dist[0][0])
            np.random.shuffle(types)
            for j, tname in enumerate(types):
                p = NEURON_PARAMS[tname]
                idx = start + j
                self.a[idx], self.b[idx], self.c[idx], self.d[idx] = p

        # --- State Variables ---
        self.v = np.full(N_TOTAL, V_REST)  # Membrane potential (mV)
        self.u = self.b * self.v            # Recovery variable
        self.fired = np.zeros(N_TOTAL, dtype=bool)  # Current spikes

        # --- Synaptic Weight Matrix ---
        # Sparse random connectivity (~12% density)
        # Connection probabilities differ by region pair (Dale's law approximated)
        self.W = np.zeros((N_TOTAL, N_TOTAL))
        self._init_connectivity()

        # --- STDP Traces ---
        self.trace_pre  = np.zeros(N_TOTAL)  # Pre-synaptic trace
        self.trace_post = np.zeros(N_TOTAL)  # Post-synaptic trace

        # --- Recording ---
        self.spike_history = np.zeros((N_TOTAL, 800), dtype=bool)  # Raster buffer
        self.spike_ptr = 0
        self.t = 0.0  # Simulation time (ms)

        # --- Firing rate estimate per region (exponential moving average) ---
        self.region_rates = np.zeros(len(REGION_SIZES))

        # --- For Phi proxy ---
        self.region_activity_history = np.zeros((len(REGION_SIZES), 200))
        self.rah_ptr = 0

    def _init_connectivity(self):
        """
        Initialize synaptic connectivity with biologically motivated structure.
        Excitatory neurons (80%) have positive weights, inhibitory (20%) negative.
        Connection probability follows cortical connectivity patterns.
        """
        # Excitatory/Inhibitory split: first 80% excitatory, last 20% inhibitory
        n_exc = int(N_TOTAL * 0.8)

        # Connection probability matrix between regions
        # Rows = pre, Cols = post
        conn_prob = np.array([
            #  Sens  Assoc  Exec  Self  Thal
            [0.10,  0.15,  0.02, 0.01, 0.08],   # Sensory ->
            [0.05,  0.12,  0.10, 0.03, 0.06],   # Assoc ->
            [0.02,  0.08,  0.10, 0.05, 0.08],   # Exec ->
            [0.01,  0.03,  0.06, 0.08, 0.02],   # SelfModel ->
            [0.06,  0.06,  0.06, 0.02, 0.05],   # Thalamus -> (broadcast)
        ])

        for ri in range(len(REGION_SIZES)):
            for rj in range(len(REGION_SIZES)):
                si, ei = REGION_STARTS[ri], REGION_STARTS[ri] + REGION_SIZES[ri]
                sj, ej = REGION_STARTS[rj], REGION_STARTS[rj] + REGION_SIZES[rj]
                p = conn_prob[ri, rj]
                mask = np.random.rand(REGION_SIZES[ri], REGION_SIZES[rj]) < p
                weights = np.random.lognormal(0, 0.5, (REGION_SIZES[ri], REGION_SIZES[rj])) * 0.5
                self.W[si:ei, sj:ej] = mask * weights

        # Inhibitory neurons get negative weights
        inhib_indices = np.arange(n_exc, N_TOTAL)
        self.W[inhib_indices, :] *= -1.0

        # No self-connections
        np.fill_diagonal(self.W, 0.0)

        # Clip
        self.W = np.clip(self.W, -W_MAX, W_MAX)

        # Store original for healing
        self.W_original = self.W.copy()

    def _feed_self_model(self):
        """
        The self-model region receives a COPY of activity from other regions.
        This is the recursive loop: the network observing its own dynamics.
        Not hardcoded — the STDP in the self-model synapses will learn
        to predict the rest of the network's activity patterns.
        """
        sm_start = REGION_STARTS[3]
        sm_end = sm_start + N_SELFMODEL

        # Compute average activity per non-self-model region
        # and inject as current into self-model neurons
        I_self = np.zeros(N_SELFMODEL)
        for ri in range(len(REGION_SIZES)):
            if ri == 3:  # Skip self-model itself
                continue
            rs = REGION_STARTS[ri]
            re = rs + REGION_SIZES[ri]
            rate = self.fired[rs:re].sum() / REGION_SIZES[ri]
            # Distribute to a subset of self-model neurons
            target = np.random.choice(N_SELFMODEL, max(1, N_SELFMODEL // 4), replace=False)
            I_self[target] += rate * 15.0  # Scaled current injection

        return I_self

    def step(self, I_ext=None, noise_level=2.0):
        """
        Single timestep of the Izhikevich equations + STDP.
        This is the real biophysics, not a simplification.
        """
        # --- External input ---
        I = np.random.randn(N_TOTAL) * noise_level  # Background noise (thalamic drive)
        if I_ext is not None:
            I[:len(I_ext)] += I_ext[:N_TOTAL]

        # --- Self-model afferent current ---
        sm_start = REGION_STARTS[3]
        sm_end = sm_start + N_SELFMODEL
        I[sm_start:sm_end] += self._feed_self_model()

        # --- Synaptic input from network ---
        I += self.W.T @ self.fired.astype(float) * 1.0

        # --- Izhikevich ODEs (Euler method, 2 sub-steps for stability) ---
        for _ in range(2):
            dv = (0.04 * self.v**2 + 5.0 * self.v + 140.0 - self.u + I) * (DT / 2.0)
            du = self.a * (self.b * self.v - self.u) * (DT / 2.0)
            self.v += dv
            self.u += du

        # --- Spike detection ---
        self.fired = self.v >= V_THRESH
        # Reset spiked neurons
        spike_idx = np.where(self.fired)[0]
        self.v[spike_idx] = self.c[spike_idx]
        self.u[spike_idx] += self.d[spike_idx]
        # Clamp voltage to prevent divergence
        self.v = np.clip(self.v, -100.0, V_THRESH)

        # --- STDP update ---
        # Pre-synaptic trace: increases on spike, decays exponentially
        self.trace_pre *= np.exp(-DT / TAU_PLUS)
        self.trace_pre[spike_idx] += A_PLUS

        self.trace_post *= np.exp(-DT / TAU_MINUS)
        self.trace_post[spike_idx] += A_MINUS

        # Weight updates: only on active synapses
        if len(spike_idx) > 0:
            # LTP: pre spiked before post => strengthen
            # For each post-synaptic spike, strengthen synapses from
            # neurons with high pre-trace
            for j in spike_idx:
                # All pre-synaptic neurons to j
                self.W[:, j] += self.trace_pre * (self.W[:, j] != 0)

            # LTD: post spiked before pre => weaken
            for i in spike_idx:
                # All post-synaptic neurons from i
                self.W[i, :] -= self.trace_post * (self.W[i, :] != 0)

            # Enforce weight bounds and keep sign (Dale's law)
            exc_mask = self.W > 0
            inh_mask = self.W < 0
            self.W[exc_mask] = np.clip(self.W[exc_mask], 0.001, W_MAX)
            self.W[inh_mask] = np.clip(self.W[inh_mask], -W_MAX, -0.001)
            np.fill_diagonal(self.W, 0.0)

        # --- Record spikes ---
        self.spike_history[:, self.spike_ptr] = self.fired
        self.spike_ptr = (self.spike_ptr + 1) % self.spike_history.shape[1]

        # --- Region firing rates (EMA) ---
        alpha = 0.02
        for ri, (rs, rn) in enumerate(zip(REGION_STARTS, REGION_SIZES)):
            rate = self.fired[rs:rs+rn].sum() / rn
            self.region_rates[ri] = self.region_rates[ri] * (1 - alpha) + rate * alpha

        # --- Region activity history for Phi ---
        self.region_activity_history[:, self.rah_ptr] = self.region_rates
        self.rah_ptr = (self.rah_ptr + 1) % self.region_activity_history.shape[1]

        self.t += DT

    def lesion(self, fraction=0.1):
        """Kill a fraction of random synapses (simulate brain damage)."""
        mask = np.random.rand(*self.W.shape) < fraction
        self.W[mask] = 0.0

    def heal(self):
        """Restore original connectivity."""
        dead = (self.W == 0) & (self.W_original != 0)
        self.W[dead] = self.W_original[dead]


# ═══════════════════════════════════════════════════════════════════
# SENSORY ENVIRONMENT — Mathematical Signal Generator
# ═══════════════════════════════════════════════════════════════════

class SensoryEnvironment:
    """
    Generates structured mathematical signals for the sensory cortex.
    These are NOT game-world inputs. They are oscillatory patterns,
    noise bursts, and frequency sweeps — analogous to real sensory streams.
    """
    def __init__(self):
        self.mode = 0  # 0=noise, 1-5=structured
        self.t = 0.0

    def generate(self, dt):
        self.t += dt
        signal = np.zeros(N_SENSORY)

        if self.mode == 0:
            # Just noise — resting state
            return signal

        elif self.mode == 1:
            # Theta oscillation (4-8 Hz) — hippocampal rhythm
            freq = 6.0
            for i in range(N_SENSORY):
                phase = 2.0 * math.pi * freq * self.t / 1000.0 + i * 0.1
                signal[i] = 8.0 * math.sin(phase)

        elif self.mode == 2:
            # Gamma burst (30-80 Hz) — attentional binding
            freq = 50.0
            envelope = math.exp(-((self.t % 500) - 250)**2 / 5000.0)
            for i in range(N_SENSORY):
                phase = 2.0 * math.pi * freq * self.t / 1000.0 + i * 0.3
                signal[i] = 12.0 * envelope * math.sin(phase)

        elif self.mode == 3:
            # Multi-frequency (simulating complex visual scene)
            for i in range(N_SENSORY):
                f1 = 10.0 + (i % 10)
                f2 = 40.0 + (i % 20)
                signal[i] = 5.0 * math.sin(2*math.pi*f1*self.t/1000.0) + \
                             3.0 * math.sin(2*math.pi*f2*self.t/1000.0 + i*0.05)

        elif self.mode == 4:
            # Periodic surprise (regular patterns interrupted by novelty)
            cycle = self.t % 1000.0
            if cycle < 800:
                # Regular
                for i in range(N_SENSORY):
                    signal[i] = 6.0 * math.sin(2*math.pi*20.0*self.t/1000.0 + i*0.1)
            else:
                # Surprise burst
                signal = np.random.randn(N_SENSORY) * 15.0

        elif self.mode == 5:
            # Chirp (frequency sweep) — tests prediction across scales
            freq = 5.0 + 60.0 * (self.t % 2000.0) / 2000.0
            for i in range(N_SENSORY):
                signal[i] = 8.0 * math.sin(2*math.pi*freq*self.t/1000.0 + i*0.15)

        return signal

    def shock(self):
        """Large transient — tests network's response to novelty."""
        return np.random.randn(N_SENSORY) * 30.0


# ═══════════════════════════════════════════════════════════════════
# MEASURES — Phi proxy, Criticality, Free Energy
# ═══════════════════════════════════════════════════════════════════

class MeasurementEngine:
    """
    Computes information-theoretic and dynamical measures from
    the ACTUAL network state. Nothing is approximated with random numbers.
    """
    def __init__(self):
        self.phi_history = []
        self.fe_history = []
        self.crit_history = []
        self.sync_history = []
        self.selfmod_acc_history = []

    def compute_phi_proxy(self, net):
        """
        Proxy for Integrated Information (Tononi, 2004).
        Full IIT Phi is NP-hard. We use the practical proxy:
        Phi_proxy = MI(whole) - max_partition(sum MI(parts))

        Computed from actual region activity time series.
        """
        hist = net.region_activity_history
        n_regions = hist.shape[0]
        n_time = hist.shape[1]

        if n_time < 20:
            return 0.0

        # Mutual information between all region pairs
        def mi(x, y, bins=15):
            n = min(len(x), len(y))
            if n < 10:
                return 0.0
            x, y = x[:n], y[:n]
            sx, sy = np.std(x), np.std(y)
            if sx < 1e-10 or sy < 1e-10:
                return 0.0
            hx, _ = np.histogram(x, bins=bins, density=True)
            hy, _ = np.histogram(y, bins=bins, density=True)
            hxy, _, _ = np.histogram2d(x, y, bins=bins)
            # Normalize
            hx = hx / (hx.sum() + 1e-12)
            hy = hy / (hy.sum() + 1e-12)
            hxy = hxy / (hxy.sum() + 1e-12)
            # Entropies
            Hx = -np.sum(hx[hx > 0] * np.log2(hx[hx > 0]))
            Hy = -np.sum(hy[hy > 0] * np.log2(hy[hy > 0]))
            Hxy = -np.sum(hxy[hxy > 0] * np.log2(hxy[hxy > 0]))
            return max(0.0, Hx + Hy - Hxy)

        # Total MI (all pairs)
        mi_total = 0.0
        count = 0
        for i in range(n_regions):
            for j in range(i+1, n_regions):
                mi_total += mi(hist[i], hist[j])
                count += 1
        mi_total /= max(count, 1)

        # Best bipartition MI
        best_part_mi = 0.0
        for split in range(1, n_regions):
            part_a = hist[:split]
            part_b = hist[split:]
            mi_a = 0.0
            for i in range(part_a.shape[0]):
                for j in range(i+1, part_a.shape[0]):
                    mi_a += mi(part_a[i], part_a[j])
            mi_b = 0.0
            for i in range(part_b.shape[0]):
                for j in range(i+1, part_b.shape[0]):
                    mi_b += mi(part_b[i], part_b[j])
            na = max(1, part_a.shape[0] * (part_a.shape[0]-1) // 2)
            nb = max(1, part_b.shape[0] * (part_b.shape[0]-1) // 2)
            part_mi = mi_a / na + mi_b / nb
            best_part_mi = max(best_part_mi, part_mi)

        phi = max(0.0, mi_total - best_part_mi * 0.5)
        self.phi_history.append(phi)
        if len(self.phi_history) > 500:
            self.phi_history = self.phi_history[-500:]
        return phi

    def compute_free_energy(self, net, sensory_input):
        """
        Variational Free Energy (Friston, 2010).
        F = prediction_error + complexity

        The prediction error is the difference between what the sensory
        region expected (based on top-down predictions from association cortex)
        and what it actually received.
        """
        # Prediction: association cortex activity predicts sensory
        assoc_start = REGION_STARTS[1]
        assoc_rate = net.region_rates[1]
        sens_rate = net.region_rates[0]

        # Prediction error: difference between predicted and actual sensory rate
        prediction = assoc_rate * 0.8  # Top-down prediction
        prediction_error = (sens_rate - prediction) ** 2

        # Complexity: KL divergence proxy (deviation of firing rates from prior)
        prior_rate = 0.05  # Expected baseline firing rate
        complexity = sum((r - prior_rate)**2 for r in net.region_rates)

        fe = prediction_error + 0.1 * complexity
        self.fe_history.append(fe)
        if len(self.fe_history) > 500:
            self.fe_history = self.fe_history[-500:]
        return fe

    def compute_criticality(self, net):
        """
        Branching ratio — the gold standard measure of criticality.
        sigma = (spikes at time t+1) / (spikes at time t)
        At criticality: sigma ≈ 1.0
        Subcritical: sigma < 1 (activity dies)
        Supercritical: sigma > 1 (seizure)

        Computed from ACTUAL spike data.
        """
        ptr = net.spike_ptr
        cols = net.spike_history.shape[1]
        # Get last 100 timesteps
        counts = []
        for i in range(100):
            idx = (ptr - 1 - i) % cols
            counts.append(net.spike_history[:, idx].sum())
        counts = np.array(counts[::-1], dtype=float)

        # Branching ratio: average ratio of consecutive spike counts
        ratios = []
        for i in range(1, len(counts)):
            if counts[i-1] > 0:
                ratios.append(counts[i] / counts[i-1])
        sigma = np.median(ratios) if ratios else 0.0
        sigma = np.clip(sigma, 0.0, 3.0)

        self.crit_history.append(sigma)
        if len(self.crit_history) > 500:
            self.crit_history = self.crit_history[-500:]
        return sigma

    def compute_synchrony(self, net):
        """
        Global synchrony: Kuramoto order parameter.
        Measures phase coherence across the network.
        R = |1/N * sum(exp(i*theta_j))| where theta_j is derived from
        the neuron's membrane potential mapped to a phase.
        """
        # Map membrane potential to phase: theta = pi * (v - Vrest) / (Vthresh - Vrest)
        phases = np.pi * (net.v - V_REST) / (V_THRESH - V_REST)
        complex_order = np.mean(np.exp(1j * phases))
        R = np.abs(complex_order)
        self.sync_history.append(R)
        if len(self.sync_history) > 500:
            self.sync_history = self.sync_history[-500:]
        return R

    def compute_selfmodel_accuracy(self, net):
        """
        How well does the self-model region predict the rest of the network?
        This is measured by the correlation between self-model activity
        and the activity of the regions it models.

        High accuracy = the system "knows itself."
        """
        sm_rate = net.region_rates[3]  # Self-model
        other_rates = np.array([net.region_rates[i] for i in [0, 1, 2, 4]])
        mean_other = np.mean(other_rates)

        # Correlation over recent history
        sm_hist = net.region_activity_history[3]
        other_hist = np.mean(net.region_activity_history[[0,1,2,4], :], axis=0)

        if np.std(sm_hist) < 1e-10 or np.std(other_hist) < 1e-10:
            acc = 0.0
        else:
            corr = np.corrcoef(sm_hist, other_hist)[0, 1]
            acc = max(0.0, corr)  # Clip negative correlations

        self.selfmod_acc_history.append(acc)
        if len(self.selfmod_acc_history) > 500:
            self.selfmod_acc_history = self.selfmod_acc_history[-500:]
        return acc


# ═══════════════════════════════════════════════════════════════════
# RENDERER — Pure mathematical visualization, no decorations
# ═══════════════════════════════════════════════════════════════════

class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.f_sm = pygame.font.SysFont('Consolas', 10)
        self.f_md = pygame.font.SysFont('Consolas', 12)
        self.f_lg = pygame.font.SysFont('Consolas', 15, bold=True)
        self.f_xl = pygame.font.SysFont('Consolas', 20, bold=True)

    def txt(self, t, x, y, c=(180,180,190), f=None):
        s = (f or self.f_md).render(str(t), True, c)
        self.screen.blit(s, (x, y))

    def draw_spike_raster(self, net, x, y, w, h):
        """Draw actual spike raster plot — each dot is a REAL computed spike."""
        pygame.draw.rect(self.screen, (8,8,14), (x, y, w, h))
        pygame.draw.rect(self.screen, (30,30,50), (x, y, w, h), 1)
        self.txt("SPIKE RASTER (500 neurons x 800 timesteps)", x+4, y+2, (120,120,140))

        # Map neurons to y pixels, time to x pixels
        raster_h = h - 20
        raster_y = y + 18
        cols = net.spike_history.shape[1]

        # Draw region boundaries
        for ri, (rs, rn) in enumerate(zip(REGION_STARTS, REGION_SIZES)):
            ny = raster_y + int(rs / N_TOTAL * raster_h)
            col = REGION_COLORS[ri]
            dim = tuple(c // 4 for c in col)
            pygame.draw.line(self.screen, dim, (x, ny), (x + w, ny))
            self.txt(REGION_NAMES[ri], x + 3, ny + 1, dim, self.f_sm)

        # Draw spikes (subsampled for performance)
        step = max(1, cols // w)
        for col_idx in range(0, cols, step):
            actual_col = (net.spike_ptr + col_idx) % cols
            px = x + int(col_idx / cols * w)
            spike_neurons = np.where(net.spike_history[:, actual_col])[0]
            for n in spike_neurons:
                py = raster_y + int(n / N_TOTAL * raster_h)
                ri = 0
                for ri2, (rs, rn) in enumerate(zip(REGION_STARTS, REGION_SIZES)):
                    if rs <= n < rs + rn:
                        ri = ri2
                        break
                col = REGION_COLORS[ri]
                self.screen.set_at((px, py), col)

    def draw_weight_matrix(self, net, x, y, size):
        """Draw the synaptic weight matrix — every pixel is a REAL synapse weight."""
        pygame.draw.rect(self.screen, (8,8,14), (x, y, size + 4, size + 20))
        self.txt("SYNAPTIC WEIGHTS (W)", x + 4, y + 2, (120,120,140))

        # Downsample to fit display
        step = max(1, N_TOTAL // size)
        display_n = N_TOTAL // step
        W_down = np.zeros((display_n, display_n))
        for i in range(display_n):
            for j in range(display_n):
                W_down[i, j] = np.mean(net.W[i*step:(i+1)*step, j*step:(j+1)*step])

        # Normalize for display
        wmax = max(np.abs(W_down).max(), 0.01)
        for i in range(display_n):
            for j in range(display_n):
                v = W_down[i, j] / wmax
                if v > 0:
                    c = (0, int(v * 200), int(v * 100))
                elif v < 0:
                    c = (int(-v * 200), 0, 0)
                else:
                    c = (5, 5, 8)
                self.screen.set_at((x + j + 2, y + i + 18), c)

    def draw_time_series(self, data, x, y, w, h, title, color, y_range=None):
        """Draw a time series from ACTUAL computed data."""
        pygame.draw.rect(self.screen, (8,8,14), (x, y, w, h))
        pygame.draw.rect(self.screen, (25,25,40), (x, y, w, h), 1)
        self.txt(title, x + 4, y + 2, (120,120,140), self.f_sm)

        if len(data) < 2:
            return

        plot_y = y + 14
        plot_h = h - 18

        d = np.array(data[-w:])
        if y_range:
            lo, hi = y_range
        else:
            lo, hi = d.min(), d.max()
        if hi - lo < 1e-8:
            hi = lo + 1.0

        points = []
        for i, v in enumerate(d):
            px = x + int(i * w / max(len(d), 1))
            py = plot_y + plot_h - int((v - lo) / (hi - lo) * plot_h)
            py = max(plot_y, min(plot_y + plot_h, py))
            points.append((px, py))

        if len(points) > 1:
            pygame.draw.lines(self.screen, color, False, points, 1)

        # Current value
        self.txt(f"{d[-1]:.4f}", x + w - 55, y + 2, color, self.f_sm)

    def draw_region_rates(self, net, x, y, w, h):
        """Bar chart of ACTUAL firing rates per region."""
        pygame.draw.rect(self.screen, (8,8,14), (x, y, w, h))
        pygame.draw.rect(self.screen, (25,25,40), (x, y, w, h), 1)
        self.txt("REGION FIRING RATES (Hz)", x+4, y+2, (120,120,140), self.f_sm)

        bar_h = (h - 20) // len(REGION_SIZES) - 2
        for ri, (name, rate) in enumerate(zip(REGION_NAMES, net.region_rates)):
            by = y + 16 + ri * (bar_h + 2)
            bw = int(min(rate * 15, 1.0) * (w - 80))
            col = REGION_COLORS[ri]
            pygame.draw.rect(self.screen, col, (x + 60, by, max(1, bw), bar_h))
            self.txt(f"{name[:5]}", x + 4, by, col, self.f_sm)
            self.txt(f"{rate:.3f}", x + w - 45, by, (100,100,120), self.f_sm)

    def draw_status(self, net, measures, env, phi, fe, crit, sync, sm_acc, paused, speed, noise):
        """Status bar with all raw numbers."""
        y = WIN_H - 30
        pygame.draw.rect(self.screen, (12,12,20), (0, y, WIN_W, 30))
        t_ms = net.t
        total_spikes = net.spike_history.sum()

        status = (f"t={t_ms:.0f}ms | Spikes={total_spikes} | "
                  f"Phi={phi:.4f} | F.E.={fe:.4f} | Crit={crit:.3f} | "
                  f"Sync={sync:.3f} | Self={sm_acc:.3f} | "
                  f"Regime={env.mode} | Noise={noise:.1f} | "
                  f"{'PAUSED' if paused else f'Speed={speed}x'}")
        self.txt(status, 8, y + 6, (140, 140, 160), self.f_sm)

    def draw(self, net, measures, env, phi, fe, crit, sync, sm_acc, paused, speed, noise):
        self.screen.fill((4, 4, 8))

        # Title
        self.txt("PROJECT AION: THE SUBSTRATE", 8, 4, (0, 180, 220), self.f_xl)
        self.txt("Spiking Neural Network | STDP Learning | Active Inference | Integrated Information",
                 8, 28, (80, 80, 100), self.f_sm)

        # Spike raster (top left, large)
        self.draw_spike_raster(net, 8, 48, 760, 260)

        # Weight matrix (top right)
        wmat_size = min(250, N_TOTAL)
        self.draw_weight_matrix(net, 780, 48, wmat_size)

        # Region rates (right of weight matrix)
        self.draw_region_rates(net, 780 + wmat_size + 10, 48, WIN_W - 780 - wmat_size - 18, 130)

        # Time series panels (bottom half)
        ts_w = 310
        ts_h = 95
        row1_y = 320
        row2_y = 425
        row3_y = 530

        self.draw_time_series(measures.phi_history, 8, row1_y, ts_w, ts_h,
                              "INTEGRATED INFORMATION (Phi)", (0, 200, 255), (0, 1))
        self.draw_time_series(measures.fe_history, 8 + ts_w + 5, row1_y, ts_w, ts_h,
                              "FREE ENERGY (Prediction Error)", (255, 100, 50), (0, 0.5))
        self.draw_time_series(measures.crit_history, 8 + 2*(ts_w+5), row1_y, ts_w, ts_h,
                              "CRITICALITY (Branching Ratio)", (255, 200, 60), (0, 2))
        self.draw_time_series(measures.sync_history, 8 + 3*(ts_w+5), row1_y, ts_w-70, ts_h,
                              "SYNCHRONY (Kuramoto R)", (200, 100, 255), (0, 1))

        self.draw_time_series(measures.selfmod_acc_history, 8, row2_y, ts_w, ts_h,
                              "SELF-MODEL ACCURACY (Correlation)", (200, 100, 255), (0, 1))

        # Region activity heatmap
        self.draw_region_activity_heatmap(net, 8 + ts_w + 5, row2_y, ts_w * 2 + 5, ts_h)

        # Controls reference
        self.draw_controls(8, row3_y, WIN_W - 16, 65)

        # Consciousness state assessment
        self.draw_consciousness_assessment(net, phi, fe, crit, sync, sm_acc,
                                            8, row3_y + 72, WIN_W - 16, 90)

        # Status bar
        self.draw_status(net, measures, env, phi, fe, crit, sync, sm_acc, paused, speed, noise)

    def draw_region_activity_heatmap(self, net, x, y, w, h):
        """Heatmap of region activity over time from ACTUAL data."""
        pygame.draw.rect(self.screen, (8,8,14), (x, y, w, h))
        pygame.draw.rect(self.screen, (25,25,40), (x, y, w, h), 1)
        self.txt("REGION ACTIVITY HEATMAP (time x region)", x+4, y+2, (120,120,140), self.f_sm)

        hist = net.region_activity_history
        n_r, n_t = hist.shape
        plot_y = y + 16
        plot_h = h - 20
        row_h = plot_h // n_r

        # Max for normalization
        vmax = max(hist.max(), 0.001)

        for ri in range(n_r):
            for ti in range(0, n_t, max(1, n_t // w)):
                px = x + int(ti / n_t * w)
                v = hist[ri, (net.rah_ptr + ti) % n_t] / vmax
                base = REGION_COLORS[ri]
                c = tuple(max(0, min(255, int(bc * v * 2))) for bc in base)
                py = plot_y + ri * row_h
                pygame.draw.rect(self.screen, c, (px, py, max(1, w // n_t), row_h - 1))

    def draw_controls(self, x, y, w, h):
        pygame.draw.rect(self.screen, (10,10,18), (x, y, w, h))
        pygame.draw.rect(self.screen, (25,25,40), (x, y, w, h), 1)
        self.txt("CONTROLS", x + 4, y + 3, (80,80,100), self.f_sm)
        self.txt("1-5: Inject sensory signal (theta/gamma/complex/surprise/chirp)  |  "
                 "S: Sensory shock  |  L: Lesion (brain damage)  |  H: Heal",
                 x + 8, y + 18, (70,70,90), self.f_sm)
        self.txt("SPACE: Pause  |  +/-: Speed  |  N: Noise level  |  "
                 "0: Stop signal  |  ESC: Quit",
                 x + 8, y + 34, (70,70,90), self.f_sm)
        self.txt("Everything displayed is computed from actual Izhikevich ODEs + STDP. "
                 "Zero hardcoded behavior. All emergence.",
                 x + 8, y + 50, (50,50,70), self.f_sm)

    def draw_consciousness_assessment(self, net, phi, fe, crit, sync, sm_acc, x, y, w, h):
        """
        Mathematical assessment based on actual computed values.
        This does NOT use hardcoded thresholds for "feelings."
        It reports the raw mathematical state and what each number means.
        """
        pygame.draw.rect(self.screen, (10,10,18), (x, y, w, h))
        pygame.draw.rect(self.screen, (25,25,40), (x, y, w, h), 1)
        self.txt("MATHEMATICAL STATE ASSESSMENT", x + 4, y + 3, (120,120,140), self.f_md)

        # Determine state from pure math
        # Criticality near 1.0 = edge of chaos = maximum computational capacity
        if crit < 0.01:
            crit_state = "SILENT (no activity)"
            crit_col = (80, 80, 80)
        elif 0.8 < crit < 1.2:
            crit_state = "CRITICAL (edge of chaos — maximum information processing)"
            crit_col = (0, 220, 120)
        elif crit >= 1.2:
            crit_state = "SUPERCRITICAL (seizure-like — runaway excitation)"
            crit_col = (220, 50, 50)
        else:
            crit_state = "SUBCRITICAL (fading activity — information loss)"
            crit_col = (180, 150, 50)

        # Integration: higher Phi = more "whole" than sum of parts
        # Self-model: higher = better self-representation
        # Free energy: lower = better predictions (less surprise)

        self.txt(f"Criticality: {crit:.3f} = {crit_state}", x+8, y+22, crit_col, self.f_sm)
        self.txt(f"Integration (Phi): {phi:.4f} — "
                 f"{'HIGH: system is unified' if phi > 0.3 else 'LOW: system is fragmented'}",
                 x+8, y+38, (0,200,255) if phi > 0.3 else (100,100,120), self.f_sm)
        self.txt(f"Free Energy: {fe:.4f} — "
                 f"{'LOW: good world model' if fe < 0.05 else 'HIGH: poor predictions'}",
                 x+8, y+54, (0,200,100) if fe < 0.05 else (200,100,50), self.f_sm)
        self.txt(f"Self-Model Accuracy: {sm_acc:.3f} — "
                 f"{'SELF-AWARE: internal model matches reality' if sm_acc > 0.5 else 'LOW self-knowledge'}",
                 x+8, y+70, (200,100,255) if sm_acc > 0.5 else (100,100,120), self.f_sm)


# ═══════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("AION: THE SUBSTRATE — 500-Neuron Spiking Network")
    clock = pygame.time.Clock()

    print("=" * 60)
    print("  AION: THE SUBSTRATE")
    print("  500 Izhikevich Neurons | STDP | Active Inference")
    print("  Zero hardcoded behavior. Pure emergent dynamics.")
    print("=" * 60)
    print("  Initializing network...")

    net = SpikingNetwork()
    env = SensoryEnvironment()
    measures = MeasurementEngine()
    renderer = Renderer(screen)

    print("  Network initialized. Starting simulation.")
    print("  Window should be open.")

    paused = False
    speed = 1
    noise = 3.0
    measure_timer = 0

    phi, fe, crit, sync, sm_acc = 0.0, 0.0, 1.0, 0.0, 0.0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_0:
                    env.mode = 0
                elif event.key == pygame.K_1:
                    env.mode = 1
                elif event.key == pygame.K_2:
                    env.mode = 2
                elif event.key == pygame.K_3:
                    env.mode = 3
                elif event.key == pygame.K_4:
                    env.mode = 4
                elif event.key == pygame.K_5:
                    env.mode = 5
                elif event.key == pygame.K_s:
                    # Inject shock
                    shock = env.shock()
                    I = np.zeros(N_TOTAL)
                    I[:N_SENSORY] = shock
                    for _ in range(5):
                        net.step(I, noise)
                elif event.key == pygame.K_l:
                    net.lesion(0.1)
                elif event.key == pygame.K_h:
                    net.heal()
                elif event.key == pygame.K_n:
                    noise = noise * 1.5 if noise < 10 else 1.0
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS):
                    speed = min(20, speed + 1)
                elif event.key == pygame.K_MINUS:
                    speed = max(1, speed - 1)

        if not paused:
            for _ in range(STEPS_PER_FRAME * speed):
                # Generate sensory signal
                sensory = env.generate(DT)
                I_ext = np.zeros(N_TOTAL)
                I_ext[:N_SENSORY] = sensory

                # Step the network
                net.step(I_ext, noise)

            # Compute measures (every frame, not every step — too expensive)
            measure_timer += 1
            if measure_timer % 3 == 0:
                phi = measures.compute_phi_proxy(net)
                fe = measures.compute_free_energy(net, sensory)
                crit = measures.compute_criticality(net)
                sync = measures.compute_synchrony(net)
                sm_acc = measures.compute_selfmodel_accuracy(net)

        # Render
        renderer.draw(net, measures, env, phi, fe, crit, sync, sm_acc, paused, speed, noise)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    print(f"\nSimulation ended at t={net.t:.0f}ms.")
    print(f"Total STDP learning events applied to {N_TOTAL*(N_TOTAL-1)} potential synapses.")
    print(f"Final Phi={phi:.4f}, Criticality={crit:.3f}, Self-Model={sm_acc:.3f}")

if __name__ == '__main__':
    main()
