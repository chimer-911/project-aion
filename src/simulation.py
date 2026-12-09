"""
PROJECT AION — Computational Simulation
A Mathematical Architecture of Consciousness

This simulation implements the mathematical framework described in the AION document.
It models a conscious-like dynamical system with:
  - Multi-scale neural dynamics (SDE integration via Euler-Maruyama)
  - Dynamic network connectivity A(t) = A[X(t)]
  - Information-theoretic measures (entropy, mutual information, Φ proxy)
  - Global workspace with competitive ignition
  - Hierarchical predictive coding (3 levels)
  - Recursive self-model (3 depth levels)
  - Memory (working memory, episodic traces)
  - Attention (softmax competition)
  - Emotion/valence state
  - Multiple consciousness regimes (waking, sleep, anesthesia, flow, dissociation)
  - Phase transition analysis

Epistemic status: This is a mathematical *model*, not a claim about consciousness.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import os
import warnings
warnings.filterwarnings('ignore')

# ─── Configuration ──────────────────────────────────────────────
OUT_DIR = r"C:\Users\aryam\.gemini\antigravity\scratch\project-aion\visualizations"
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)

# Visual style
plt.style.use('dark_background')
plt.rcParams.update({
    'figure.facecolor': '#0a0a0f',
    'axes.facecolor': '#0a0a0f',
    'savefig.facecolor': '#0a0a0f',
    'text.color': '#e0e0e0',
    'axes.labelcolor': '#c0c0c0',
    'xtick.color': '#a0a0a0',
    'ytick.color': '#a0a0a0',
    'axes.edgecolor': '#404050',
    'grid.color': '#202030',
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

REGIME_COLORS = {
    'Waking':      '#00d4ff',
    'Sleep':       '#6a5acd',
    'Anesthesia':  '#ff4040',
    'Flow':        '#00ff88',
    'Dissociation':'#ff8c00',
}

# ─── Simulation Parameters ─────────────────────────────────────
N_REGIONS = 8                # Neural populations / brain regions
N_STEPS   = 5000             # Total timesteps
DT        = 0.02             # Time step (seconds)
N_PRED_LEVELS = 3            # Predictive processing hierarchy depth
N_SELF_LEVELS = 3            # Self-model recursion depth
WM_CAPACITY = 4              # Working memory capacity

REGION_NAMES = ['V1/V2', 'IT/Fusiform', 'Auditory', 'PFC-dlPFC',
                'PPC', 'Insula', 'Hippocampus', 'Thalamus']

# Regime parameters: (coupling, noise_scale, self_model_gain, gw_threshold,
#                      pred_precision, recurrence_strength, inhibition)
REGIME_PARAMS = {
    'Waking':       dict(coupling=0.35, noise=0.12, self_gain=0.8, gw_thresh=0.55,
                         precision=1.0, recurrence=0.6, inhibition=0.3),
    'Sleep':        dict(coupling=0.15, noise=0.25, self_gain=0.2, gw_thresh=0.9,
                         precision=0.3, recurrence=0.3, inhibition=0.5),
    'Anesthesia':   dict(coupling=0.05, noise=0.05, self_gain=0.05, gw_thresh=1.5,
                         precision=0.1, recurrence=0.1, inhibition=0.8),
    'Flow':         dict(coupling=0.40, noise=0.08, self_gain=0.4, gw_thresh=0.40,
                         precision=1.5, recurrence=0.7, inhibition=0.2),
    'Dissociation': dict(coupling=0.10, noise=0.15, self_gain=0.3, gw_thresh=0.60,
                         precision=0.6, recurrence=0.4, inhibition=0.6),
}

REGIMES = list(REGIME_PARAMS.keys())
STEPS_PER_REGIME = N_STEPS // len(REGIMES)

# ─── Structural Connectivity ───────────────────────────────────
# Approximate human connectome topology (simplified 8-region)
#  V1  IT  Aud PFC PPC Ins Hip Tha
A_STRUCT = np.array([
    [0.0, 0.6, 0.1, 0.2, 0.4, 0.1, 0.1, 0.5],  # V1
    [0.5, 0.0, 0.1, 0.4, 0.3, 0.2, 0.3, 0.3],  # IT
    [0.1, 0.1, 0.0, 0.3, 0.2, 0.2, 0.1, 0.4],  # Aud
    [0.3, 0.4, 0.3, 0.0, 0.5, 0.4, 0.4, 0.3],  # PFC
    [0.4, 0.3, 0.2, 0.5, 0.0, 0.2, 0.3, 0.3],  # PPC
    [0.1, 0.2, 0.2, 0.3, 0.2, 0.0, 0.3, 0.3],  # Insula
    [0.1, 0.3, 0.1, 0.3, 0.3, 0.2, 0.0, 0.4],  # Hippocampus
    [0.5, 0.3, 0.4, 0.3, 0.3, 0.3, 0.3, 0.0],  # Thalamus
])

# ─── Helper Functions ──────────────────────────────────────────

def sigmoid(x, gain=1.0, threshold=0.0):
    return 1.0 / (1.0 + np.exp(-gain * (x - threshold)))

def softmax(x, beta=5.0):
    ex = np.exp(beta * (x - np.max(x)))
    return ex / (ex.sum() + 1e-12)

def entropy_from_signal(x, n_bins=20):
    """Estimate Shannon entropy from a 1D signal."""
    counts, _ = np.histogram(x, bins=n_bins, density=False)
    p = counts / (counts.sum() + 1e-12)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def mutual_info_proxy(x, y, n_bins=15):
    """Estimate MI between two 1D signals using histogram method."""
    H_x = entropy_from_signal(x, n_bins)
    H_y = entropy_from_signal(y, n_bins)
    hist_2d, _, _ = np.histogram2d(x, y, bins=n_bins)
    p_xy = hist_2d / (hist_2d.sum() + 1e-12)
    p_xy = p_xy[p_xy > 0]
    H_xy = -np.sum(p_xy * np.log2(p_xy))
    return max(0, H_x + H_y - H_xy)

def phi_proxy(X_window):
    """
    Compute a proxy for integrated information Φ*.
    Φ* = I(X_t; X_{t+1}) - max_partition Σ I(X^k_t; X^k_{t+1})
    We use geometric mean of MI across the minimum information bipartition.
    """
    n = X_window.shape[0]
    if n < 2 or X_window.shape[1] < 10:
        return 0.0
    # Total MI between consecutive time steps
    mid = X_window.shape[1] // 2
    X_past = X_window[:, :mid].flatten()
    X_future = X_window[:, mid:].flatten()
    mi_total = mutual_info_proxy(X_past, X_future, 12)

    # Best bipartition MI (try splitting at each point)
    best_partition_mi = 0.0
    for split in range(1, n):
        part_a_past = X_window[:split, :mid].flatten()
        part_a_fut  = X_window[:split, mid:].flatten()
        part_b_past = X_window[split:, :mid].flatten()
        part_b_fut  = X_window[split:, mid:].flatten()
        mi_a = mutual_info_proxy(part_a_past, part_a_fut, 10)
        mi_b = mutual_info_proxy(part_b_past, part_b_fut, 10)
        best_partition_mi = max(best_partition_mi, mi_a + mi_b)

    return max(0, mi_total - best_partition_mi)


# ═══════════════════════════════════════════════════════════════
# MAIN SIMULATION
# ═══════════════════════════════════════════════════════════════
print("=" * 60)
print("  PROJECT AION — Consciousness Simulation")
print("=" * 60)

# ─── Storage arrays ────────────────────────────────────────────
X          = np.zeros((N_REGIONS, N_STEPS))     # Neural state
A_eff      = np.zeros((N_REGIONS, N_REGIONS, N_STEPS))  # Effective connectivity
W_gw       = np.zeros((N_REGIONS, N_STEPS))     # Global workspace
alpha_att  = np.zeros((N_REGIONS, N_STEPS))     # Attention weights
pred_err   = np.zeros((N_PRED_LEVELS, N_STEPS)) # Prediction errors
self_model = np.zeros((N_SELF_LEVELS, N_STEPS)) # Self-model levels
emotion    = np.zeros((2, N_STEPS))             # Valence, Arousal
entropy_t  = np.zeros(N_STEPS)                  # Entropy over time
phi_t      = np.zeros(N_STEPS)                  # Integrated info proxy
mi_global  = np.zeros(N_STEPS)                  # Global mutual information
ignition   = np.zeros(N_STEPS)                  # Global workspace ignition events
regime_idx = np.zeros(N_STEPS, dtype=int)       # Which regime

# Working memory buffer
wm_buffer = np.zeros((WM_CAPACITY, N_REGIONS))
episodic   = []  # List of episodic memory snapshots

# Initial state: random near origin
X[:, 0] = np.random.randn(N_REGIONS) * 0.1

# ─── Sensory input (simulated environment) ─────────────────────
t_arr = np.arange(N_STEPS) * DT
sensory_input = (
    0.3 * np.sin(2 * np.pi * 0.5 * t_arr)[:, None] * np.array([1, 0.8, 0.3, 0, 0, 0.1, 0, 0.5]) +
    0.2 * np.sin(2 * np.pi * 1.7 * t_arr)[:, None] * np.array([0.2, 0.1, 1, 0, 0, 0.2, 0, 0.3]) +
    0.1 * np.random.randn(N_STEPS, N_REGIONS)
).T  # shape: (N_REGIONS, N_STEPS)

# ─── Prediction targets for hierarchical predictive coding ─────
pred_state = np.zeros((N_PRED_LEVELS, N_STEPS))  # Internal predictions

# ─── Run simulation ────────────────────────────────────────────
print("\nSimulating neural dynamics across 5 consciousness regimes...")
for t in range(1, N_STEPS):
    # Determine current regime
    r_idx = min(t // STEPS_PER_REGIME, len(REGIMES) - 1)
    regime_idx[t] = r_idx
    regime = REGIMES[r_idx]
    p = REGIME_PARAMS[regime]

    # ── 1. Effective connectivity: A(t) = A_struct * Γ(X(t)) ──
    # Modulation depends on current neural state
    gamma = sigmoid(X[:, t-1], gain=2.0, threshold=0.0)
    A_t = A_STRUCT * np.outer(gamma, gamma) * p['coupling']
    # Add recurrence
    np.fill_diagonal(A_t, p['recurrence'])
    # Apply inhibition
    A_t -= p['inhibition'] * np.eye(N_REGIONS)
    A_eff[:, :, t] = A_t

    # ── 2. Neural dynamics: dX = F(X,u,θ)dt + σdW ──
    # Euler-Maruyama step
    drift = (
        -0.1 * X[:, t-1]                          # Decay
        + A_t @ np.tanh(X[:, t-1])                 # Interaction (via effective connectivity)
        + 0.3 * sensory_input[:, t]                 # Sensory input
        + 0.1 * W_gw[:, t-1]                       # Global workspace feedback
    )
    diffusion = p['noise'] * np.random.randn(N_REGIONS)
    X[:, t] = X[:, t-1] + drift * DT + diffusion * np.sqrt(DT)

    # ── 3. Attention (softmax competition) ──
    salience = np.abs(X[:, t]) + 0.5 * np.abs(sensory_input[:, t])
    alpha_att[:, t] = softmax(salience, beta=4.0)

    # ── 4. Global workspace dynamics ──
    # Modules compete for access; ignition when salience exceeds threshold
    module_strength = alpha_att[:, t] * np.abs(X[:, t])
    winner = np.argmax(module_strength)
    if module_strength[winner] > p['gw_thresh']:
        # IGNITION — broadcast winner's content
        W_gw[:, t] = 0.3 * W_gw[:, t-1] + 0.7 * X[:, t] * alpha_att[:, t]
        ignition[t] = 1.0
    else:
        # No ignition — workspace decays
        W_gw[:, t] = 0.8 * W_gw[:, t-1]

    # ── 5. Hierarchical predictive coding ──
    # Level 0: prediction of sensory input
    pred_state[0, t] = np.mean(X[:4, t])  # Low-level prediction from early regions
    pred_err[0, t] = np.abs(np.mean(sensory_input[:4, t]) - pred_state[0, t]) * p['precision']

    # Level 1: prediction of prediction errors
    pred_state[1, t] = 0.9 * pred_state[1, t-1] + 0.1 * pred_err[0, t]
    pred_err[1, t] = np.abs(pred_err[0, t] - pred_state[1, t]) * p['precision'] * 0.7

    # Level 2: highest-order prediction
    pred_state[2, t] = 0.95 * pred_state[2, t-1] + 0.05 * pred_err[1, t]
    pred_err[2, t] = np.abs(pred_err[1, t] - pred_state[2, t]) * p['precision'] * 0.5

    # ── 6. Recursive self-model ──
    # M0 = world model (how well can system predict external input)
    self_model[0, t] = 0.9 * self_model[0, t-1] + 0.1 * (1.0 - np.mean(pred_err[0, t]))
    # M1 = self-in-world (awareness of own prediction process)
    self_model[1, t] = (0.85 * self_model[1, t-1] +
                        0.15 * self_model[0, t] * p['self_gain'])
    # M2 = model of self-modeling (meta-awareness)
    self_model[2, t] = (0.9 * self_model[2, t-1] +
                        0.1 * self_model[1, t] * p['self_gain'] * 0.5)

    # ── 7. Emotion (valence, arousal) ──
    # Valence: positive when predictions are accurate, negative when errors are high
    emotion[0, t] = 0.95 * emotion[0, t-1] + 0.05 * (0.5 - np.mean(pred_err[:, t]))
    # Arousal: driven by absolute neural activity and prediction errors
    emotion[1, t] = 0.9 * emotion[1, t-1] + 0.1 * (np.mean(np.abs(X[:, t])) +
                                                      np.mean(pred_err[:, t]))

    # ── 8. Working memory (maintain recent workspace states) ──
    if ignition[t] > 0.5:
        wm_buffer = np.roll(wm_buffer, 1, axis=0)
        wm_buffer[0, :] = W_gw[:, t]
        # Episodic memory: store snapshot every ~50 ignition events
        if len(episodic) == 0 or t - episodic[-1][0] > 50:
            episodic.append((t, X[:, t].copy(), emotion[:, t].copy()))

    # ── 9. Information-theoretic measures (computed in windows) ──
    win = 50  # Window size
    if t >= win:
        X_win = X[:, t-win:t]
        # Entropy (average across regions)
        ent = np.mean([entropy_from_signal(X_win[r, :], 15) for r in range(N_REGIONS)])
        entropy_t[t] = ent
        # Global MI (average pairwise MI)
        mi_vals = []
        for i in range(0, N_REGIONS, 2):
            for j in range(i+1, N_REGIONS, 2):
                mi_vals.append(mutual_info_proxy(X_win[i, :], X_win[j, :], 12))
        mi_global[t] = np.mean(mi_vals) if mi_vals else 0
        # Integrated information proxy
        if t % 10 == 0:  # Every 10 steps (expensive)
            phi_t[t] = phi_proxy(X_win)
        else:
            phi_t[t] = phi_t[t-1]

    if t % 1000 == 0:
        print(f"  Step {t}/{N_STEPS} — Regime: {regime}")

print("  Simulation complete.\n")

# ─── Smooth Φ for plotting ─────────────────────────────────────
phi_smooth = np.convolve(phi_t, np.ones(50)/50, mode='same')

# ─── Compute consciousness vector C(t) ─────────────────────────
print("Computing consciousness dimensions vector C(t)...")
C_vec = np.zeros((10, N_STEPS))
for t in range(N_STEPS):
    p_name = REGIMES[regime_idx[t]]
    p = REGIME_PARAMS[p_name]
    C_vec[0, t] = phi_smooth[t] / (phi_smooth.max() + 1e-12)  # Integration
    C_vec[1, t] = entropy_t[t] / (entropy_t.max() + 1e-12)    # Differentiation
    C_vec[2, t] = p['recurrence']                               # Recurrence
    C_vec[3, t] = np.mean(np.abs(W_gw[:, t]))                  # Global availability
    C_vec[4, t] = self_model[2, t]                              # Self-modeling
    C_vec[5, t] = min(1.0, np.sum(np.abs(wm_buffer)) * 0.1)    # Temporal depth
    C_vec[6, t] = self_model[2, t] * 0.8                       # Metacognition
    C_vec[7, t] = np.mean(np.abs(sensory_input[:, t])) * 2     # Embodiment
    C_vec[8, t] = 1.0 - np.mean(pred_err[:, t])                # Predictive depth
    C_vec[9, t] = mi_global[t] / (mi_global.max() + 1e-12)     # Causal autonomy

# Clip all to [0,1]
C_vec = np.clip(C_vec, 0, 1)

# Order parameter χ = product of integration, differentiation, recurrence
chi_order = C_vec[0] * C_vec[1] * C_vec[2]

times = np.arange(N_STEPS) * DT


# ═══════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ═══════════════════════════════════════════════════════════════
print("Generating 15 visualizations...\n")

# Colormap for regimes along time axis
regime_color_arr = np.array([list(matplotlib.colors.to_rgb(REGIME_COLORS[REGIMES[r]]))
                              for r in regime_idx])

def add_regime_shading(ax, alpha=0.08):
    """Add colored background shading for each regime."""
    for i, regime in enumerate(REGIMES):
        start = i * STEPS_PER_REGIME * DT
        end = (i + 1) * STEPS_PER_REGIME * DT
        ax.axvspan(start, end, color=REGIME_COLORS[regime], alpha=alpha)

# ── 1. State Space Trajectory (3D PCA) ─────────────────────────
print("  [1/15] State space trajectory...")
from sklearn.decomposition import PCA
pca3 = PCA(n_components=3)
X_pca3 = pca3.fit_transform(X.T)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
for i, regime in enumerate(REGIMES):
    mask = regime_idx == i
    idx = np.where(mask)[0]
    ax.plot(X_pca3[idx, 0], X_pca3[idx, 1], X_pca3[idx, 2],
            color=REGIME_COLORS[regime], alpha=0.6, linewidth=0.5, label=regime)
    # Mark start
    ax.scatter(*X_pca3[idx[0], :], color=REGIME_COLORS[regime], s=50, marker='o', edgecolors='white')
ax.set_xlabel(f'PC1 ({pca3.explained_variance_ratio_[0]:.1%})')
ax.set_ylabel(f'PC2 ({pca3.explained_variance_ratio_[1]:.1%})')
ax.set_zlabel(f'PC3 ({pca3.explained_variance_ratio_[2]:.1%})')
ax.set_title('Conscious State-Space Trajectory $X(t)$ — PCA Projection', fontsize=14, pad=15)
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '01_state_space_trajectory.png'), bbox_inches='tight')
plt.close()

# ── 2. Neural Dynamics ─────────────────────────────────────────
print("  [2/15] Neural dynamics...")
fig, axes = plt.subplots(N_REGIONS, 1, figsize=(14, 12), sharex=True)
for r in range(N_REGIONS):
    axes[r].plot(times, X[r, :], color=plt.cm.plasma(r / N_REGIONS), linewidth=0.4)
    axes[r].set_ylabel(REGION_NAMES[r], fontsize=8, rotation=0, labelpad=60, va='center')
    axes[r].set_xlim(0, times[-1])
    add_regime_shading(axes[r], alpha=0.12)
    axes[r].tick_params(labelsize=7)
axes[-1].set_xlabel('Time (s)')
fig.suptitle('Neural Population Dynamics $X(t)$ Across Brain Regions', fontsize=14, y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(OUT_DIR, '02_neural_dynamics.png'), bbox_inches='tight')
plt.close()

# ── 3. Network Evolution ───────────────────────────────────────
print("  [3/15] Network evolution...")
fig, axes = plt.subplots(1, 5, figsize=(16, 3.5))
for i, regime in enumerate(REGIMES):
    t_mid = (i * STEPS_PER_REGIME) + STEPS_PER_REGIME // 2
    t_mid = min(t_mid, N_STEPS - 1)
    mat = A_eff[:, :, t_mid]
    im = axes[i].imshow(mat, cmap='magma', vmin=0, vmax=0.5, aspect='equal')
    axes[i].set_title(regime, color=REGIME_COLORS[regime], fontsize=11, fontweight='bold')
    axes[i].set_xticks(range(N_REGIONS))
    axes[i].set_xticklabels([n[:3] for n in REGION_NAMES], fontsize=6, rotation=45)
    axes[i].set_yticks(range(N_REGIONS))
    axes[i].set_yticklabels([n[:3] for n in REGION_NAMES], fontsize=6)
fig.suptitle('Effective Connectivity $A(t)$ — Network Snapshots per Regime', fontsize=13, y=1.02)
fig.colorbar(im, ax=axes, shrink=0.8, label='Connection Strength')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '03_network_evolution.png'), bbox_inches='tight')
plt.close()

# ── 4. Information Measures ─────────────────────────────────────
print("  [4/15] Information measures...")
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
axes[0].plot(times, entropy_t, color='#00d4ff', linewidth=0.6, alpha=0.8)
axes[0].set_ylabel('Entropy $H(X)$')
axes[0].set_title('Information-Theoretic Measures Over Time', fontsize=13)
add_regime_shading(axes[0])

axes[1].plot(times, mi_global, color='#ff8c00', linewidth=0.6, alpha=0.8)
axes[1].set_ylabel('Global MI $I(X_i; X_j)$')
add_regime_shading(axes[1])

axes[2].plot(times, phi_smooth, color='#00ff88', linewidth=0.8, alpha=0.9)
axes[2].fill_between(times, 0, phi_smooth, color='#00ff88', alpha=0.15)
axes[2].set_ylabel('$\\Phi^*$ (proxy)')
axes[2].set_xlabel('Time (s)')
add_regime_shading(axes[2])

for ax in axes:
    ax.set_xlim(0, times[-1])
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '04_information_measures.png'), bbox_inches='tight')
plt.close()

# ── 5. Global Workspace ────────────────────────────────────────
print("  [5/15] Global workspace...")
fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True,
                          gridspec_kw={'height_ratios': [3, 1]})
im = axes[0].imshow(W_gw, aspect='auto', cmap='inferno',
                     extent=[0, times[-1], N_REGIONS-0.5, -0.5],
                     interpolation='nearest')
axes[0].set_ylabel('Region')
axes[0].set_yticks(range(N_REGIONS))
axes[0].set_yticklabels(REGION_NAMES, fontsize=7)
axes[0].set_title('Global Workspace $W(t)$ — Module Activations & Ignition Events', fontsize=13)
fig.colorbar(im, ax=axes[0], shrink=0.6, label='Workspace Activation')

# Ignition events
ign_times = times[ignition > 0.5]
axes[1].eventplot([ign_times], linewidths=0.5, colors=['#ff4040'])
axes[1].set_ylabel('Ignition')
axes[1].set_xlabel('Time (s)')
axes[1].set_xlim(0, times[-1])
axes[1].set_yticks([])
add_regime_shading(axes[1])
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '05_global_workspace.png'), bbox_inches='tight')
plt.close()

# ── 6. Predictive Processing ───────────────────────────────────
print("  [6/15] Predictive processing...")
fig, ax = plt.subplots(figsize=(14, 5))
level_colors = ['#00d4ff', '#ff8c00', '#ff4040']
level_labels = ['Level 1 (Sensory)', 'Level 2 (Contextual)', 'Level 3 (Abstract)']
for lev in range(N_PRED_LEVELS):
    ax.plot(times, pred_err[lev, :], color=level_colors[lev], linewidth=0.5,
            alpha=0.7, label=level_labels[lev])
ax.set_title('Hierarchical Prediction Errors $\\epsilon^{(\\ell)}(t)$', fontsize=13)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Prediction Error (precision-weighted)')
ax.legend(fontsize=9)
ax.set_xlim(0, times[-1])
add_regime_shading(ax)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '06_predictive_processing.png'), bbox_inches='tight')
plt.close()

# ── 7. Self-Model Recursion ────────────────────────────────────
print("  [7/15] Self-model recursion...")
fig, ax = plt.subplots(figsize=(14, 5))
sm_colors = ['#6a5acd', '#00ff88', '#ff8c00']
sm_labels = ['$M_0$ (World Model)', '$M_1$ (Self-in-World)', '$M_2$ (Meta-Self)']
for lev in range(N_SELF_LEVELS):
    ax.plot(times, self_model[lev, :], color=sm_colors[lev], linewidth=0.8,
            alpha=0.8, label=sm_labels[lev])
ax.set_title('Recursive Self-Model Depth — $M_{n+1} = F(M_n)$', fontsize=13)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Model Accuracy / Depth')
ax.legend(fontsize=9)
ax.set_xlim(0, times[-1])
add_regime_shading(ax)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '07_self_model_recursion.png'), bbox_inches='tight')
plt.close()

# ── 8. Consciousness Dimensions (Radar) ────────────────────────
print("  [8/15] Consciousness dimensions...")
dim_labels = ['Integration', 'Differentiation', 'Recurrence', 'Global\nAvailability',
              'Self-Modeling', 'Temporal\nDepth', 'Metacognition', 'Embodiment',
              'Predictive\nDepth', 'Causal\nAutonomy']
n_dims = len(dim_labels)
angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
angles += angles[:1]  # Close the polygon

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'projection': 'polar'})
for i, regime in enumerate(REGIMES):
    mask = regime_idx == i
    vals = C_vec[:, mask].mean(axis=1).tolist()
    vals += vals[:1]
    ax.plot(angles, vals, 'o-', color=REGIME_COLORS[regime], linewidth=1.5,
            markersize=4, label=regime)
    ax.fill(angles, vals, color=REGIME_COLORS[regime], alpha=0.1)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(dim_labels, fontsize=8)
ax.set_title('Consciousness Dimensions Vector $\\mathbf{C}(t)$\nAveraged by Regime',
             fontsize=13, pad=25)
ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9)
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '08_consciousness_dimensions.png'), bbox_inches='tight')
plt.close()

# ── 9. Phase Transition ────────────────────────────────────────
print("  [9/15] Phase transition...")
# Use coupling strength as control parameter
ctrl_params = np.linspace(0.01, 0.6, 80)
chi_values = []
for cp in ctrl_params:
    # Quick mini-simulation for each coupling value
    X_mini = np.zeros((N_REGIONS, 200))
    X_mini[:, 0] = np.random.randn(N_REGIONS) * 0.1
    for tt in range(1, 200):
        A_t = A_STRUCT * cp
        np.fill_diagonal(A_t, 0.5)
        drift = -0.1 * X_mini[:, tt-1] + A_t @ np.tanh(X_mini[:, tt-1]) + 0.1 * np.random.randn(N_REGIONS)
        X_mini[:, tt] = X_mini[:, tt-1] + drift * DT + 0.1 * np.random.randn(N_REGIONS) * np.sqrt(DT)
    # Compute order parameter: integration × differentiation
    ent = np.mean([entropy_from_signal(X_mini[r, 50:], 12) for r in range(N_REGIONS)])
    mi_sum = 0
    for r1 in range(0, N_REGIONS, 2):
        for r2 in range(r1+1, N_REGIONS, 2):
            mi_sum += mutual_info_proxy(X_mini[r1, 50:], X_mini[r2, 50:], 10)
    mi_avg = mi_sum / max(1, (N_REGIONS // 2) * (N_REGIONS // 2 - 1) / 2)
    chi_values.append(ent * mi_avg)

chi_values = np.array(chi_values)
chi_norm = chi_values / (chi_values.max() + 1e-12)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(ctrl_params, chi_norm, 'o-', color='#00ff88', markersize=3, linewidth=1.5)
ax.fill_between(ctrl_params, 0, chi_norm, color='#00ff88', alpha=0.1)
# Mark critical region
crit_idx = np.argmax(chi_norm)
ax.axvline(ctrl_params[crit_idx], color='#ff4040', linestyle='--', alpha=0.7,
           label=f'$\\chi_c \\approx {ctrl_params[crit_idx]:.2f}$')
ax.axvspan(ctrl_params[max(0,crit_idx-5)], ctrl_params[min(len(ctrl_params)-1,crit_idx+5)],
           color='#ff4040', alpha=0.08, label='Critical region')
ax.set_xlabel('Coupling Strength (control parameter)')
ax.set_ylabel('Order Parameter $\\chi$ (normalized)')
ax.set_title('Phase Transition in Consciousness — Order Parameter vs. Control',
             fontsize=13)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '09_phase_transition.png'), bbox_inches='tight')
plt.close()

# ── 10. Phenomenal State Space (2D) ────────────────────────────
print("  [10/15] Phenomenal state space...")
pca2 = PCA(n_components=2)
X_pca2 = pca2.fit_transform(X.T)

fig, ax = plt.subplots(figsize=(10, 8))
for i, regime in enumerate(REGIMES):
    mask = regime_idx == i
    ax.scatter(X_pca2[mask, 0], X_pca2[mask, 1], c=REGIME_COLORS[regime],
               alpha=0.3, s=2, label=regime)
    # Draw trajectory line
    idx = np.where(mask)[0]
    ax.plot(X_pca2[idx, 0], X_pca2[idx, 1], color=REGIME_COLORS[regime],
            alpha=0.15, linewidth=0.3)

ax.set_xlabel(f'Phenomenal Dimension 1 ({pca2.explained_variance_ratio_[0]:.1%})')
ax.set_ylabel(f'Phenomenal Dimension 2 ({pca2.explained_variance_ratio_[1]:.1%})')
ax.set_title('Phenomenal State Space $\\mathcal{Q}$ — Trajectories by Regime', fontsize=13)
ax.legend(fontsize=9, markerscale=5)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '10_phenomenal_state_space.png'), bbox_inches='tight')
plt.close()

# ── 11. Attention and Memory ───────────────────────────────────
print("  [11/15] Attention and memory...")
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
# Attention heatmap
im = axes[0].imshow(alpha_att, aspect='auto', cmap='viridis',
                     extent=[0, times[-1], N_REGIONS-0.5, -0.5])
axes[0].set_ylabel('Region')
axes[0].set_yticks(range(N_REGIONS))
axes[0].set_yticklabels(REGION_NAMES, fontsize=7)
axes[0].set_title('Attention Allocation $\\alpha_i(t)$ and Episodic Memory Encoding', fontsize=13)
fig.colorbar(im, ax=axes[0], shrink=0.6, label='$\\alpha_i$')

# Episodic memory encoding events
if episodic:
    epi_times = [e[0] * DT for e in episodic]
    epi_valence = [e[2][0] for e in episodic]
    axes[1].scatter(epi_times, epi_valence, c='#ff8c00', s=20, alpha=0.8, zorder=5)
    axes[1].plot(epi_times, epi_valence, color='#ff8c00', alpha=0.3, linewidth=0.5)
axes[1].set_ylabel('Episodic Valence')
axes[1].set_xlabel('Time (s)')
axes[1].set_xlim(0, times[-1])
add_regime_shading(axes[1])
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '11_attention_and_memory.png'), bbox_inches='tight')
plt.close()

# ── 12. Consciousness Regimes Comparison ───────────────────────
print("  [12/15] Consciousness regimes comparison...")
dim_names_short = ['Int', 'Diff', 'Rec', 'GW', 'Self', 'Temp', 'Meta', 'Emb', 'Pred', 'Caus']
regime_means = np.zeros((len(REGIMES), 10))
for i in range(len(REGIMES)):
    mask = regime_idx == i
    regime_means[i] = C_vec[:, mask].mean(axis=1)

fig, ax = plt.subplots(figsize=(12, 6))
x_pos = np.arange(10)
width = 0.15
for i, regime in enumerate(REGIMES):
    ax.bar(x_pos + i * width, regime_means[i], width, color=REGIME_COLORS[regime],
           label=regime, alpha=0.85, edgecolor='white', linewidth=0.3)
ax.set_xticks(x_pos + width * 2)
ax.set_xticklabels(dim_names_short, fontsize=9)
ax.set_ylabel('Dimension Value')
ax.set_title('Consciousness Dimensions Across Regimes — Grouped Comparison', fontsize=13)
ax.legend(fontsize=9)
ax.set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '12_consciousness_regimes.png'), bbox_inches='tight')
plt.close()

# ── 13. Causal Structure ───────────────────────────────────────
print("  [13/15] Causal structure...")
# Compute transfer entropy proxy (Granger-like) between regions
te_matrix = np.zeros((N_REGIONS, N_REGIONS))
for i in range(N_REGIONS):
    for j in range(N_REGIONS):
        if i != j:
            # Simple: correlation between X_j(t) and X_i(t+1) controlling for X_i(t)
            x_i_past = X[i, :-1]
            x_i_fut  = X[i, 1:]
            x_j_past = X[j, :-1]
            resid_self = x_i_fut - np.polyval(np.polyfit(x_i_past, x_i_fut, 1), x_i_past)
            corr = np.abs(np.corrcoef(x_j_past, resid_self)[0, 1])
            te_matrix[i, j] = corr if not np.isnan(corr) else 0

fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(te_matrix, cmap='hot', aspect='equal')
ax.set_xticks(range(N_REGIONS))
ax.set_xticklabels(REGION_NAMES, fontsize=8, rotation=45, ha='right')
ax.set_yticks(range(N_REGIONS))
ax.set_yticklabels(REGION_NAMES, fontsize=8)
ax.set_title('Causal Influence (Transfer Entropy Proxy)\n$T_{j \\to i}$ — Directed Information Flow',
             fontsize=13)
ax.set_xlabel('Source $j$')
ax.set_ylabel('Target $i$')
fig.colorbar(im, ax=ax, shrink=0.7, label='Causal Influence Strength')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '13_causal_structure.png'), bbox_inches='tight')
plt.close()

# ── 14. Identity Continuity ────────────────────────────────────
print("  [14/15] Identity continuity...")
# Identity I(t) = weighted combination of self-model continuity,
# memory overlap, and dynamical invariant similarity
I_self = np.zeros(N_STEPS)
I_mem  = np.zeros(N_STEPS)
I_dyn  = np.zeros(N_STEPS)
ref_t = 0  # Reference time (start)
window = 100
for t in range(window, N_STEPS):
    # Self-model similarity to initial
    I_self[t] = np.exp(-np.sum((self_model[:, t] - self_model[:, ref_t])**2))
    # Dynamical invariant: correlation of recent dynamics pattern
    if t > window:
        I_dyn[t] = np.abs(np.corrcoef(X[:, t-window:t].flatten()[:200],
                                        X[:, ref_t:ref_t+window].flatten()[:200])[0, 1])
    # Memory overlap (simplified)
    I_mem[t] = max(0, 1.0 - (t - ref_t) / N_STEPS)  # Decaying overlap

I_total = 0.4 * I_self + 0.3 * I_dyn + 0.3 * I_mem
I_total = np.clip(I_total, 0, 1)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(times, I_total, color='#00d4ff', linewidth=0.8, label='$I_{\\mathrm{total}}(t)$')
ax.plot(times, I_self, color='#6a5acd', linewidth=0.5, alpha=0.6, label='Self-model')
ax.plot(times, I_dyn, color='#00ff88', linewidth=0.5, alpha=0.6, label='Dynamical invariant')
ax.plot(times, I_mem, color='#ff8c00', linewidth=0.5, alpha=0.6, label='Memory overlap')
ax.set_title('Personal Identity Continuity $I(t)$ — Multiple Measures', fontsize=13)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Identity Similarity to $t_0$')
ax.legend(fontsize=9)
ax.set_xlim(0, times[-1])
add_regime_shading(ax)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '14_identity_continuity.png'), bbox_inches='tight')
plt.close()

# ── 15. Qualia Geometry ─────────────────────────────────────────
print("  [15/15] Qualia geometry...")
# Subsample time points and compute phenomenological distances
n_sample = 200
idx_sample = np.linspace(0, N_STEPS-1, n_sample, dtype=int)
X_sample = X[:, idx_sample].T  # (n_sample, N_REGIONS)

# PCA for 2D embedding
from sklearn.manifold import TSNE
try:
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=500)
    Q_embed = tsne.fit_transform(X_sample)
except:
    Q_embed = PCA(n_components=2).fit_transform(X_sample)

# Assign colors by regime
sample_regimes = regime_idx[idx_sample]

fig, ax = plt.subplots(figsize=(10, 8))
for i, regime in enumerate(REGIMES):
    mask = sample_regimes == i
    ax.scatter(Q_embed[mask, 0], Q_embed[mask, 1], c=REGIME_COLORS[regime],
               alpha=0.6, s=30, label=regime, edgecolors='white', linewidths=0.3)

# Draw some phenomenological "distance" connections
from scipy.spatial.distance import pdist, squareform
D = squareform(pdist(X_sample, 'euclidean'))
# Show nearest-neighbor connections
for i in range(n_sample):
    nn = np.argsort(D[i])[1:3]  # 2 nearest neighbors
    for j in nn:
        ax.plot([Q_embed[i, 0], Q_embed[j, 0]],
                [Q_embed[i, 1], Q_embed[j, 1]],
                'w-', alpha=0.04, linewidth=0.5)

ax.set_title('Qualia Geometry $\\mathcal{Q} = (Q, d, g, \\mathcal{T})$\nt-SNE Embedding of Experiential States',
             fontsize=13)
ax.set_xlabel('Qualia Dimension 1')
ax.set_ylabel('Qualia Dimension 2')
ax.legend(fontsize=9, markerscale=2)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '15_qualia_geometry.png'), bbox_inches='tight')
plt.close()

# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  All 15 visualizations saved to:")
print(f"  {OUT_DIR}")
print("=" * 60)
print("\nSummary statistics:")
print(f"  Total timesteps:      {N_STEPS}")
print(f"  Simulation duration:  {N_STEPS * DT:.1f} s")
print(f"  Neural regions:       {N_REGIONS}")
print(f"  Regimes simulated:    {', '.join(REGIMES)}")
print(f"  Ignition events:      {int(ignition.sum())}")
print(f"  Episodic memories:    {len(episodic)}")
print(f"  Max Φ* proxy:         {phi_smooth.max():.4f}")
print(f"  Mean entropy:         {entropy_t[entropy_t > 0].mean():.4f}")
print(f"  Mean global MI:       {mi_global[mi_global > 0].mean():.4f}")
print()
