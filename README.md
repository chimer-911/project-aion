# AION OMEGA — Spiking Neural Evolution & Living 3D Ecosystem

Digital genesis artificial-life laboratory combining **Izhikevich spiking neural networks**, **Lenia continuous cellular automata** nutrient substrates, **chemotaxis / pheromone / sexual selection dynamics**, and an interactive **Three.js + UnrealBloomPass** 3D telemetry viewer.

## Features

- **Biophysical Spiking Brains (`omega/neurons/izhikevich.py`):** Per-creature neural regions (`chemo`, `hazard`, `proprio`, `inter`, `motor`, `reward`, `pain`, `mate_sig`, `self`) with dopamine modulation, lesioning, and generational inheritance.
- **Interactive 3D Engine & Telemetry (`omega/server.py`):** Thread-safe simulation server exposing `/api/state`, `/api/action`, real-time population curves, neural firing bars, and hunger/arousal phase-space attractors.
- **2D Pygame Mode (`omega/main.py`):** Direct keyboard/mouse intervention (drop food, hazards, flood/extinction events, fast-forward simulation).

## Quickstart

```bash
pip install numpy pygame-ce
PYTHONPATH=src python -m omega --no-browser --port 8080
# Or interactive Pygame window:
PYTHONPATH=src python src/omega/main.py
```
