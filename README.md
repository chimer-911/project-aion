# AION OMEGA — Digital Worm Neuroscience, Izhikevich Spiking Neurons & 3D Artificial-Life Universe

**Live Interactive 3D Simulator:** https://project-aion.vercel.app

A computational neuroscience and artificial-life laboratory modeling autonomous multi-segment worm organisms driven by **102-neuron Izhikevich spiking neural networks**, real-time **Φ integrated neural activity**, dopamine/pain/arousal modulation, chemotaxis foraging, sexual selection & parthenogenesis, and an interactive **Three.js** 3D telemetry viewer.

## Architecture

- **Biophysical Spiking Connectome (`omega/neurons/izhikevich.py` & browser simulation):** 102 Izhikevich quadratic integrate-and-fire neurons across 10 functional regions (`chemo`, `hazard`, `mechano`, `proprio`, `inter`, `motor`, `reward`, `pain`, `mate_sig`, `self`) with fast-spiking inhibitory interneurons, intrinsically bursting reward/pain circuits, and chattering mating circuits.
- **Soft-Body Worm Kinematics (`omega/organisms/body.py`):** Multi-segment organisms navigating Lenia nutrient fields, food gradients, and hazard zones with innate chemotaxis/aversion reflexes, STDP plasticity, and generational color/connectome inheritance.
- **Dual-Mode 3D Observatory (`omega/server.py` + `omega/static/index.html`):** Connects seamlessly to the local Python `OmegaServer` when run via CLI, or runs a full real-time Izhikevich spiking worm engine client-side when hosted statically on Vercel.

## Run Locally (Python)

```bash
pip install numpy pygame-ce
PYTHONPATH=src python -m omega --no-browser --port 8080
```
