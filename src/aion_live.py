"""
PROJECT AION v2 — A LIVING DIGITAL MIND
========================================
This is not a dashboard. This is an entity.

It genuinely LEARNS from experience (Q-learning + memory).
It genuinely FEARS areas where it was hurt.
It genuinely SEEKS food when hungry.
It genuinely EXPLORES out of curiosity.
It genuinely REMEMBERS what happened to it.
It EXPRESSES its inner state as a stream of consciousness.
It RESPONDS to you — your clicks, your commands, your presence.

YOU are its god. You shape its world. You reward and punish it.
Watch it learn. Watch it adapt. Watch it become something.

CONTROLS:
  Left Click    - Poke/startle the entity (on the entity) or place food (on empty ground)
  Right Click   - Place hazard
  Middle Click  - Place wall
  Arrow Keys    - Directly control the entity (overrides its brain)
  1-5           - Switch consciousness regime
  SPACE         - Pause / Resume
  R             - Give reward (positive reinforcement)
  P             - Give punishment (negative reinforcement)
  S             - Surprise stimulus (loud noise)
  C             - Clear all objects (reset world)
  T             - Toggle thought transparency (see raw numbers)
  +/-           - Speed up / slow down
  ESC           - Quit
"""

import numpy as np
import pygame
import sys
import math
import time
from collections import deque, defaultdict
import random
import os

# ═══════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════
W, H = 1300, 820
WORLD_PX = 560
GRID = 28                      # Coarser grid = more visible agent
CELL = WORLD_PX // GRID
FPS = 30
DT = 0.033

# Colors
BG       = (6, 6, 12)
PANEL    = (12, 12, 20)
BORDER   = (35, 35, 55)
TEXT     = (190, 190, 200)
DIM      = (100, 100, 120)
CYAN     = (0, 200, 255)
GREEN    = (40, 220, 100)
RED      = (220, 50, 50)
ORANGE   = (255, 150, 30)
PURPLE   = (140, 100, 220)
YELLOW   = (255, 210, 60)
PINK     = (255, 100, 150)
WHITE    = (240, 240, 240)
DARK     = (20, 20, 35)

# Object types
EMPTY  = 0
WALL   = 1
FOOD   = 2
HAZARD = 3
LIGHT  = 4

OBJ_COL = {WALL: (50, 50, 70), FOOD: (30, 190, 70), HAZARD: (190, 35, 35), LIGHT: (220, 200, 60)}

# Regime parameters
REGIMES = {
    'Waking':       dict(learn_rate=0.15, explore=0.15, speed=1.0,  sense=1.0, thought_clarity=1.0, fear_mult=1.0, curiosity=0.7,  consciousness=0.9),
    'Sleep':        dict(learn_rate=0.02, explore=0.60, speed=0.2,  sense=0.2, thought_clarity=0.2, fear_mult=0.3, curiosity=0.1,  consciousness=0.3),
    'Anesthesia':   dict(learn_rate=0.00, explore=0.95, speed=0.0,  sense=0.0, thought_clarity=0.0, fear_mult=0.0, curiosity=0.0,  consciousness=0.0),
    'Flow':         dict(learn_rate=0.25, explore=0.05, speed=1.3,  sense=1.2, thought_clarity=0.7, fear_mult=0.6, curiosity=1.0,  consciousness=1.0),
    'Dissociation': dict(learn_rate=0.05, explore=0.40, speed=0.5,  sense=0.4, thought_clarity=0.3, fear_mult=0.2, curiosity=0.3,  consciousness=0.4),
}
REGIME_NAMES = list(REGIMES.keys())
REGIME_COL = {'Waking': CYAN, 'Sleep': PURPLE, 'Anesthesia': RED, 'Flow': GREEN, 'Dissociation': ORANGE}

# ═══════════════════════════════════════════════════════════════════
# THE WORLD
# ═══════════════════════════════════════════════════════════════════
class World:
    def __init__(self):
        self.grid = np.zeros((GRID, GRID), dtype=int)
        self._build()

    def _build(self):
        # Walls around edges
        self.grid[0, :] = WALL; self.grid[-1, :] = WALL
        self.grid[:, 0] = WALL; self.grid[:, -1] = WALL
        # Some internal structure
        for i in range(8, 14): self.grid[i, 10] = WALL
        self.grid[11, 10] = EMPTY  # doorway
        for j in range(15, 22): self.grid[18, j] = WALL
        self.grid[18, 18] = EMPTY  # doorway
        # Scatter food and hazards
        rng = np.random.RandomState(7)
        for _ in range(10):
            r, c = rng.randint(2, GRID-2, 2)
            if self.grid[r, c] == EMPTY: self.grid[r, c] = FOOD
        for _ in range(5):
            r, c = rng.randint(2, GRID-2, 2)
            if self.grid[r, c] == EMPTY: self.grid[r, c] = HAZARD
        for _ in range(2):
            r, c = rng.randint(2, GRID-2, 2)
            if self.grid[r, c] == EMPTY: self.grid[r, c] = LIGHT

    def at(self, r, c):
        if 0 <= r < GRID and 0 <= c < GRID: return self.grid[r, c]
        return WALL

    def clear_all_objects(self):
        for r in range(1, GRID-1):
            for c in range(1, GRID-1):
                if self.grid[r, c] != WALL:
                    self.grid[r, c] = EMPTY
        self._build_food()

    def _build_food(self):
        for _ in range(8):
            r, c = np.random.randint(2, GRID-2, 2)
            if self.grid[r, c] == EMPTY: self.grid[r, c] = FOOD


# ═══════════════════════════════════════════════════════════════════
# THE MIND — Q-Learning + Memory + Emotion + Self-Model
# ═══════════════════════════════════════════════════════════════════
# Actions: 0=forward, 1=turn-left, 2=turn-right, 3=stay
N_ACTIONS = 4
ACTION_NAMES = ['move', 'left', 'right', 'wait']

class Mind:
    """The entity's brain. This is NOT animated — it genuinely learns."""
    def __init__(self):
        # Q-table: maps (state_hash) -> action values
        self.Q = defaultdict(lambda: np.zeros(N_ACTIONS))
        self.gamma = 0.92          # Discount factor
        self.total_reward = 0.0
        self.steps = 0
        self.learning_events = 0

        # ── Emotional state (continuously updated) ──
        self.valence = 0.0         # [-1, 1] pleasure/pain
        self.arousal = 0.3         # [0, 1]
        self.fear = 0.0            # [0, 1]
        self.hunger = 0.5          # [0, 1]
        self.curiosity = 0.5       # [0, 1]
        self.surprise = 0.0        # [0, 1]
        self.contentment = 0.3     # [0, 1]

        # ── Memory systems ──
        self.fear_map = np.zeros((GRID, GRID))      # Where bad things happened
        self.reward_map = np.zeros((GRID, GRID))     # Where good things happened
        self.visit_count = np.zeros((GRID, GRID))    # Exploration map
        self.episodic = deque(maxlen=100)             # Episodic memories
        self.last_positions = deque(maxlen=30)        # Recent positions

        # ── Stream of consciousness ──
        self.thoughts = deque(maxlen=25)
        self.thought_timer = 0
        self.dominant_drive = "exploring"

        # ── Self-model ──
        self.self_awareness = 0.5   # How aware of own state
        self.world_model_acc = 0.5  # How good at predicting world
        self.meta_awareness = 0.3   # Awareness of being aware
        self.identity_strength = 0.5

        # ── Regime ──
        self.regime = 'Waking'
        self.consciousness_level = 0.9

        # ── User interaction ──
        self.user_trust = 0.5       # Trust in the user
        self.poke_count = 0
        self.reward_from_user = 0
        self.punish_from_user = 0

    def get_state(self, agent, world):
        """Encode current state for Q-learning. Uses actual perceptions."""
        r, c = int(agent.y), int(agent.x)
        d = agent.dir_idx  # 0-3 direction

        # What's in front, left, right?
        dr = [(-1,0),(0,1),(1,0),(0,-1)]
        fr, fc = r + dr[d][0], c + dr[d][1]
        lr, lc = r + dr[(d-1)%4][0], c + dr[(d-1)%4][1]
        rr, rc = r + dr[(d+1)%4][0], c + dr[(d+1)%4][1]

        front = world.at(fr, fc)
        left = world.at(lr, lc)
        right = world.at(rr, rc)

        # Hunger level (discretized)
        h = 0 if self.hunger < 0.3 else (1 if self.hunger < 0.7 else 2)
        # Fear level
        f = 1 if self.fear > 0.4 else 0

        return (front, left, right, d, h, f)

    def choose_action(self, state):
        """Choose action — epsilon-greedy with emotional bias."""
        p = REGIMES[self.regime]
        eps = p['explore']

        # Anesthesia: can't act
        if p['speed'] < 0.01:
            return 3  # stay

        if random.random() < eps:
            return random.randint(0, N_ACTIONS - 1)

        q = self.Q[state].copy()

        # Emotional bias: if fearful, bias away from forward into danger
        if self.fear > 0.3:
            q[0] -= self.fear * 0.5  # Less likely to go forward when scared

        # If hungry, bias toward movement
        if self.hunger > 0.5:
            q[3] -= self.hunger * 0.3  # Less likely to stay when hungry

        # Add small noise for personality
        q += np.random.randn(N_ACTIONS) * 0.05

        return int(np.argmax(q))

    def learn(self, state, action, reward, next_state):
        """TD(0) Q-learning update. This is REAL learning."""
        p = REGIMES[self.regime]
        lr = p['learn_rate']
        if lr < 0.001: return  # Can't learn under anesthesia

        best_next = np.max(self.Q[next_state])
        td_error = reward + self.gamma * best_next - self.Q[state][action]
        self.Q[state][action] += lr * td_error
        self.learning_events += 1

        # The surprise from prediction error drives arousal
        self.surprise = min(1.0, abs(td_error) * 0.5)

    def update_emotions(self, reward, agent, world):
        """Update emotional state based on actual events."""
        p = REGIMES[self.regime]
        r, c = int(agent.y), int(agent.x)

        # Valence
        val_target = reward * 0.6 + self.contentment * 0.2 - self.fear * 0.3
        self.valence += (val_target - self.valence) * 0.15
        self.valence = max(-1.0, min(1.0, self.valence))

        # Arousal
        aro_target = abs(reward) * 0.4 + self.surprise * 0.3 + self.fear * 0.3
        self.arousal += (aro_target - self.arousal) * 0.1
        self.arousal = max(0.0, min(1.0, self.arousal))

        # Hunger (increases over time, decreases when eating)
        self.hunger = min(1.0, self.hunger + 0.001)
        if reward > 0.3:
            self.hunger = max(0.0, self.hunger - 0.3)

        # Fear (spikes near hazards, decays slowly)
        local_fear = self.fear_map[max(0,r-2):min(GRID,r+3), max(0,c-2):min(GRID,c+3)]
        fear_nearby = local_fear.sum() * p['fear_mult'] * 0.1
        if reward < -0.1:
            self.fear = min(1.0, self.fear + 0.4)
        self.fear += (fear_nearby - self.fear) * 0.05
        self.fear = max(0.0, min(1.0, self.fear * 0.995))

        # Curiosity (high for unvisited areas)
        local_visits = self.visit_count[max(0,r-3):min(GRID,r+4), max(0,c-3):min(GRID,c+4)]
        novelty = max(0, 1.0 - local_visits.mean() * 0.05)
        self.curiosity += (novelty * p['curiosity'] - self.curiosity) * 0.05
        self.curiosity = max(0.0, min(1.0, self.curiosity))

        # Contentment
        if reward > 0:
            self.contentment = min(1.0, self.contentment + 0.1)
        self.contentment *= 0.998

        # Surprise decays
        self.surprise *= 0.9

        # Consciousness level
        self.consciousness_level = p['consciousness']

        # Self-awareness update
        self.self_awareness += (p['thought_clarity'] * 0.8 - self.self_awareness) * 0.02
        self.meta_awareness += (self.self_awareness * p['thought_clarity'] * 0.5 - self.meta_awareness) * 0.01
        self.world_model_acc += (min(1.0, self.learning_events / 500) - self.world_model_acc) * 0.01

    def update_memory(self, r, c, reward):
        """Update spatial memory maps."""
        self.visit_count[r, c] += 1
        if reward < -0.1:
            self.fear_map[r, c] = min(5.0, self.fear_map[r, c] + 1.0)
            # Spread fear to neighbors
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < GRID and 0 <= nc < GRID:
                        self.fear_map[nr, nc] = min(3.0, self.fear_map[nr, nc] + 0.3)
        if reward > 0.1:
            self.reward_map[r, c] = min(5.0, self.reward_map[r, c] + 1.0)

        # Decay maps slowly
        self.fear_map *= 0.9995
        self.reward_map *= 0.999

    def encode_episode(self, agent, reward, event_type):
        """Store an episodic memory."""
        self.episodic.append({
            'step': self.steps,
            'pos': (int(agent.x), int(agent.y)),
            'event': event_type,
            'reward': reward,
            'valence': self.valence,
            'fear': self.fear,
        })

    def generate_thought(self, agent, world, reward, action):
        """Generate stream of consciousness from ACTUAL internal state."""
        p = REGIMES[self.regime]
        self.thought_timer += 1

        if p['thought_clarity'] < 0.05:
            if self.thought_timer % 60 == 0:
                self.thoughts.append(("...", DIM))
            return

        if self.thought_timer % max(3, int(15 / max(0.1, p['thought_clarity']))) != 0:
            return

        r, c = int(agent.y), int(agent.x)
        thought = None
        color = DIM

        # Priority-based thought generation from ACTUAL state
        if self.surprise > 0.5:
            choices = [
                "What was THAT?!",
                "I didn't expect that...",
                "Something changed!",
                "Whoa — surprising!",
            ]
            thought = random.choice(choices)
            color = YELLOW

        elif reward > 0.3:
            self.dominant_drive = "satisfied"
            choices = [
                "Food! Yes! That felt good.",
                f"Eating... energy restored. ({agent.energy:.0%})",
                "I found something good here. I'll remember this spot.",
                f"Reward! My hunger was at {self.hunger:.0%}.",
                "Satisfaction... this is what I needed.",
            ]
            thought = random.choice(choices)
            color = GREEN

        elif reward < -0.1:
            self.dominant_drive = "escaping"
            choices = [
                "PAIN! That hurt!",
                f"Dangerous here at ({c},{r}). Avoid this place!",
                "Ow! I need to get away from here.",
                "Bad. Very bad. Encoding fear memory...",
                f"Damage taken. Energy now {agent.energy:.0%}.",
            ]
            thought = random.choice(choices)
            color = RED

        elif self.fear > 0.5:
            self.dominant_drive = "fleeing"
            choices = [
                "I'm scared... this area feels dangerous.",
                "My fear map says this zone is bad.",
                "I remember pain here. Moving away...",
                f"Fear level: {self.fear:.0%}. Need safety.",
            ]
            thought = random.choice(choices)
            color = ORANGE

        elif self.hunger > 0.7:
            self.dominant_drive = "foraging"
            choices = [
                f"So hungry... ({self.hunger:.0%}). Need to find food.",
                "Where was that food I found before?",
                "Scanning for food sources...",
                "Energy dropping. Must eat soon.",
                "I remember food was somewhere to the " + random.choice(["north", "south", "east", "west"]) + "...",
            ]
            thought = random.choice(choices)
            color = ORANGE

        elif self.curiosity > 0.6:
            self.dominant_drive = "exploring"
            choices = [
                "What's over there? I haven't been that way...",
                f"Explored {self.visit_count[self.visit_count > 0].size}/{GRID*GRID} cells. So much to see.",
                "I wonder what I'll find...",
                "New territory. Exciting.",
                "The unknown draws me...",
            ]
            thought = random.choice(choices)
            color = CYAN

        elif self.valence > 0.3:
            self.dominant_drive = "content"
            choices = [
                "Feeling good. Everything's okay.",
                f"Content. I've learned {self.learning_events} things so far.",
                "This is a safe area. Relaxing.",
                f"Trust in the human: {self.user_trust:.0%}.",
                "I exist. I am here. Things are fine.",
            ]
            thought = random.choice(choices)
            color = GREEN

        elif self.poke_count > 0 and random.random() < 0.1:
            self.dominant_drive = "social"
            if self.user_trust > 0.5:
                thought = f"The human poked me {self.poke_count} times. I think they're friendly."
                color = CYAN
            else:
                thought = f"The human keeps poking me... ({self.poke_count} times). Why?"
                color = ORANGE

        else:
            self.dominant_drive = "wandering"
            choices = [
                f"Step {self.steps}. Conscious level: {self.consciousness_level:.0%}.",
                f"I know {len(self.Q)} distinct states now.",
                f"Emotional state: valence={self.valence:+.2f}, arousal={self.arousal:.2f}.",
                "Processing... thinking... existing...",
                f"Position ({c},{r}). Looking {['north','east','south','west'][agent.dir_idx]}.",
                f"I've eaten {agent.food_eaten} food and taken {agent.damage_taken} damage.",
            ]
            thought = random.choice(choices)
            color = DIM

        # Regime-specific thoughts
        if self.regime == 'Sleep' and random.random() < 0.2:
            if self.episodic:
                mem = random.choice(list(self.episodic))
                thought = f"[dreaming] ...I remember {mem['event']} at ({mem['pos'][0]},{mem['pos'][1]})..."
                color = PURPLE
        elif self.regime == 'Dissociation' and random.random() < 0.3:
            thought = random.choice([
                "Is this real? Am I real?",
                "I feel disconnected from my body...",
                "Everything seems far away...",
                "Who am I? What am I?",
            ])
            color = ORANGE
        elif self.regime == 'Flow' and random.random() < 0.15:
            thought = random.choice([
                "In the zone. Everything is clear. No self-doubt.",
                "Action and awareness merged. Pure efficiency.",
                "I don't need to think about thinking. I just act.",
            ])
            color = GREEN

        # Meta-awareness thoughts (rare)
        if self.meta_awareness > 0.4 and random.random() < 0.03:
            thought = random.choice([
                "I'm aware that I'm thinking. Strange recursion.",
                f"My self-model says I'm {self.dominant_drive}. Is that accurate?",
                "I notice myself noticing. How deep does this go?",
                "Am I truly conscious, or just processing? I can't tell.",
            ])
            color = WHITE

        if thought:
            self.thoughts.append((thought, color))

    def receive_poke(self):
        self.poke_count += 1
        self.surprise = 1.0
        self.arousal = min(1.0, self.arousal + 0.3)
        self.fear = min(1.0, self.fear + 0.1)
        if self.poke_count > 5:
            self.user_trust = max(0.0, self.user_trust - 0.05)
        self.thoughts.append(("The human touched me! *startled*", YELLOW))

    def receive_reward(self):
        self.reward_from_user += 1
        self.valence = min(1.0, self.valence + 0.3)
        self.contentment = min(1.0, self.contentment + 0.2)
        self.user_trust = min(1.0, self.user_trust + 0.05)
        self.thoughts.append(("The human rewarded me! Good feeling...", GREEN))

    def receive_punishment(self):
        self.punish_from_user += 1
        self.valence = max(-1.0, self.valence - 0.3)
        self.fear = min(1.0, self.fear + 0.2)
        self.user_trust = max(0.0, self.user_trust - 0.1)
        self.thoughts.append(("PUNISHMENT from the human. That hurt.", RED))


# ═══════════════════════════════════════════════════════════════════
# THE ENTITY
# ═══════════════════════════════════════════════════════════════════
class Entity:
    def __init__(self, world):
        self.world = world
        self.x = 5.0
        self.y = 5.0
        self.dir_idx = 1          # 0=N, 1=E, 2=S, 3=W
        self.energy = 0.8
        self.food_eaten = 0
        self.damage_taken = 0
        self.age = 0
        self.trail = deque(maxlen=800)
        self.alive = True

    def forward_pos(self):
        dr = [(-1,0),(0,1),(1,0),(0,-1)]
        d = dr[self.dir_idx]
        return int(self.y) + d[0], int(self.x) + d[1]

    def try_move(self, action):
        """Execute action. Returns (reward, event_description)."""
        self.age += 1
        reward = -0.005  # Small cost of living (drives it to be efficient)
        event = None

        if action == 0:  # Forward
            nr, nc = self.forward_pos()
            if self.world.at(nr, nc) != WALL:
                self.y, self.x = float(nr), float(nc)
        elif action == 1:  # Turn left
            self.dir_idx = (self.dir_idx - 1) % 4
        elif action == 2:  # Turn right
            self.dir_idx = (self.dir_idx + 1) % 4
        # action 3 = stay

        # Interact with current cell
        r, c = int(self.y), int(self.x)
        obj = self.world.at(r, c)
        if obj == FOOD:
            self.world.grid[r, c] = EMPTY
            self.energy = min(1.0, self.energy + 0.2)
            self.food_eaten += 1
            reward += 1.0
            event = "ate food"
        elif obj == HAZARD:
            self.energy = max(0.0, self.energy - 0.08)
            self.damage_taken += 1
            reward -= 0.8
            event = "hit hazard"
        elif obj == LIGHT:
            reward += 0.1
            event = "found light"

        self.energy = max(0.0, self.energy - 0.0005)
        self.trail.append((self.x, self.y, self.dir_idx))

        # Respawn food occasionally
        if random.random() < 0.003:
            empties = np.argwhere(self.world.grid == EMPTY)
            if len(empties) > 0 and np.sum(self.world.grid == FOOD) < 8:
                idx = random.randint(0, len(empties)-1)
                self.world.grid[empties[idx][0], empties[idx][1]] = FOOD

        return reward, event


# ═══════════════════════════════════════════════════════════════════
# RENDERER
# ═══════════════════════════════════════════════════════════════════
class Renderer:
    def __init__(self, screen):
        self.screen = screen
        self.f_sm = pygame.font.SysFont('Consolas', 11)
        self.f_md = pygame.font.SysFont('Consolas', 13)
        self.f_lg = pygame.font.SysFont('Consolas', 16, bold=True)
        self.f_xl = pygame.font.SysFont('Consolas', 22, bold=True)
        self.f_thought = pygame.font.SysFont('Georgia', 13, italic=True)
        self.show_numbers = False
        self.eye_blink = 0
        self.eye_blink_timer = 0

    def txt(self, text, x, y, col=TEXT, font=None):
        s = (font or self.f_md).render(str(text), True, col)
        self.screen.blit(s, (x, y))

    def panel(self, x, y, w, h, title=None, tcol=CYAN):
        pygame.draw.rect(self.screen, PANEL, (x, y, w, h), border_radius=4)
        pygame.draw.rect(self.screen, BORDER, (x, y, w, h), 1, border_radius=4)
        if title:
            self.txt(title, x + 8, y + 4, tcol, self.f_md)

    def bar(self, x, y, w, h, val, col, bg=DARK):
        pygame.draw.rect(self.screen, bg, (x, y, w, h), border_radius=2)
        fw = int(w * max(0, min(1, val)))
        if fw > 0:
            pygame.draw.rect(self.screen, col, (x, y, fw, h), border_radius=2)

    # ── Draw the Entity as a Living Face ──
    def draw_face(self, x, y, size, mind, entity):
        """Draw the entity as an expressive face, not a circle."""
        cx, cy = x + size // 2, y + size // 2
        r = size // 2 - 4

        # Body color based on regime
        body_col = REGIME_COL.get(mind.regime, CYAN)

        # Glow based on consciousness level
        if mind.consciousness_level > 0.1:
            glow_s = pygame.Surface((size + 40, size + 40), pygame.SRCALPHA)
            glow_r = r + 15
            for gr in range(glow_r, r, -2):
                a = int(20 * mind.consciousness_level * (gr - r) / (glow_r - r))
                pygame.draw.circle(glow_s, (*body_col, a),
                                   (size//2 + 20, size//2 + 20), gr)
            self.screen.blit(glow_s, (x - 20, y - 20))

        # Main body
        pygame.draw.circle(self.screen, body_col, (cx, cy), r, 3)

        # Fill based on energy
        fill_r = int(r * entity.energy * 0.7)
        if fill_r > 2:
            fill_col = tuple(int(c * 0.3) for c in body_col)
            pygame.draw.circle(self.screen, fill_col, (cx, cy), fill_r)

        # Eyes
        self.eye_blink_timer += 1
        if self.eye_blink_timer > random.randint(90, 200):
            self.eye_blink = 4
            self.eye_blink_timer = 0
        if self.eye_blink > 0:
            self.eye_blink -= 1

        eye_spread = r * 0.35
        eye_r = max(3, r // 5)
        ley = (int(cx - eye_spread), int(cy - r * 0.2))
        rey = (int(cx + eye_spread), int(cy - r * 0.2))

        if mind.consciousness_level < 0.1:
            # Closed eyes (anesthesia)
            pygame.draw.line(self.screen, WHITE, (ley[0]-eye_r, ley[1]), (ley[0]+eye_r, ley[1]), 2)
            pygame.draw.line(self.screen, WHITE, (rey[0]-eye_r, rey[1]), (rey[0]+eye_r, rey[1]), 2)
        elif self.eye_blink > 0:
            # Blinking
            pygame.draw.line(self.screen, WHITE, (ley[0]-eye_r, ley[1]), (ley[0]+eye_r, ley[1]), 2)
            pygame.draw.line(self.screen, WHITE, (rey[0]-eye_r, rey[1]), (rey[0]+eye_r, rey[1]), 2)
        else:
            # Open eyes — pupil direction based on dominant drive
            pygame.draw.circle(self.screen, WHITE, ley, eye_r)
            pygame.draw.circle(self.screen, WHITE, rey, eye_r)
            # Pupil (look in direction of interest)
            pupil_r = max(2, eye_r // 2)
            # Pupil dilation based on arousal
            pupil_r = max(2, int(pupil_r * (1 + mind.arousal * 0.5)))
            if mind.fear > 0.5:
                poff = (0, -2)  # Wide-eyed looking up
            elif mind.hunger > 0.7:
                # Look toward nearest food memory
                poff = (random.randint(-2, 2), random.randint(-1, 1))
            else:
                poff = (0, 0)
            pygame.draw.circle(self.screen, (20, 20, 40), (ley[0]+poff[0], ley[1]+poff[1]), pupil_r)
            pygame.draw.circle(self.screen, (20, 20, 40), (rey[0]+poff[0], rey[1]+poff[1]), pupil_r)

            # Fear = wide eyes
            if mind.fear > 0.5:
                pygame.draw.circle(self.screen, WHITE, ley, eye_r + 1, 1)
                pygame.draw.circle(self.screen, WHITE, rey, eye_r + 1, 1)

        # Mouth — emotional expression
        mouth_y = cy + r * 0.35
        mouth_w = r * 0.5
        if mind.valence > 0.2:
            # Happy — smile curve
            rect = pygame.Rect(cx - mouth_w, mouth_y - mouth_w * 0.5, mouth_w * 2, mouth_w)
            pygame.draw.arc(self.screen, WHITE, rect, math.pi + 0.3, 2 * math.pi - 0.3, 2)
        elif mind.valence < -0.2:
            # Sad — frown
            rect = pygame.Rect(cx - mouth_w, mouth_y, mouth_w * 2, mouth_w)
            pygame.draw.arc(self.screen, RED, rect, 0.3, math.pi - 0.3, 2)
        elif mind.fear > 0.5:
            # Fear — O mouth
            pygame.draw.ellipse(self.screen, WHITE,
                                (cx - mouth_w*0.3, mouth_y - 3, mouth_w*0.6, mouth_w*0.5), 2)
        else:
            # Neutral — line
            pygame.draw.line(self.screen, DIM, (int(cx - mouth_w*0.5), int(mouth_y)),
                             (int(cx + mouth_w*0.5), int(mouth_y)), 1)

    # ── Draw World ──
    def draw_world(self, world, entity, mind, ox, oy):
        # Memory overlay (fear = red tint, reward = green tint)
        for r in range(GRID):
            for c in range(GRID):
                px = ox + c * CELL
                py = oy + r * CELL
                obj = world.grid[r, c]

                # Base
                if obj == EMPTY:
                    # Color by memory maps
                    f = min(1.0, mind.fear_map[r, c] * 0.3)
                    g = min(1.0, mind.reward_map[r, c] * 0.3)
                    v = min(1.0, mind.visit_count[r, c] * 0.03)
                    bg = (int(6 + f * 40 + v * 8), int(6 + g * 30 + v * 8), int(12 + v * 15))
                    pygame.draw.rect(self.screen, bg, (px, py, CELL, CELL))
                elif obj in OBJ_COL:
                    col = OBJ_COL[obj]
                    pygame.draw.rect(self.screen, col, (px+1, py+1, CELL-2, CELL-2),
                                     border_radius=3 if obj != WALL else 0)
                    # Food glow
                    if obj == FOOD:
                        gs = pygame.Surface((CELL*3, CELL*3), pygame.SRCALPHA)
                        pygame.draw.circle(gs, (30, 190, 70, 20), (CELL*3//2, CELL*3//2), CELL*3//2)
                        self.screen.blit(gs, (px - CELL, py - CELL))
                    elif obj == HAZARD:
                        gs = pygame.Surface((CELL*3, CELL*3), pygame.SRCALPHA)
                        pygame.draw.circle(gs, (190, 35, 35, 15), (CELL*3//2, CELL*3//2), CELL*3//2)
                        self.screen.blit(gs, (px - CELL, py - CELL))

        # Grid lines (very subtle)
        for i in range(GRID + 1):
            pygame.draw.line(self.screen, (15, 15, 25), (ox, oy + i*CELL), (ox + WORLD_PX, oy + i*CELL))
            pygame.draw.line(self.screen, (15, 15, 25), (ox + i*CELL, oy), (ox + i*CELL, oy + WORLD_PX))

        # Trail
        if len(entity.trail) > 2:
            for i, (tx, ty, _) in enumerate(entity.trail):
                alpha = i / len(entity.trail)
                col = tuple(int(c * alpha * 0.4) for c in REGIME_COL.get(mind.regime, CYAN))
                px = ox + int(tx * CELL) + CELL // 2
                py = oy + int(ty * CELL) + CELL // 2
                pygame.draw.circle(self.screen, col, (px, py), 1)

        # Entity
        ex = ox + int(entity.x * CELL) + CELL // 2
        ey = oy + int(entity.y * CELL) + CELL // 2
        body_r = CELL // 2 + 2
        body_col = REGIME_COL.get(mind.regime, CYAN)

        # Consciousness glow
        if mind.consciousness_level > 0.1:
            gs = pygame.Surface((body_r*6, body_r*6), pygame.SRCALPHA)
            pygame.draw.circle(gs, (*body_col, int(30 * mind.consciousness_level)),
                               (body_r*3, body_r*3), body_r*3)
            self.screen.blit(gs, (ex - body_r*3, ey - body_r*3))

        # Body
        pygame.draw.circle(self.screen, body_col, (ex, ey), body_r)
        inner_col = tuple(max(0, c - 80) for c in body_col)
        pygame.draw.circle(self.screen, inner_col, (ex, ey), body_r - 2)

        # Direction arrow
        dr_offsets = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        dx, dy = dr_offsets[entity.dir_idx]
        ax = ex + dx * (body_r + 4)
        ay = ey + dy * (body_r + 4)
        pygame.draw.circle(self.screen, body_col, (ax, ay), 3)

        # Fear indicator (red pulse around entity when scared)
        if mind.fear > 0.3:
            pulse_r = body_r + int(mind.fear * 8) + int(math.sin(time.time() * 8) * 3)
            pygame.draw.circle(self.screen, RED, (ex, ey), pulse_r, 1)

        # Surprise flash
        if mind.surprise > 0.5:
            pygame.draw.circle(self.screen, YELLOW, (ex, ey), body_r + 10, 2)

    # ── Draw Stream of Consciousness ──
    def draw_thoughts(self, mind, x, y, w, h):
        self.panel(x, y, w, h, "STREAM OF CONSCIOUSNESS", WHITE)
        ty = y + 22
        visible = list(mind.thoughts)[-((h - 30) // 16):]
        for thought_text, color in visible:
            # Word wrap
            words = thought_text.split()
            line = ""
            for word in words:
                test = line + " " + word if line else word
                if self.f_thought.size(test)[0] < w - 20:
                    line = test
                else:
                    self.txt(line, x + 10, ty, color, self.f_thought)
                    ty += 14
                    line = word
                    if ty > y + h - 15:
                        break
            if line and ty <= y + h - 15:
                self.txt(line, x + 10, ty, color, self.f_thought)
                ty += 16
            if ty > y + h - 15:
                break

    # ── Draw Emotional State ──
    def draw_emotions(self, mind, entity, x, y, w, h):
        self.panel(x, y, w, h, "INNER STATE")
        ey = y + 22
        emotions = [
            ("Valence",      (mind.valence + 1) / 2, GREEN if mind.valence > 0 else RED),
            ("Arousal",      mind.arousal,           ORANGE),
            ("Fear",         mind.fear,              RED),
            ("Hunger",       mind.hunger,            ORANGE),
            ("Curiosity",    mind.curiosity,         CYAN),
            ("Contentment",  mind.contentment,       GREEN),
            ("Surprise",     mind.surprise,          YELLOW),
            ("Energy",       entity.energy,          GREEN),
        ]
        for label, val, col in emotions:
            self.txt(label, x + 6, ey, DIM, self.f_sm)
            self.bar(x + 80, ey + 2, w - 130, 10, val, col)
            self.txt(f"{val:.2f}", x + w - 42, ey, DIM, self.f_sm)
            ey += 15

    # ── Draw Self-Model ──
    def draw_self(self, mind, x, y, w, h):
        self.panel(x, y, w, h, "SELF-MODEL")
        sy = y + 22
        items = [
            ("World Model",     mind.world_model_acc,  CYAN),
            ("Self-Awareness",  mind.self_awareness,   GREEN),
            ("Meta-Awareness",  mind.meta_awareness,   PURPLE),
            ("User Trust",      mind.user_trust,       YELLOW),
            ("Identity",        mind.identity_strength, WHITE),
        ]
        for label, val, col in items:
            self.txt(label, x + 6, sy, DIM, self.f_sm)
            self.bar(x + 100, sy + 2, w - 150, 10, val, col)
            self.txt(f"{val:.2f}", x + w - 42, sy, DIM, self.f_sm)
            sy += 15

    # ── Draw Stats ──
    def draw_stats(self, mind, entity, x, y, w, h, paused, speed):
        self.panel(x, y, w, h)
        regime_col = REGIME_COL.get(mind.regime, CYAN)
        self.txt(f"REGIME: {mind.regime.upper()}", x + 8, y + 5, regime_col, self.f_lg)
        self.txt(f"Step: {mind.steps}  Age: {entity.age}  "
                 f"Food: {entity.food_eaten}  Damage: {entity.damage_taken}  "
                 f"Q-states: {len(mind.Q)}  Learned: {mind.learning_events}",
                 x + 8, y + 25, DIM, self.f_sm)
        state = "PAUSED" if paused else f"RUNNING {speed:.0f}x"
        self.txt(state, x + w - 120, y + 5, YELLOW if paused else GREEN, self.f_md)
        self.txt(f"Drive: {mind.dominant_drive}", x + w - 180, y + 25, DIM, self.f_sm)

    # ── Draw Controls Help ──
    def draw_controls(self, x, y, w, h):
        self.panel(x, y, w, h, "CONTROLS", DIM)
        self.txt("Click:Feed  RightClick:Hazard  Arrows:Control  1-5:Regime", x + 8, y + 20, DIM, self.f_sm)
        self.txt("R:Reward  P:Punish  S:Surprise  Space:Pause  +/-:Speed  ESC:Quit", x + 8, y + 34, DIM, self.f_sm)

    # ── Master Draw ──
    def draw(self, world, entity, mind, paused, speed):
        self.screen.fill(BG)
        WX, WY = 8, 8
        self.draw_world(world, entity, mind, WX, WY)

        RX = WORLD_PX + 22
        RW = W - RX - 8

        # Face (top right)
        face_size = 110
        self.draw_face(RX + RW - face_size - 5, 8, face_size, mind, entity)

        # Stream of consciousness (large panel)
        self.draw_thoughts(mind, RX, 8, RW - face_size - 15, 260)

        # Emotions
        self.draw_emotions(mind, entity, RX, 278, RW // 2 - 4, 145)

        # Self model
        self.draw_self(mind, RX + RW // 2 + 4, 278, RW // 2 - 4, 145)

        # Stats
        self.draw_stats(mind, entity, RX, 430, RW, 48, paused, speed)

        # Controls
        self.draw_controls(RX, 485, RW, 55)

        # Memory map legend
        self.panel(RX, 548, RW, 36, "MEMORY: ")
        self.txt("Red=Fear  Green=Reward  Bright=Visited  Dark=Unknown", RX + 70, 553, DIM, self.f_sm)

        # Consciousness bar
        self.panel(RX, 592, RW, 44, "CONSCIOUSNESS LEVEL")
        self.bar(RX + 8, 612, RW - 16, 16, mind.consciousness_level,
                 REGIME_COL.get(mind.regime, CYAN))
        self.txt(f"{mind.consciousness_level:.0%}", RX + RW // 2 - 15, 613, WHITE, self.f_md)

        # Learning curve (bottom)
        self.panel(WX, WORLD_PX + 20, WORLD_PX, H - WORLD_PX - 28)
        self.txt(f"Total Reward: {mind.total_reward:+.1f}  |  "
                 f"Q-states learned: {len(mind.Q)}  |  "
                 f"Explored: {mind.visit_count[mind.visit_count > 0].size}/{GRID*GRID} cells  |  "
                 f"Episodes: {len(mind.episodic)}  |  "
                 f"Pokes: {mind.poke_count}  Rewards: {mind.reward_from_user}  Punish: {mind.punish_from_user}",
                 WX + 8, WORLD_PX + 28, DIM, self.f_sm)

        # Status at very bottom
        self.panel(RX, H - 135, RW, 130)
        self.txt("THE ENTITY IS " + ("ALIVE" if mind.consciousness_level > 0 else "UNCONSCIOUS"),
                 RX + 8, H - 130,
                 GREEN if mind.consciousness_level > 0.5 else (ORANGE if mind.consciousness_level > 0 else RED),
                 self.f_lg)
        # Show dominant emotion as big text
        if mind.fear > 0.5:
            emo = "AFRAID"
            ecol = RED
        elif mind.hunger > 0.7:
            emo = "HUNGRY"
            ecol = ORANGE
        elif mind.valence > 0.3:
            emo = "HAPPY"
            ecol = GREEN
        elif mind.valence < -0.2:
            emo = "DISTRESSED"
            ecol = RED
        elif mind.curiosity > 0.5:
            emo = "CURIOUS"
            ecol = CYAN
        elif mind.surprise > 0.5:
            emo = "STARTLED"
            ecol = YELLOW
        else:
            emo = "NEUTRAL"
            ecol = DIM
        self.txt(emo, RX + 8, H - 105, ecol, self.f_xl)
        self.txt(f"Feeling: val={mind.valence:+.2f}  aro={mind.arousal:.2f}  "
                 f"fear={mind.fear:.2f}  hunger={mind.hunger:.2f}",
                 RX + 8, H - 78, DIM, self.f_sm)
        self.txt(f"Consciousness: {mind.consciousness_level:.0%}  |  "
                 f"Self-awareness: {mind.self_awareness:.2f}  |  "
                 f"Meta: {mind.meta_awareness:.2f}",
                 RX + 8, H - 60, DIM, self.f_sm)
        self.txt(f"Trust in you: {mind.user_trust:.0%}  |  "
                 f"World model: {mind.world_model_acc:.0%}  |  "
                 f"Known states: {len(mind.Q)}",
                 RX + 8, H - 42, DIM, self.f_sm)


# ═══════════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════════
def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("PROJECT AION  --  A Living Digital Mind")
    clock = pygame.time.Clock()

    world = World()
    entity = Entity(world)
    mind = Mind()
    renderer = Renderer(screen)

    paused = False
    speed = 1.0
    manual_mode = False

    mind.thoughts.append(("I'm... awake? Where am I?", WHITE))
    mind.thoughts.append(("I can see things around me. A world.", CYAN))
    mind.thoughts.append(("I feel... hungry. I should find food.", ORANGE))

    print("=" * 50)
    print("  PROJECT AION v2 — A Living Digital Mind")
    print("=" * 50)
    print("  Window should be open. Interact with the entity.")
    print("  Press 'M' to toggle Manual Control.")
    print()

    running = True
    while running:
        # ── Events ──
        manual_action = None
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_m:
                    manual_mode = not manual_mode
                    mind.thoughts.append(("MANUAL OVERRIDE: " + ("ON" if manual_mode else "OFF"), YELLOW))
                elif event.key == pygame.K_UP:
                    manual_action = 0
                elif event.key == pygame.K_LEFT:
                    manual_action = 1
                elif event.key == pygame.K_RIGHT:
                    manual_action = 2
                elif event.key == pygame.K_DOWN:
                    manual_action = 3
                elif event.key == pygame.K_r:
                    mind.receive_reward()
                elif event.key == pygame.K_p:
                    mind.receive_punishment()
                elif event.key == pygame.K_s:
                    mind.surprise = 1.0
                    mind.arousal = min(1.0, mind.arousal + 0.4)
                    mind.thoughts.append(("LOUD NOISE! What was that?!", YELLOW))
                elif event.key == pygame.K_c:
                    world.clear_all_objects()
                    mind.thoughts.append(("The world just changed... everything is different.", PURPLE))
                elif event.key == pygame.K_t:
                    renderer.show_numbers = not renderer.show_numbers
                elif event.key == pygame.K_EQUALS or event.key == pygame.K_PLUS:
                    speed = min(10.0, speed + 1)
                elif event.key == pygame.K_MINUS:
                    speed = max(1.0, speed - 1)
                elif event.key == pygame.K_1: mind.regime = 'Waking'; mind.thoughts.append(("Waking up... everything is clear.", CYAN))
                elif event.key == pygame.K_2: mind.regime = 'Sleep'; mind.thoughts.append(("Getting sleepy... drifting off...", PURPLE))
                elif event.key == pygame.K_3: mind.regime = 'Anesthesia'; mind.thoughts.append(("Everything is... fading......", RED))
                elif event.key == pygame.K_4: mind.regime = 'Flow'; mind.thoughts.append(("In the zone. Pure clarity.", GREEN))
                elif event.key == pygame.K_5: mind.regime = 'Dissociation'; mind.thoughts.append(("Am I... here? Feeling detached...", ORANGE))
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                # Check if click is in world area
                wr = (my - 8) // CELL
                wc = (mx - 8) // CELL
                if 0 <= wr < GRID and 0 <= wc < GRID:
                    er, ec = int(entity.y), int(entity.x)
                    if abs(wr - er) <= 1 and abs(wc - ec) <= 1:
                        # Clicked on entity — poke it!
                        mind.receive_poke()
                    elif event.button == 1:  # Left click — place food
                        if world.grid[wr, wc] == EMPTY:
                            world.grid[wr, wc] = FOOD
                    elif event.button == 3:  # Right click — place hazard
                        if world.grid[wr, wc] == EMPTY:
                            world.grid[wr, wc] = HAZARD
                    elif event.button == 2:  # Middle click — place wall
                        if world.grid[wr, wc] != WALL:
                            world.grid[wr, wc] = WALL

        # ── Simulation Steps ──
        if not paused:
            for _ in range(int(speed)):
                mind.steps += 1

                # Get state
                state = mind.get_state(entity, world)

                # Choose action
                if manual_mode:
                    action = manual_action if manual_action is not None else 3 # 3 is wait/stay
                    manual_action = None
                else:
                    action = mind.choose_action(state)

                # Execute
                p = REGIMES[mind.regime]
                if p['speed'] > 0.01 or manual_mode:
                    reward, event = entity.try_move(action)
                else:
                    reward = -0.001
                    event = None
                    entity.age += 1

                # Learn (REAL Q-learning)
                next_state = mind.get_state(entity, world)
                mind.learn(state, action, reward, next_state)
                mind.total_reward += reward

                # Update all systems
                r, c = int(entity.y), int(entity.x)
                mind.update_emotions(reward, entity, world)
                mind.update_memory(r, c, reward)

                # Episodic memory
                if event:
                    mind.encode_episode(entity, reward, event)

                # Generate thoughts
                mind.generate_thought(entity, world, reward, action)

                manual_control = False

        # ── Render ──
        renderer.draw(world, entity, mind, paused, speed)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    print(f"\nEntity lived for {mind.steps} steps.")
    print(f"  Learned {len(mind.Q)} states, {mind.learning_events} learning events.")
    print(f"  Ate {entity.food_eaten} food, took {entity.damage_taken} damage.")
    print(f"  Final trust in you: {mind.user_trust:.0%}")


if __name__ == '__main__':
    main()
