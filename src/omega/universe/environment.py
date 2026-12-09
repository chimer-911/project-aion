"""
AION OMEGA — World / Environment
The universe: food, hazards, pheromones, day/night, population management,
mating/reproduction logic.
"""
import math
import numpy as np
from omega.config import (
    WORLD_W, WORLD_H, FOOD_INITIAL, HAZARD_INITIAL,
    FOOD_ENERGY_BERRY, FOOD_ENERGY_RICH, FOOD_MIN,
    FOOD_SMELL_RADIUS, HAZARD_SMELL_RADIUS,
    PHEROMONE_W, PHEROMONE_H, PHEROMONE_DECAY,
    DAY_LENGTH, LENIA_UPDATE_INTERVAL,
    POP_INITIAL, POP_MAX, OFFSPRING_ENERGY,
    MUTUAL_DISTANCE, MUTUAL_ENERGY_COST, MUTUAL_DOPAMINE,
    COERCE_DISTANCE, COERCE_AGGRESSOR_COST, COERCE_VICTIM_COST,
    COERCE_DOPAMINE_AGGRESSOR, COERCE_PAIN_VICTIM, COERCE_MUTATION_MULTIPLIER,
    PARTHENO_ENERGY_THRESH, PARTHENO_ISOLATION_TICKS, PARTHENO_ISOLATION_DIST,
    PARTHENO_COST, PARTHENO_MUTATION_MULT,
    MATING_COOLDOWN, COERCION_COOLDOWN_VICTIM,
)
from omega.universe.lenia import Lenia
from omega.organisms.body import Organism
from omega.neurons.izhikevich import Brain


class World:
    """The complete universe: physics, chemistry, ecology, reproduction."""

    def __init__(self, rng=None):
        if rng is None:
            rng = np.random.default_rng(42)
        self.rng = rng
        self.tick = 0
        self.generation = 0

        # Lenia substrate
        self.lenia = Lenia(rng=rng)

        # Food: list of (x, y, energy)
        self.foods = []
        for _ in range(FOOD_INITIAL):
            self.foods.append(self._random_food())

        # Hazards: list of (x, y)
        self.hazards = []
        for _ in range(HAZARD_INITIAL):
            self.hazards.append((
                rng.uniform(20, WORLD_W - 20),
                rng.uniform(20, WORLD_H - 20),
            ))

        # Walls: list of (x1,y1,x2,y2) — initially just boundaries
        self.walls = []

        # Pheromone field
        self.pheromone = np.zeros((PHEROMONE_H, PHEROMONE_W), dtype=np.float32)

        # Population
        self.organisms = []
        for _ in range(POP_INITIAL):
            x = rng.uniform(50, WORLD_W - 50)
            y = rng.uniform(50, WORLD_H - 50)
            self.organisms.append(Organism(x, y, rng=rng))

        # Selected creature
        self.selected_idx = 0

        # Stats
        self.births_mutual = 0
        self.births_coerced = 0
        self.births_partheno = 0
        self.deaths = 0
        self.total_births = 0
        self.pop_history = []
        self.phi_history = []
        self.energy_history = []

        # Events queue (for rendering flashes)
        self.events = []

    def _random_food(self):
        x = self.rng.uniform(10, WORLD_W - 10)
        y = self.rng.uniform(10, WORLD_H - 10)
        lenia_c = self.lenia.get_concentration_at(x, y, WORLD_W, WORLD_H)
        energy = FOOD_ENERGY_RICH if lenia_c > 0.7 else FOOD_ENERGY_BERRY
        return (x, y, energy)

    @property
    def light_level(self):
        return 0.5 + 0.5 * math.sin(2 * math.pi * self.tick / DAY_LENGTH)

    @property
    def selected(self):
        if 0 <= self.selected_idx < len(self.organisms):
            o = self.organisms[self.selected_idx]
            if o.alive:
                return o
        return None

    def select_nearest(self, mx, my):
        """Select the creature nearest to (mx, my)."""
        best_d = float('inf')
        best_i = -1
        for i, o in enumerate(self.organisms):
            if not o.alive:
                continue
            dx = abs(o.x - mx)
            dy = abs(o.y - my)
            if dx > WORLD_W / 2: dx = WORLD_W - dx
            if dy > WORLD_H / 2: dy = WORLD_H - dy
            d = dx*dx + dy*dy
            if d < best_d:
                best_d = d
                best_i = i
        if best_i >= 0:
            self.selected_idx = best_i

    def step(self):
        """Advance the entire universe by one tick."""
        self.tick += 1
        light = self.light_level

        # Update Lenia substrate
        if self.tick % LENIA_UPDATE_INTERVAL == 0:
            self.lenia.step()

        # Pheromone decay
        self.pheromone *= PHEROMONE_DECAY

        # Prepare food/hazard lists for sensing
        food_list = [(f[0], f[1], f[2]) for f in self.foods]
        hazard_list = [(h[0], h[1]) for h in self.hazards]

        # Update each organism
        alive_organisms = [o for o in self.organisms if o.alive]

        # Compute nearby mate signals for each organism
        for o in alive_organisms:
            o.nearby_mate_signal = 0.0
            o.last_saw_other = max(o.last_saw_other, 0)
            for other in alive_organisms:
                if other.id == o.id:
                    continue
                d = o.distance_to(other)
                if d < PARTHENO_ISOLATION_DIST:
                    o.last_saw_other = self.tick
                if d < FOOD_SMELL_RADIUS:
                    sig_rate = other.brain.get_mate_signal_rate()
                    o.nearby_mate_signal += sig_rate / (1.0 + d / 20.0)

        # Step each organism
        for o in alive_organisms:
            # 1. Update arousal
            o.update_arousal(light)

            # 2. Sense
            I_sensory = o.sense(food_list, hazard_list, self.walls, light)

            # 3. Check food/hazard collisions
            eaten = o.check_food_collision(self.foods)
            reward = 0.0
            if eaten:
                reward = 1.0
                for idx in sorted(eaten, reverse=True):
                    self.events.append(('eat', o.x, o.y, 15))
                    if idx < len(self.foods):
                        self.foods.pop(idx)

            pain = 0.0
            if o.check_hazard_collision(hazard_list):
                pain = 1.0
                self.events.append(('damage', o.x, o.y, 15))

            # 4. Brain step
            arousal_current = o.arousal * 8.0
            o.brain.step(I_sensory, reward=reward, pain=pain,
                         arousal_current=arousal_current)

            # 5. Motor decode and move
            action = o.brain.decode_motor()
            if action >= 0:
                o.execute_action(action, light)
            else:
                o.execute_action(3, light)  # stay

            # 6. Emit pheromone
            if o.arousal > 0.2:
                px = int(o.x / WORLD_W * PHEROMONE_W)
                py = int(o.y / WORLD_H * PHEROMONE_H)
                px = max(0, min(PHEROMONE_W - 1, px))
                py = max(0, min(PHEROMONE_H - 1, py))
                self.pheromone[py, px] += o.arousal * 0.5

            # 7. Check birth
            offspring_genome = o.check_birth()
            if offspring_genome is not None:
                self._spawn_offspring(o, offspring_genome)

        # --- Reproduction logic ---
        self._process_mating(alive_organisms)

        # --- Death cleanup ---
        newly_dead = [o for o in self.organisms if not o.alive]
        for o in newly_dead:
            self.deaths += 1
            self.events.append(('death', o.x, o.y, 30))
        self.organisms = [o for o in self.organisms if o.alive]

        # Fix selected index
        if self.selected_idx >= len(self.organisms):
            self.selected_idx = max(0, len(self.organisms) - 1)

        # --- Food regrowth ---
        if self.tick % 10 == 0:
            self._regrow_food()

        # --- Stats ---
        if self.tick % 30 == 0:
            self.pop_history.append(len(self.organisms))
            if self.organisms:
                avg_e = sum(o.energy for o in self.organisms) / len(self.organisms)
                self.energy_history.append(avg_e)

        # Decay events
        self.events = [(t, x, y, dur - 1) for t, x, y, dur in self.events if dur > 0]

    def _process_mating(self, alive):
        """Handle all three reproduction modes."""
        if len(self.organisms) >= POP_MAX:
            return

        mated_this_tick = set()

        # --- Mutual mating ---
        for i, a in enumerate(alive):
            if a.id in mated_this_tick:
                continue
            for j, b in enumerate(alive):
                if i >= j or b.id in mated_this_tick:
                    continue
                if a.distance_to(b) > MUTUAL_DISTANCE:
                    continue
                if a.can_mutual_mate(b):
                    self._do_mutual_mating(a, b)
                    mated_this_tick.add(a.id)
                    mated_this_tick.add(b.id)
                    break

        # --- Coercion ---
        for i, aggressor in enumerate(alive):
            if aggressor.id in mated_this_tick:
                continue
            for j, victim in enumerate(alive):
                if i == j or victim.id in mated_this_tick:
                    continue
                if aggressor.distance_to(victim) > COERCE_DISTANCE:
                    continue
                if aggressor.can_coerce(victim):
                    self._do_coercion(aggressor, victim)
                    mated_this_tick.add(aggressor.id)
                    mated_this_tick.add(victim.id)
                    break

        # --- Parthenogenesis ---
        for o in alive:
            if o.id in mated_this_tick:
                continue
            if (o.energy > PARTHENO_ENERGY_THRESH
                    and (self.tick - o.last_saw_other) > PARTHENO_ISOLATION_TICKS
                    and not o.gestating
                    and o.mating_cooldown <= 0):
                self._do_parthenogenesis(o)

    def _do_mutual_mating(self, a, b):
        """Execute mutual mating between a and b."""
        a.energy -= MUTUAL_ENERGY_COST
        b.energy -= MUTUAL_ENERGY_COST
        a.brain.dopamine += MUTUAL_DOPAMINE
        b.brain.dopamine += MUTUAL_DOPAMINE
        a.times_mated += 1
        b.times_mated += 1
        a.mating_cooldown = MATING_COOLDOWN
        b.mating_cooldown = MATING_COOLDOWN

        # Crossover
        g1 = a.brain.export_genome()
        g2 = b.brain.export_genome()
        child_genome = Brain.crossover(g1, g2, a.energy, b.energy, rng=self.rng)
        child_genome = Brain.mutate(child_genome, rate_mult=1.0, rng=self.rng)

        # Carrier = lower energy parent
        carrier = a if a.energy <= b.energy else b
        carrier.begin_gestation(child_genome)
        carrier.arousal = 0.0

        self.births_mutual += 1
        self.events.append(('mate', (a.x + b.x) / 2, (a.y + b.y) / 2, 20))

    def _do_coercion(self, aggressor, victim):
        """Execute forced mating."""
        aggressor.energy -= COERCE_AGGRESSOR_COST
        victim.energy -= COERCE_VICTIM_COST
        aggressor.brain.dopamine += COERCE_DOPAMINE_AGGRESSOR
        victim.brain.dopamine -= COERCE_PAIN_VICTIM
        victim.recent_damage = 0.5
        aggressor.times_mated += 1
        victim.times_coerced += 1
        victim.mating_cooldown = COERCION_COOLDOWN_VICTIM
        # Aggressor gets NO cooldown

        g1 = aggressor.brain.export_genome()
        g2 = victim.brain.export_genome()
        child_genome = Brain.crossover(g1, g2, aggressor.energy, victim.energy, rng=self.rng)
        child_genome = Brain.mutate(child_genome, rate_mult=COERCE_MUTATION_MULTIPLIER, rng=self.rng)

        victim.begin_gestation(child_genome)
        victim.arousal = 0.0

        self.births_coerced += 1
        self.events.append(('coerce', victim.x, victim.y, 20))

    def _do_parthenogenesis(self, o):
        """Emergency asexual reproduction."""
        o.energy -= PARTHENO_COST
        g = o.brain.export_genome()
        child_genome = Brain.mutate(g, rate_mult=PARTHENO_MUTATION_MULT, rng=self.rng)

        # Immediate spawn (no gestation for parthenogenesis)
        self._spawn_offspring(o, child_genome)
        o.mating_cooldown = 200
        self.births_partheno += 1
        self.events.append(('partheno', o.x, o.y, 20))

    def _spawn_offspring(self, parent, genome):
        """Create a new organism near the parent."""
        if len(self.organisms) >= POP_MAX:
            return
        offset_angle = self.rng.uniform(0, 2 * math.pi)
        nx = (parent.x + 15 * math.cos(offset_angle)) % WORLD_W
        ny = (parent.y + 15 * math.sin(offset_angle)) % WORLD_H

        child = Organism(nx, ny, genome=genome, lineage_id=parent.lineage_id, rng=self.rng)
        child.energy = OFFSPRING_ENERGY
        child.generation = parent.generation + 1
        child.color = _mutate_color(parent.color, self.rng)
        self.organisms.append(child)
        self.total_births += 1

    def _regrow_food(self):
        """Grow food based on Lenia concentrations."""
        n_attempts = 10
        for _ in range(n_attempts):
            x = self.rng.uniform(10, WORLD_W - 10)
            y = self.rng.uniform(10, WORLD_H - 10)
            c = self.lenia.get_concentration_at(x, y, WORLD_W, WORLD_H)
            if self.rng.random() < c * 0.5:
                energy = FOOD_ENERGY_RICH if c > 0.7 else FOOD_ENERGY_BERRY
                self.foods.append((x, y, energy))

        while len(self.foods) < FOOD_MIN:
            self.foods.append(self._random_food())

    def place_food(self, x, y, rich=False):
        energy = FOOD_ENERGY_RICH if rich else FOOD_ENERGY_BERRY
        self.foods.append((x, y, energy))

    def place_hazard(self, x, y):
        self.hazards.append((x, y))

    def remove_nearest_food(self, x, y, radius=20):
        best = -1
        best_d = radius * radius
        for i, (fx, fy, _) in enumerate(self.foods):
            d = (fx-x)**2 + (fy-y)**2
            if d < best_d:
                best_d = d
                best = i
        if best >= 0:
            self.foods.pop(best)

    def flood_food(self, n=20):
        for _ in range(n):
            self.foods.append(self._random_food())

    def extinction_event(self, frac=0.5):
        kill = int(len(self.organisms) * frac)
        indices = self.rng.choice(len(self.organisms), min(kill, len(self.organisms)), replace=False)
        for i in sorted(indices, reverse=True):
            self.organisms[i].alive = False


def _mutate_color(color, rng, amount=15):
    """Slightly mutate a lineage color."""
    return tuple(
        max(30, min(255, c + rng.integers(-amount, amount + 1)))
        for c in color
    )
