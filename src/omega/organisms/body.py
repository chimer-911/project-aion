"""
AION OMEGA — Digital Organism
Body, sensors, energy, arousal, gestation — everything about the creature.
"""
import math
import numpy as np
from omega.config import (
    N_SEGMENTS, SEGMENT_RADIUS, SEGMENT_SPACING, MOVE_SPEED, TURN_SPEED,
    ENERGY_INITIAL, ENERGY_MAX, ENERGY_MOVE_COST, ENERGY_IDLE_COST,
    ENERGY_GESTATION_COST, SENSOR_RANGE, N_CHEMO_RAYS, N_HAZARD_RAYS,
    N_NEURONS, N_SENSORY, COLLISION_RADIUS,
    WORLD_W, WORLD_H, MATURITY_AGE, AROUSAL_RISE_RATE, AROUSAL_DECAY,
    MATING_COOLDOWN, COERCION_COOLDOWN_VICTIM,
    MUTUAL_AROUSAL_THRESH, MUTUAL_ENERGY_COST, MUTUAL_MATE_SIGNAL_THRESH,
    COERCE_AROUSAL_THRESH, COERCE_ENERGY_RATIO, COERCE_AGGRESSOR_COST,
    COERCE_VICTIM_COST, COERCE_PAIN_VICTIM,
    GESTATION_TICKS, GESTATION_SPEED_MULT, OFFSPRING_ENERGY,
    NIGHT_MOVE_PENALTY, NIGHT_SMELL_PENALTY,
    R_CHEMO, R_HAZARD, R_MECHANO, R_PROPRIO, R_MATE_SIG,
    LINEAGE_COLORS, DAY_LENGTH,
)
from omega.neurons.izhikevich import Brain


class Organism:
    """A digital creature with a spiking brain, segmented body, and hormonal system."""

    _next_id = 0
    _lineage_counter = 0

    def __init__(self, x, y, genome=None, lineage_id=None, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        self.rng = rng

        # Identity
        Organism._next_id += 1
        self.id = Organism._next_id
        self.lineage_id = lineage_id if lineage_id is not None else Organism._new_lineage()
        self.species_id = 0
        self.generation = 0

        # Brain
        self.brain = Brain(genome=genome, rng=rng)

        # Body: head position + segments
        self.x = float(x)
        self.y = float(y)
        self.angle = rng.uniform(0, 2 * math.pi)
        self.segments = []
        for i in range(N_SEGMENTS):
            sx = self.x - (i + 1) * SEGMENT_SPACING * math.cos(self.angle)
            sy = self.y - (i + 1) * SEGMENT_SPACING * math.sin(self.angle)
            self.segments.append([sx, sy])

        # Vitals
        self.energy = ENERGY_INITIAL
        self.age = 0
        self.alive = True
        self.food_eaten = 0
        self.damage_taken = 0
        self.times_mated = 0
        self.times_coerced = 0
        self.offspring_count = 0
        self.speed = 0.0

        # Pain memory (decays over time)
        self.recent_damage = 0.0

        # Arousal
        self.arousal = 0.0
        self.mating_cooldown = 0

        # Gestation
        self.gestating = False
        self.gestation_timer = 0
        self.gestation_genome = None  # offspring genome waiting to be born

        # Trail
        self.trail = []
        self.max_trail = 50

        # Visual color
        self.color = LINEAGE_COLORS[self.lineage_id % len(LINEAGE_COLORS)]

        # Nearby mate signal strength (updated externally)
        self.nearby_mate_signal = 0.0

        # Last isolation tick
        self.last_saw_other = 0

    @staticmethod
    def _new_lineage():
        Organism._lineage_counter += 1
        return Organism._lineage_counter - 1

    def sense(self, foods, hazards, walls, light_level):
        """
        Build sensory input vector (30 channels).
        Vectorized with NumPy for speed.
        """
        I = np.zeros(N_NEURONS, dtype=np.float32)
        smell_mult = 1.0 if light_level > 0.3 else NIGHT_SMELL_PENALTY

        # Precompute ray sample points for chemo rays
        ray_angles_c = self.angle + np.arange(N_CHEMO_RAYS) / N_CHEMO_RAYS * 2 * math.pi
        dists = np.arange(0, SENSOR_RANGE, 20)  # [0, 20, 40, 60, 80]

        if foods:
            food_arr = np.array(foods, dtype=np.float32)  # (nf, 3): x, y, energy
            fx, fy, fe = food_arr[:, 0], food_arr[:, 1], food_arr[:, 2]
            for ray_i in range(N_CHEMO_RAYS):
                cos_a = math.cos(ray_angles_c[ray_i])
                sin_a = math.sin(ray_angles_c[ray_i])
                sx = self.x + dists * cos_a  # (5,)
                sy = self.y + dists * sin_a
                # Broadcast: (5,1) vs (1,nf) -> (5,nf)
                d2 = (sx[:, None] - fx[None, :]) ** 2 + (sy[:, None] - fy[None, :]) ** 2
                smell = fe[None, :] / (1.0 + d2 / 400.0) * smell_mult
                I[R_CHEMO[0] + ray_i] = float(smell.max()) * 15.0

        # Hazard rays
        ray_angles_h = self.angle + np.arange(N_HAZARD_RAYS) / N_HAZARD_RAYS * 2 * math.pi
        if hazards:
            haz_arr = np.array(hazards, dtype=np.float32)  # (nh, 2)
            hx, hy = haz_arr[:, 0], haz_arr[:, 1]
            for ray_i in range(N_HAZARD_RAYS):
                cos_a = math.cos(ray_angles_h[ray_i])
                sin_a = math.sin(ray_angles_h[ray_i])
                sx = self.x + dists * cos_a
                sy = self.y + dists * sin_a
                d2 = (sx[:, None] - hx[None, :]) ** 2 + (sy[:, None] - hy[None, :]) ** 2
                smell = 25.0 / (1.0 + d2 / 300.0)
                I[R_HAZARD[0] + ray_i] = float(smell.max()) * 15.0

        # Mechanosensory: 4 zones
        for zone in range(4):
            zone_angle = self.angle + (zone / 4.0) * 2 * math.pi
            check_x = self.x + 15 * math.cos(zone_angle)
            check_y = self.y + 15 * math.sin(zone_angle)
            wall_dist = max(0.1, min(
                check_x, check_y, WORLD_W - check_x, WORLD_H - check_y, 15.0
            ))
            I[R_MECHANO[0] + zone] = 15.0 / (1.0 + wall_dist)

        # Proprioceptive: 8 channels
        prop_start = R_PROPRIO[0]
        I[prop_start + 0] = (1.0 - self.energy / ENERGY_MAX) * 12.0
        I[prop_start + 1] = self.recent_damage * 10.0
        I[prop_start + 2] = self.speed * 5.0
        I[prop_start + 3] = light_level * 8.0
        I[prop_start + 4] = min(self.age / 500.0, 1.0) * 5.0
        I[prop_start + 5] = self.nearby_mate_signal * 10.0
        I[prop_start + 6] = self.arousal * 12.0
        I[prop_start + 7] = (self.gestation_timer / max(GESTATION_TICKS, 1)) * 8.0

        return I

    def update_arousal(self, light_level):
        """Update the hormonal arousal system."""
        drive = 0.0

        # Energy surplus drives libido
        if self.energy > 80:
            drive += (self.energy - 80) / 200.0

        # Nearby mate signal
        if self.nearby_mate_signal > 0.3:
            drive += self.nearby_mate_signal * 0.3

        # Daytime bonus
        if light_level > 0.5:
            drive += 0.05

        # Suppressors
        if self.age < MATURITY_AGE:
            self.arousal = 0.0
            return

        if self.mating_cooldown > 0:
            drive -= 0.5
            self.mating_cooldown -= 1

        if self.energy < 40:
            drive -= 0.3

        if self.recent_damage > 0:
            drive -= 0.2

        if self.gestating:
            drive = -1.0

        # Update
        self.arousal += AROUSAL_RISE_RATE * drive
        self.arousal *= AROUSAL_DECAY
        self.arousal = max(0.0, min(1.0, self.arousal))

    def execute_action(self, action, light_level):
        """Move the body based on motor output. Returns energy cost."""
        night_mult = NIGHT_MOVE_PENALTY if light_level < 0.3 else 1.0
        speed_mult = GESTATION_SPEED_MULT if self.gestating else 1.0

        if action == 0:  # FORWARD
            spd = MOVE_SPEED * speed_mult
            self.x += spd * math.cos(self.angle)
            self.y += spd * math.sin(self.angle)
            self.speed = spd
            cost = ENERGY_MOVE_COST * night_mult
        elif action == 1:  # LEFT
            self.angle -= TURN_SPEED
            # Also move forward slightly while turning (realistic locomotion)
            half_spd = MOVE_SPEED * 0.4 * speed_mult
            self.x += half_spd * math.cos(self.angle)
            self.y += half_spd * math.sin(self.angle)
            self.speed = half_spd
            cost = ENERGY_MOVE_COST * 0.6 * night_mult
        elif action == 2:  # RIGHT
            self.angle += TURN_SPEED
            half_spd = MOVE_SPEED * 0.4 * speed_mult
            self.x += half_spd * math.cos(self.angle)
            self.y += half_spd * math.sin(self.angle)
            self.speed = half_spd
            cost = ENERGY_MOVE_COST * 0.6 * night_mult
        else:  # STAY
            self.speed = 0.0
            cost = ENERGY_IDLE_COST

        # Wrap around (torus)
        self.x %= WORLD_W
        self.y %= WORLD_H

        # Update body segments (spring follow)
        prev_x, prev_y = self.x, self.y
        for i, seg in enumerate(self.segments):
            dx = prev_x - seg[0]
            dy = prev_y - seg[1]
            # Handle wrapping
            if abs(dx) > WORLD_W / 2:
                dx -= math.copysign(WORLD_W, dx)
            if abs(dy) > WORLD_H / 2:
                dy -= math.copysign(WORLD_H, dy)
            dist = math.sqrt(dx*dx + dy*dy)
            if dist > SEGMENT_SPACING:
                ratio = 0.3 * (dist - SEGMENT_SPACING) / dist
                seg[0] += dx * ratio
                seg[1] += dy * ratio
            seg[0] %= WORLD_W
            seg[1] %= WORLD_H
            prev_x, prev_y = seg[0], seg[1]

        # Gestation tick
        if self.gestating:
            self.gestation_timer += 1
            cost += ENERGY_GESTATION_COST

        # Trail
        self.trail.append((self.x, self.y))
        if len(self.trail) > self.max_trail:
            self.trail.pop(0)

        # Decay pain memory
        self.recent_damage *= 0.95

        self.energy -= cost
        self.age += 1

        if self.energy <= 0:
            self.alive = False

        return cost

    def check_food_collision(self, foods):
        """Check if head is touching any food. Returns list of eaten food indices."""
        eaten = []
        for i, (fx, fy, fenergy) in enumerate(foods):
            dx = self.x - fx
            dy = self.y - fy
            if abs(dx) > WORLD_W / 2:
                dx -= math.copysign(WORLD_W, dx)
            if abs(dy) > WORLD_H / 2:
                dy -= math.copysign(WORLD_H, dy)
            if dx*dx + dy*dy < COLLISION_RADIUS * COLLISION_RADIUS:
                self.energy = min(ENERGY_MAX, self.energy + fenergy)
                self.food_eaten += 1
                eaten.append(i)
        return eaten

    def check_hazard_collision(self, hazards):
        """Check if touching any hazard. Returns True if damaged."""
        for hx, hy in hazards:
            dx = self.x - hx
            dy = self.y - hy
            if abs(dx) > WORLD_W / 2:
                dx -= math.copysign(WORLD_W, dx)
            if abs(dy) > WORLD_H / 2:
                dy -= math.copysign(WORLD_H, dy)
            if dx*dx + dy*dy < COLLISION_RADIUS * COLLISION_RADIUS:
                from omega.config import HAZARD_DAMAGE
                self.energy -= HAZARD_DAMAGE
                self.damage_taken += 1
                self.recent_damage = 1.0
                if self.energy <= 0:
                    self.alive = False
                return True
        return False

    def distance_to(self, other):
        """Toroidal distance to another organism."""
        dx = abs(self.x - other.x)
        dy = abs(self.y - other.y)
        if dx > WORLD_W / 2:
            dx = WORLD_W - dx
        if dy > WORLD_H / 2:
            dy = WORLD_H - dy
        return math.sqrt(dx*dx + dy*dy)

    def can_mutual_mate(self, other):
        """Check if mutual mating conditions are met."""
        if not self.alive or not other.alive:
            return False
        if self.gestating or other.gestating:
            return False
        if self.mating_cooldown > 0 or other.mating_cooldown > 0:
            return False
        if self.age < MATURITY_AGE or other.age < MATURITY_AGE:
            return False
        if self.arousal < MUTUAL_AROUSAL_THRESH or other.arousal < MUTUAL_AROUSAL_THRESH:
            return False
        if self.brain.get_mate_signal_rate() < MUTUAL_MATE_SIGNAL_THRESH:
            return False
        if other.brain.get_mate_signal_rate() < MUTUAL_MATE_SIGNAL_THRESH:
            return False
        return True

    def can_coerce(self, victim):
        """Check if this creature can coerce the victim."""
        if not self.alive or not victim.alive:
            return False
        if self.gestating or victim.gestating:
            return False
        if self.mating_cooldown > 0:
            return False
        if self.age < MATURITY_AGE:
            return False
        if self.arousal < COERCE_AROUSAL_THRESH:
            return False
        if self.energy < victim.energy * COERCE_ENERGY_RATIO:
            return False
        return True

    def begin_gestation(self, offspring_genome):
        """Start carrying an offspring."""
        self.gestating = True
        self.gestation_timer = 0
        self.gestation_genome = offspring_genome

    def check_birth(self):
        """Check if gestation is complete. Returns offspring genome or None."""
        if self.gestating and self.gestation_timer >= GESTATION_TICKS:
            genome = self.gestation_genome
            self.gestating = False
            self.gestation_timer = 0
            self.gestation_genome = None
            self.offspring_count += 1
            return genome
        return None
