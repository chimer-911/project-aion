"""
AION OMEGA — Pygame-CE Renderer
Full visualization: world view + brain dashboard + stats.
"""
import math
import numpy as np
import pygame
from omega.config import (
    SCREEN_W, SCREEN_H, WORLD_PANEL_W, WORLD_PANEL_H, DASH_X, DASH_W,
    WORLD_W, WORLD_H, FPS, FONT_SM, FONT_MD, FONT_LG,
    C_BG, C_WORLD_BG, C_FOOD, C_FOOD_RICH, C_HAZARD, C_WALL,
    C_TEXT, C_DIM, C_PANEL, C_BORDER, C_DOPAMINE_POS, C_DOPAMINE_NEG, C_AROUSAL,
    REGION_COLORS, REGIONS, N_NEURONS, N_ACTIONS, MOTOR_START, NEURONS_PER_ACTION,
    SEGMENT_RADIUS, DAY_LENGTH,
)


class Renderer:
    """Full pygame visualization for AION OMEGA."""

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("AION OMEGA - Digital Genesis")
        self.clock = pygame.time.Clock()
        self.font_sm = pygame.font.SysFont("consolas", FONT_SM)
        self.font_md = pygame.font.SysFont("consolas", FONT_MD)
        self.font_lg = pygame.font.SysFont("consolas", FONT_LG)

        # Surfaces
        self.world_surf = pygame.Surface((WORLD_PANEL_W, WORLD_PANEL_H))
        self.dash_surf = pygame.Surface((DASH_W, SCREEN_H))

        # View state
        self.show_lenia = True
        self.show_pheromone = False
        self.show_rays = False
        self.show_trails = True
        self.dash_mode = 0  # 0=brain, 1=evolution, 2=metrics
        self.paused = False
        self.speed = 1

        # Precomputed
        self.world_scale_x = WORLD_PANEL_W / WORLD_W
        self.world_scale_y = WORLD_PANEL_H / WORLD_H

    def wx(self, x):
        return int(x * self.world_scale_x)

    def wy(self, y):
        return int(y * self.world_scale_y)

    def render(self, world):
        """Render everything."""
        self._render_world(world)
        self._render_dashboard(world)
        self.screen.blit(self.world_surf, (0, 0))
        self.screen.blit(self.dash_surf, (DASH_X, 0))
        # Bottom bar
        self._render_bottom_bar(world)
        pygame.display.flip()
        return self.clock.tick(FPS)

    def _render_world(self, world):
        """Render the world view."""
        light = world.light_level
        bg_mult = max(0.3, light)
        bg = tuple(int(c * bg_mult) for c in C_WORLD_BG)
        self.world_surf.fill(bg)

        # Lenia overlay
        if self.show_lenia:
            self._draw_lenia(world)

        # Pheromone overlay
        if self.show_pheromone:
            self._draw_pheromone(world)

        # Food
        for fx, fy, fenergy in world.foods:
            color = C_FOOD_RICH if fenergy > 25 else C_FOOD
            r = 4 if fenergy > 25 else 3
            pygame.draw.circle(self.world_surf, color, (self.wx(fx), self.wy(fy)), r)
            # Glow
            glow_surf = pygame.Surface((r*6, r*6), pygame.SRCALPHA)
            pygame.draw.circle(glow_surf, (*color, 30), (r*3, r*3), r*3)
            self.world_surf.blit(glow_surf, (self.wx(fx)-r*3, self.wy(fy)-r*3))

        # Hazards
        pulse = int(3 + 2 * math.sin(world.tick * 0.15))
        for hx, hy in world.hazards:
            pygame.draw.circle(self.world_surf, C_HAZARD, (self.wx(hx), self.wy(hy)), pulse)

        # Walls
        for x1, y1, x2, y2 in world.walls:
            pygame.draw.line(self.world_surf, C_WALL,
                             (self.wx(x1), self.wy(y1)), (self.wx(x2), self.wy(y2)), 2)

        # Creatures
        for i, o in enumerate(world.organisms):
            if not o.alive:
                continue
            self._draw_organism(o, i == world.selected_idx, world)

        # Events (flashes)
        for etype, ex, ey, dur in world.events:
            alpha = int(255 * dur / 30)
            if etype == 'eat':
                c = (*C_FOOD, min(alpha, 255))
            elif etype == 'damage':
                c = (*C_HAZARD, min(alpha, 255))
            elif etype in ('mate', 'coerce', 'partheno'):
                c = (255, 255, 255, min(alpha, 255))
            elif etype == 'death':
                c = (100, 0, 0, min(alpha, 255))
            else:
                continue
            flash = pygame.Surface((20, 20), pygame.SRCALPHA)
            pygame.draw.circle(flash, c, (10, 10), 10)
            self.world_surf.blit(flash, (self.wx(ex) - 10, self.wy(ey) - 10))

    def _draw_lenia(self, world):
        """Draw Lenia field as a subtle color wash."""
        try:
            field = world.lenia.get_field_upscaled(WORLD_PANEL_W // 4, WORLD_PANEL_H // 4)
            lenia_surf = pygame.Surface((field.shape[1], field.shape[0]), pygame.SRCALPHA)
            arr = pygame.surfarray.pixels3d(lenia_surf)
            f = (field.T * 60).clip(0, 60).astype(np.uint8)
            arr[:, :, 0] = f // 3
            arr[:, :, 1] = f
            arr[:, :, 2] = f // 2
            del arr
            lenia_surf.set_alpha(80)
            scaled = pygame.transform.scale(lenia_surf, (WORLD_PANEL_W, WORLD_PANEL_H))
            self.world_surf.blit(scaled, (0, 0))
        except Exception:
            pass

    def _draw_pheromone(self, world):
        """Draw pheromone field overlay."""
        try:
            ph = world.pheromone
            ph_surf = pygame.Surface((ph.shape[1], ph.shape[0]), pygame.SRCALPHA)
            arr = pygame.surfarray.pixels3d(ph_surf)
            f = (ph.T * 200).clip(0, 200).astype(np.uint8)
            arr[:, :, 0] = f
            arr[:, :, 1] = f // 4
            arr[:, :, 2] = f
            del arr
            ph_surf.set_alpha(60)
            scaled = pygame.transform.scale(ph_surf, (WORLD_PANEL_W, WORLD_PANEL_H))
            self.world_surf.blit(scaled, (0, 0))
        except Exception:
            pass

    def _draw_organism(self, o, selected, world):
        """Draw a single creature."""
        brightness = max(0.3, min(1.0, o.energy / 150.0))
        color = tuple(int(c * brightness) for c in o.color)

        # Trail
        if self.show_trails and len(o.trail) > 1:
            for i in range(1, len(o.trail)):
                alpha = int(60 * i / len(o.trail))
                tx, ty = o.trail[i]
                pygame.draw.circle(self.world_surf, (*C_DIM[:3],),
                                   (self.wx(tx), self.wy(ty)), 1)

        # Body segments
        for i, (sx, sy) in enumerate(o.segments):
            r = max(2, int(SEGMENT_RADIUS * self.world_scale_x * (1.0 - i * 0.12)))
            pygame.draw.circle(self.world_surf, color, (self.wx(sx), self.wy(sy)), r)

        # Head (larger, brighter)
        head_r = int(SEGMENT_RADIUS * self.world_scale_x * 1.3)
        # Gestation pulse
        if o.gestating and (world.tick % 30) < 15:
            head_r += 1
        pygame.draw.circle(self.world_surf, color, (self.wx(o.x), self.wy(o.y)), head_r)

        # Arousal indicator (pink glow when aroused)
        if o.arousal > 0.3:
            glow_r = int(head_r + o.arousal * 8)
            glow = pygame.Surface((glow_r*2, glow_r*2), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*C_AROUSAL, int(o.arousal * 50)),
                               (glow_r, glow_r), glow_r)
            self.world_surf.blit(glow, (self.wx(o.x) - glow_r, self.wy(o.y) - glow_r))

        # Direction indicator
        dx = int(head_r * 1.5 * math.cos(o.angle))
        dy = int(head_r * 1.5 * math.sin(o.angle))
        pygame.draw.line(self.world_surf, (255, 255, 255),
                         (self.wx(o.x), self.wy(o.y)),
                         (self.wx(o.x) + dx, self.wy(o.y) + dy), 1)

        # Selected highlight
        if selected:
            pygame.draw.circle(self.world_surf, (255, 255, 255),
                               (self.wx(o.x), self.wy(o.y)), head_r + 3, 1)
            # Draw sensor rays
            if self.show_rays:
                for ri in range(12):
                    ra = o.angle + (ri / 12) * 2 * math.pi
                    ex = o.x + 80 * math.cos(ra)
                    ey = o.y + 80 * math.sin(ra)
                    pygame.draw.line(self.world_surf, (40, 80, 60),
                                     (self.wx(o.x), self.wy(o.y)),
                                     (self.wx(ex), self.wy(ey)), 1)

    def _render_dashboard(self, world):
        """Render the right-side dashboard."""
        self.dash_surf.fill(C_PANEL)
        sel = world.selected

        if self.dash_mode == 0 and sel:
            self._draw_brain_view(sel, world)
        elif self.dash_mode == 1:
            self._draw_evolution_view(world)
        else:
            self._draw_stats_view(world)

    def _draw_brain_view(self, o, world):
        """Draw spike raster + brain state + creature stats."""
        y_off = 5

        # Title
        title = self.font_md.render(f"Creature #{o.id}  Gen:{o.generation}  Age:{o.age}", True, C_TEXT)
        self.dash_surf.blit(title, (10, y_off))
        y_off += 22

        # --- Spike raster (top 200px) ---
        raster_h = 180
        pygame.draw.rect(self.dash_surf, (25, 25, 35), (5, y_off, DASH_W - 10, raster_h))
        if o.brain.spike_history:
            min_t = max(0, o.brain.t - 300)
            for t, nidx in o.brain.spike_history:
                if t < min_t:
                    continue
                rx = int((t - min_t) / 300 * (DASH_W - 20)) + 10
                ry = int(nidx / N_NEURONS * raster_h) + y_off
                # Color by region
                col = C_TEXT
                for rname, (rs, re) in REGIONS.items():
                    if rs <= nidx < re:
                        col = REGION_COLORS.get(rname, C_TEXT)
                        break
                self.dash_surf.set_at((min(rx, DASH_W-1), min(ry, y_off+raster_h-1)), col)
        y_off += raster_h + 5

        # --- Region firing rates ---
        bar_h = 12
        rates = o.brain.get_region_rates()
        for rname, (rs, re) in REGIONS.items():
            rate = rates.get(rname, 0)
            col = REGION_COLORS.get(rname, C_TEXT)
            label = self.font_sm.render(f"{rname[:6]:>6}", True, col)
            self.dash_surf.blit(label, (10, y_off))
            bw = int(rate * 400)
            pygame.draw.rect(self.dash_surf, col, (80, y_off + 1, min(bw, 300), bar_h - 2))
            y_off += bar_h + 1
        y_off += 5

        # --- Motor population code ---
        actions = ['FWD', 'LEFT', 'RIGHT', 'STAY']
        motor_x = 10
        for a in range(N_ACTIONS):
            s = MOTOR_START + a * NEURONS_PER_ACTION
            e = s + NEURONS_PER_ACTION
            count = o.brain.spike_counts[s:e].sum()
            bh = min(int(count * 3), 50)
            col = (255, 120, 120) if bh > 0 else (60, 60, 60)
            pygame.draw.rect(self.dash_surf, col, (motor_x, y_off + 50 - bh, 40, bh))
            lbl = self.font_sm.render(actions[a], True, C_TEXT)
            self.dash_surf.blit(lbl, (motor_x + 5, y_off + 52))
            motor_x += 55
        y_off += 70

        # --- Dopamine ---
        dop = o.brain.dopamine
        dop_col = C_DOPAMINE_POS if dop >= 0 else C_DOPAMINE_NEG
        lbl = self.font_sm.render(f"Dopamine: {dop:+.3f}", True, dop_col)
        self.dash_surf.blit(lbl, (10, y_off))
        bw = int(abs(dop) * 200)
        pygame.draw.rect(self.dash_surf, dop_col, (180, y_off + 2, min(bw, 200), 10))
        y_off += 18

        # --- Arousal ---
        lbl = self.font_sm.render(f"Arousal:  {o.arousal:.3f}", True, C_AROUSAL)
        self.dash_surf.blit(lbl, (10, y_off))
        bw = int(o.arousal * 200)
        pygame.draw.rect(self.dash_surf, C_AROUSAL, (180, y_off + 2, bw, 10))
        y_off += 18

        # --- Energy ---
        e_pct = o.energy / 200.0
        e_col = (80, 220, 80) if e_pct > 0.3 else (220, 80, 80)
        lbl = self.font_sm.render(f"Energy:   {o.energy:.1f}/200", True, e_col)
        self.dash_surf.blit(lbl, (10, y_off))
        pygame.draw.rect(self.dash_surf, e_col, (180, y_off + 2, int(e_pct * 200), 10))
        y_off += 18

        # --- Stats ---
        stats = [
            f"Food eaten: {o.food_eaten}",
            f"Damage:     {o.damage_taken}",
            f"Mated:      {o.times_mated}  Coerced: {o.times_coerced}",
            f"Offspring:  {o.offspring_count}",
            f"Gestation:  {'YES' if o.gestating else 'no'}"
            + (f" ({o.gestation_timer}/{50})" if o.gestating else ""),
            f"Connections:{int(o.brain.conn_mask.sum())}",
        ]
        for s in stats:
            lbl = self.font_sm.render(s, True, C_DIM)
            self.dash_surf.blit(lbl, (10, y_off))
            y_off += 15

    def _draw_evolution_view(self, world):
        """Draw population & evolution stats."""
        y_off = 5
        title = self.font_md.render("EVOLUTION", True, C_TEXT)
        self.dash_surf.blit(title, (10, y_off)); y_off += 25

        stats = [
            f"Population: {len(world.organisms)}",
            f"Generation: {max((o.generation for o in world.organisms), default=0)}",
            f"Births: {world.total_births} (Mutual:{world.births_mutual} "
            f"Coerced:{world.births_coerced} Partheno:{world.births_partheno})",
            f"Deaths: {world.deaths}",
            f"Tick: {world.tick}  Day: {world.tick // DAY_LENGTH}",
        ]
        for s in stats:
            lbl = self.font_sm.render(s, True, C_TEXT)
            self.dash_surf.blit(lbl, (10, y_off)); y_off += 16

        # Population graph
        y_off += 10
        lbl = self.font_sm.render("Population History:", True, C_DIM)
        self.dash_surf.blit(lbl, (10, y_off)); y_off += 15
        if len(world.pop_history) > 1:
            graph_w = DASH_W - 30
            graph_h = 100
            pygame.draw.rect(self.dash_surf, (25, 25, 35), (10, y_off, graph_w, graph_h))
            data = world.pop_history[-graph_w:]
            max_v = max(data) if data else 1
            for i in range(1, len(data)):
                x1 = 10 + (i - 1) * graph_w // len(data)
                x2 = 10 + i * graph_w // len(data)
                y1 = y_off + graph_h - int(data[i-1] / max(max_v, 1) * graph_h)
                y2 = y_off + graph_h - int(data[i] / max(max_v, 1) * graph_h)
                pygame.draw.line(self.dash_surf, (100, 200, 255), (x1, y1), (x2, y2), 1)
        y_off += 115

        # Energy graph
        lbl = self.font_sm.render("Avg Energy:", True, C_DIM)
        self.dash_surf.blit(lbl, (10, y_off)); y_off += 15
        if len(world.energy_history) > 1:
            graph_w = DASH_W - 30
            graph_h = 100
            pygame.draw.rect(self.dash_surf, (25, 25, 35), (10, y_off, graph_w, graph_h))
            data = world.energy_history[-graph_w:]
            max_v = max(data) if data else 1
            for i in range(1, len(data)):
                x1 = 10 + (i - 1) * graph_w // len(data)
                x2 = 10 + i * graph_w // len(data)
                y1 = y_off + graph_h - int(data[i-1] / max(max_v, 1) * graph_h)
                y2 = y_off + graph_h - int(data[i] / max(max_v, 1) * graph_h)
                pygame.draw.line(self.dash_surf, (100, 255, 100), (x1, y1), (x2, y2), 1)

    def _draw_stats_view(self, world):
        """Draw general world stats."""
        y_off = 5
        title = self.font_md.render("METRICS", True, C_TEXT)
        self.dash_surf.blit(title, (10, y_off)); y_off += 25

        light = world.light_level
        time_str = "DAY" if light > 0.5 else ("DUSK" if light > 0.3 else "NIGHT")
        stats = [
            f"Tick: {world.tick}",
            f"Time: {time_str} (light={light:.2f})",
            f"Food: {len(world.foods)}",
            f"Hazards: {len(world.hazards)}",
            f"Speed: {self.speed}x",
            f"Paused: {self.paused}",
            "",
            "Controls:",
            "LClick: food  RClick: hazard",
            "Click creature: select",
            "Arrows: inject motor current",
            "D: dopamine  S: pain  A: arousal",
            "L: lesion  H: heal  K: kill",
            "E: extinction  F: flood food",
            "SPACE: pause  +/-: speed",
            "T: fast-forward  TAB: view",
            "G: pheromone  B: lenia  R: rays",
            "ESC: quit",
        ]
        for s in stats:
            lbl = self.font_sm.render(s, True, C_TEXT if s and not s.startswith(" ") else C_DIM)
            self.dash_surf.blit(lbl, (10, y_off)); y_off += 14

    def _render_bottom_bar(self, world):
        """Render bottom status bar."""
        bar_y = SCREEN_H - 25
        pygame.draw.rect(self.screen, C_PANEL, (0, bar_y, SCREEN_W, 25))
        fps = self.clock.get_fps()
        light = world.light_level
        dn = "DAY" if light > 0.5 else ("DUSK" if light > 0.3 else "NIGHT")
        txt = (f"FPS:{fps:.0f}  Tick:{world.tick}  Pop:{len(world.organisms)}  "
               f"{dn}  Speed:{self.speed}x  "
               f"{'PAUSED' if self.paused else 'RUNNING'}  "
               f"[TAB:view B:lenia G:pheromone R:rays]")
        lbl = self.font_sm.render(txt, True, C_DIM)
        self.screen.blit(lbl, (10, bar_y + 5))
