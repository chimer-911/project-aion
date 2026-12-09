"""
AION OMEGA — Main Entry Point
Creates the world, runs the simulation loop, handles all controls.
"""
import sys
import pygame
from omega.universe.environment import World
from omega.viz.renderer import Renderer
from omega.config import WORLD_PANEL_W, WORLD_PANEL_H, WORLD_W, WORLD_H


def main():
    print("=" * 60)
    print("  AION OMEGA — Digital Genesis")
    print("  Evolving spiking neural networks with sexual selection")
    print("=" * 60)
    print()
    print("Initializing universe...")

    world = World()
    renderer = Renderer()

    print(f"Population: {len(world.organisms)} creatures")
    print(f"Food: {len(world.foods)}  Hazards: {len(world.hazards)}")
    print("Simulation running. Controls listed on screen.")
    print()

    running = True
    while running:
        # --- Events ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                running = _handle_key(event.key, world, renderer)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                # Only handle clicks in world panel
                if mx < WORLD_PANEL_W and my < WORLD_PANEL_H:
                    # Convert screen coords to world coords
                    wx = mx / WORLD_PANEL_W * WORLD_W
                    wy = my / WORLD_PANEL_H * WORLD_H

                    mods = pygame.key.get_mods()

                    if event.button == 1:  # Left click
                        # Check if clicking on a creature
                        clicked_creature = False
                        for i, o in enumerate(world.organisms):
                            dx = abs(o.x - wx)
                            dy = abs(o.y - wy)
                            if dx > WORLD_W/2: dx = WORLD_W - dx
                            if dy > WORLD_H/2: dy = WORLD_H - dy
                            if dx*dx + dy*dy < 200:
                                world.selected_idx = i
                                clicked_creature = True
                                break
                        if not clicked_creature:
                            if mods & pygame.KMOD_SHIFT:
                                world.place_food(wx, wy, rich=True)
                            else:
                                world.place_food(wx, wy, rich=False)

                    elif event.button == 3:  # Right click
                        world.place_hazard(wx, wy)

                    elif event.button == 2:  # Middle click
                        world.remove_nearest_food(wx, wy, radius=30)

        # --- Simulation step ---
        if not renderer.paused:
            for _ in range(renderer.speed):
                world.step()

        # --- Render ---
        renderer.render(world)

    pygame.quit()
    print("AION OMEGA terminated.")


def _handle_key(key, world, renderer):
    """Handle keyboard input. Returns False if should quit."""
    sel = world.selected

    if key == pygame.K_ESCAPE:
        return False

    elif key == pygame.K_SPACE:
        renderer.paused = not renderer.paused

    elif key == pygame.K_EQUALS or key == pygame.K_PLUS:
        renderer.speed = min(renderer.speed + 1, 20)
    elif key == pygame.K_MINUS:
        renderer.speed = max(renderer.speed - 1, 1)

    elif key == pygame.K_t:  # Fast forward
        renderer.speed = 10 if renderer.speed < 10 else 1

    elif key == pygame.K_TAB:
        renderer.dash_mode = (renderer.dash_mode + 1) % 3

    elif key == pygame.K_b:
        renderer.show_lenia = not renderer.show_lenia
    elif key == pygame.K_g:
        renderer.show_pheromone = not renderer.show_pheromone
    elif key == pygame.K_r:
        renderer.show_rays = not renderer.show_rays

    elif key == pygame.K_f:
        world.flood_food(20)
    elif key == pygame.K_e:
        world.extinction_event(0.5)

    # Selected creature controls
    elif sel:
        if key == pygame.K_UP:
            sel.brain.inject_current('motor', 15.0)
        elif key == pygame.K_DOWN:
            sel.brain.inject_current('motor', -5.0)
        elif key == pygame.K_LEFT:
            sel.brain.v[63:68] += 15.0  # Left motor group
        elif key == pygame.K_RIGHT:
            sel.brain.v[68:73] += 15.0  # Right motor group

        elif key == pygame.K_d:
            sel.brain.dopamine += 0.5
        elif key == pygame.K_s:
            sel.brain.dopamine -= 0.3
            sel.recent_damage = 1.0

        elif key == pygame.K_a:
            sel.arousal = 1.0

        elif key == pygame.K_l:
            sel.brain.lesion(0.3)
        elif key == pygame.K_h:
            sel.brain.heal(0.1)

        elif key == pygame.K_k:
            sel.alive = False

        elif key == pygame.K_1:
            sel.brain.inject_current('chemo', 15.0)
        elif key == pygame.K_2:
            sel.brain.inject_current('hazard', 15.0)
        elif key == pygame.K_3:
            sel.brain.inject_current('mechano', 15.0)
        elif key == pygame.K_4:
            sel.brain.inject_current('proprio', 15.0)
        elif key == pygame.K_5:
            sel.brain.inject_current('inter', 15.0)
        elif key == pygame.K_6:
            sel.brain.inject_current('motor', 15.0)
        elif key == pygame.K_7:
            sel.brain.inject_current('reward', 15.0)
        elif key == pygame.K_8:
            sel.brain.inject_current('pain', 15.0)
        elif key == pygame.K_9:
            sel.brain.inject_current('self', 15.0)

    return True


if __name__ == "__main__":
    main()
