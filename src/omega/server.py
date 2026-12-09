"""
AION OMEGA — 3D Visualization Server
Runs the simulation and serves a Three.js 3D viewer via HTTP.
"""
import http.server
import json
import math
import os
import threading
import time
import webbrowser
import numpy as np
from pathlib import Path


class _NpEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars/arrays."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
from omega.universe.environment import World
from omega.config import WORLD_W, WORLD_H, DAY_LENGTH, REGIONS


class OmegaServer:
    """Runs simulation in background, serves state via REST API."""

    def __init__(self):
        self.world = World()
        self.lock = threading.Lock()
        self.running = True
        self.speed = 1
        self.paused = False

    def sim_loop(self):
        while self.running:
            if not self.paused:
                with self.lock:
                    for _ in range(self.speed):
                        self.world.step()
            time.sleep(0.016)

    def get_state(self):
        with self.lock:
            w = self.world
            creatures = []
            for i, o in enumerate(w.organisms):
                if not o.alive:
                    continue
                segs = [[o.x / 10, o.y / 10]] + [[s[0] / 10, s[1] / 10] for s in o.segments]
                # Determine behavioral state
                rates = o.brain.get_region_rates()
                chemo_act = rates.get('chemo', 0)
                hazard_act = rates.get('hazard', 0)
                mate_act = rates.get('mate_sig', 0)
                if hazard_act > 0.08:
                    bstate = 'FLEE'
                elif o.arousal > 0.5 and mate_act > 0.05:
                    bstate = 'MATE'
                elif chemo_act > 0.05:
                    bstate = 'HUNT'
                elif o.gestating:
                    bstate = 'GEST'
                elif o.speed > 0.5:
                    bstate = 'ROAM'
                else:
                    bstate = 'IDLE'
                c = {
                    'id': o.id, 'segs': segs,
                    'angle': float(o.angle),
                    'energy': round(float(o.energy), 1),
                    'arousal': round(float(o.arousal), 3),
                    'age': int(o.age),
                    'color': list(int(x) for x in o.color),
                    'gestating': bool(o.gestating),
                    'food_eaten': int(o.food_eaten),
                    'sel': (i == w.selected_idx),
                    'spd': round(float(o.speed), 2),
                    'st': bstate,
                }
                if i == w.selected_idx:
                    rates = o.brain.get_region_rates()
                    c['brain'] = {
                        'rates': {k: round(v, 4) for k, v in rates.items()},
                        'dop': round(o.brain.dopamine, 4),
                    }
                    c['mated'] = o.times_mated
                    c['coerced'] = o.times_coerced
                    c['offspring'] = o.offspring_count
                    c['dmg'] = o.damage_taken
                    c['gen'] = o.generation
                    c['conns'] = int(o.brain.conn_mask.sum())
                creatures.append(c)

            foods = [[f[0] / 10, f[1] / 10, f[2]] for f in w.foods]
            hazards = [[h[0] / 10, h[1] / 10] for h in w.hazards]
            evts = [[e[0], e[1] / 10, e[2] / 10, e[3]] for e in w.events]

            return {
                'tick': w.tick, 'light': round(w.light_level, 3),
                'foods': foods, 'hazards': hazards,
                'creatures': creatures, 'events': evts,
                'pop': len(w.organisms),
                'bm': w.births_mutual, 'bc': w.births_coerced,
                'bp': w.births_partheno, 'deaths': w.deaths,
                'tb': w.total_births, 'paused': self.paused,
                'speed': self.speed,
            }

    def handle_action(self, action):
        with self.lock:
            w = self.world
            cmd = action.get('cmd', '')
            sel = w.selected
            if cmd == 'select':
                w.select_nearest(action['x'] * 10, action['z'] * 10)
            elif cmd == 'food':
                w.place_food(action['x'] * 10, action['z'] * 10, rich=action.get('rich', False))
            elif cmd == 'hazard':
                w.place_hazard(action['x'] * 10, action['z'] * 10)
            elif cmd == 'flood':
                w.flood_food(20)
            elif cmd == 'extinction':
                w.extinction_event(0.5)
            elif cmd == 'pause':
                self.paused = not self.paused
            elif cmd == 'speed_up':
                self.speed = min(self.speed + 1, 20)
            elif cmd == 'speed_down':
                self.speed = max(self.speed - 1, 1)
            elif cmd == 'dopamine' and sel:
                sel.brain.dopamine += 0.5
            elif cmd == 'pain' and sel:
                sel.brain.dopamine -= 0.3; sel.recent_damage = 1.0
            elif cmd == 'arousal' and sel:
                sel.arousal = 1.0
            elif cmd == 'lesion' and sel:
                sel.brain.lesion(0.3)
            elif cmd == 'heal' and sel:
                sel.brain.heal(0.1)
            elif cmd == 'kill' and sel:
                sel.alive = False


server_instance = None


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # silence logs

    def do_GET(self):
        if self.path == '/api/state':
            data = server_instance.get_state()
            self._json_response(data)
        elif self.path == '/' or self.path == '/index.html':
            self._serve_file('index.html', 'text/html')
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == '/api/action':
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)
            try:
                action = json.loads(body)
                server_instance.handle_action(action)
                self._json_response({'ok': True})
            except Exception as e:
                self._json_response({'error': str(e)}, 400)
        else:
            self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    def _json_response(self, data, code=200):
        payload = json.dumps(data, separators=(',', ':'), cls=_NpEncoder).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self._cors_headers()
        self.end_headers()
        self.wfile.write(payload)

    def _cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def _serve_file(self, filename, content_type):
        fpath = Path(__file__).parent / 'static' / filename
        if fpath.exists():
            data = fpath.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', len(data))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404, f'{filename} not found')


class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def main():
    global server_instance
    import argparse

    parser = argparse.ArgumentParser(description="AION OMEGA — 3D Living Universe Server")
    parser.add_argument("--port", type=int, default=8080, help="Starting port number (default: 8080)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
    args, _ = parser.parse_known_args()

    server_instance = OmegaServer()

    httpd = None
    bound_port = args.port
    for candidate in range(args.port, args.port + 15):
        try:
            httpd = _ReusableThreadingHTTPServer(('127.0.0.1', candidate), Handler)
            bound_port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        raise RuntimeError(f"No free TCP port found in range {args.port}-{args.port + 14}")

    sim_thread = threading.Thread(target=server_instance.sim_loop, daemon=True)
    sim_thread.start()

    print("=" * 60)
    print("  AION OMEGA - Digital Genesis (3D)")
    print("=" * 60)
    print(f"  Population: {len(server_instance.world.organisms)} creatures")
    print(f"  Open in browser: http://127.0.0.1:{bound_port}")
    print("  Press Ctrl+C to stop")
    print("=" * 60)

    if not args.no_browser:
        webbrowser.open(f'http://127.0.0.1:{bound_port}')

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server_instance.running = False
        httpd.server_close()


if __name__ == '__main__':
    main()
