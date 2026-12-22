"""The live demo (docs/index.html) must compute the same flow as the reference solver.

Needs a browser:  pip install playwright && playwright install chromium
"""
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import lbm_cpu as lbm  # noqa: E402

NX, NY, U_IN, STEPS = 512, 160, 0.1, 300
CHROME = sys.argv[1] if len(sys.argv) > 1 else None      # path of an installed browser

# Runs in the page: same start as the reference solver, then 300 steps.
RUN = f"""() => {{
  sim.reynolds = 100;
  sim.wiggle = 0.01;
  sim.step(true);
  for (let k = 0; k < {STEPS}; ++k) sim.step();
  sim.computeVelocity();
  const field = new Float32Array({4 * NX * NY});
  gl.readPixels(0, 0, {NX}, {NY}, gl.RGBA, gl.FLOAT, field);
  return [Array.from(field), Array.from(sim.solid), gl.getError()];
}}"""


def stream(f):
    return np.stack([np.roll(f[i], (lbm.CY[i], lbm.CX[i]), axis=(0, 1)) for i in range(9)])


def unstream(f):
    return np.stack([np.roll(f[i], (-lbm.CY[i], -lbm.CX[i]), axis=(0, 1)) for i in range(9)])


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=[
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = browser.new_page()
        page.goto((ROOT / "docs/index.html").as_uri())
        page.click("#pause")
        field, solid, gl_error = page.evaluate(RUN)
        browser.close()
    demo = np.array(field).reshape(NY, NX, 4).transpose(2, 0, 1)[:2]
    solid = np.array(solid).reshape(NY, NX) > 0

    # The demo cuts the time step at another point, like the fused CUDA kernel.
    omega = 1 / (3 * U_IN * 32 / 100 + 0.5)
    f = stream(lbm.initial_state(NX, NY, U_IN, np.float64))
    for _ in range(STEPS):
        f = lbm.step(f, omega, solid, U_IN)
    _, ux, uy = lbm.moments(unstream(f))
    reference = np.where(solid, 0, np.stack([ux, uy]))

    worst = np.abs(demo - reference).max() / np.hypot(*reference).max()
    ok = gl_error == 0 and worst < 1e-3
    print(f"{'PASS' if ok else 'FAIL'}: largest velocity difference {worst:.1e}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
