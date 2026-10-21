"""Generate figure: the damping factor e^{-theta' dt} beats the growth of cosh
when theta' > theta (BRACIS 2026 slides).

Two panels, linear scale, one frequency theta (theta = 1 is the largest
frequency, so it is the worst case):
  (a) the ingredients: cosh grows, the damping factor decays
  (b) the product: decays to zero if theta' > theta, grows if theta' < theta
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

THETA = 1.0
THETA_PRIME = 1.5        # constraint satisfied: theta' > theta
THETA_PRIME_BAD = 0.7    # constraint violated: theta' < theta

GROW = '#4C72B0'    # cosh (blue)
DAMP = '#55A868'    # damping factor (green)
HOTHP = '#C44E52'   # damped product (red, HoTHP color)
BAD = '#555555'

dt = np.linspace(0, 6, 400)
cosh = np.cosh(THETA * dt)
damp = np.exp(-THETA_PRIME * dt)

plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                     'axes.spines.right': False})
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

# (a) the ingredients
ax = axes[0]
ax.plot(dt, cosh, color=GROW, lw=2.6, label=r'$\cosh(\theta\,\Delta t)$: grows')
ax.plot(dt, damp, color=DAMP, lw=2.6, label=r"$e^{-\theta'\Delta t}$: decays")
ax.set_ylim(-0.3, 12)
ax.set_title('(a) growth vs. damping', fontsize=13)
ax.set_xlabel(r'$\Delta t$')
ax.legend(frameon=False, loc='upper left')

# (b) the product
ax = axes[1]
ax.plot(dt, np.exp(-THETA_PRIME_BAD * dt) * cosh, color=BAD, lw=2.2, ls='--',
        label=r"$\theta' < \theta$: grows")
ax.plot(dt, damp * cosh, color=HOTHP, lw=3.0,
        label=r"$\theta' > \theta$: goes to zero")
ax.axhline(0, color='black', lw=0.6)
ax.set_ylim(-0.1, 3.2)
ax.set_title(r"(b) the product $e^{-\theta'\Delta t}\cosh(\theta\,\Delta t)$", fontsize=13)
ax.set_xlabel(r'$\Delta t$')
ax.legend(frameon=False, loc='upper left')

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures',
                   'hyperbolic_decay.pdf')
fig.savefig(out, bbox_inches='tight')
print('saved', os.path.normpath(out))
