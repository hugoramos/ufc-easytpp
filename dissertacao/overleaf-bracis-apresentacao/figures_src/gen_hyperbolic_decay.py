"""Generate figure: how the damping factor e^{-theta' dt} beats the growth of
cosh/sinh and guarantees exponential decay (BRACIS 2026 slides).

Three panels, one frequency theta and theta' > theta:
  (a) cosh and sinh grow, the damping factor decays (linear scale)
  (b) log scale: exponents add, so the slope of the product is -(theta' - theta)
  (c) damped cosh/sinh both go to zero exponentially (the sinh term starts
      at zero, so it rises briefly before decaying)
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

THETA = 1.0
THETA_PRIME = 1.5        # constraint satisfied: theta' > theta
THETA_PRIME_BAD = 0.7    # constraint violated: theta' < theta

GROW = '#4C72B0'    # cosh / sinh (blue)
DAMP = '#55A868'    # damping factor (green)
HOTHP = '#C44E52'   # damped product (red, HoTHP color)
BAD = '#555555'

dt = np.linspace(0, 6, 400)
cosh = np.cosh(THETA * dt)
sinh = np.sinh(THETA * dt)
damp = np.exp(-THETA_PRIME * dt)

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False})
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

# (a) growth vs. damping
ax = axes[0]
ax.plot(dt, cosh, color=GROW, lw=2.2, label=r'$\cosh(\theta\,\Delta t)$')
ax.plot(dt, sinh, color=GROW, lw=2.2, ls='--', label=r'$\sinh(\theta\,\Delta t)$')
ax.plot(dt, damp, color=DAMP, lw=2.2, label=r"$e^{-\theta'\Delta t}$")
ax.set_ylim(-0.5, 12)
ax.set_title('(a) cosh and sinh grow without bound', fontsize=12)
ax.set_xlabel(r'$\Delta t$')
ax.legend(frameon=False, loc='upper left')

# (b) log scale: exponents add
ax = axes[1]
ax.semilogy(dt, cosh, color=GROW, lw=2.2, label=r'$\cosh \sim e^{+\theta\Delta t}$')
ax.semilogy(dt, damp, color=DAMP, lw=2.2, label=r"$e^{-\theta'\Delta t}$")
ax.semilogy(dt, damp * cosh, color=HOTHP, lw=2.8,
            label=r"product $\sim e^{-(\theta'-\theta)\Delta t}$")
ax.semilogy(dt, np.exp(-THETA_PRIME_BAD * dt) * cosh, color=BAD, lw=1.8, ls=(0, (2, 2)),
            label=r"if $\theta' < \theta$: grows")
ax.set_ylim(1e-4, 1e3)
ax.set_title(r"(b) log scale: slopes add", fontsize=12)
ax.set_xlabel(r'$\Delta t$')
ax.legend(frameon=False, loc='lower left', fontsize=9.5)

# (c) damped kernel decays
ax = axes[2]
ax.plot(dt, damp * cosh, color=HOTHP, lw=2.8, label=r"$e^{-\theta'\Delta t}\cosh(\theta\Delta t)$")
ax.plot(dt, damp * sinh, color=HOTHP, lw=2.2, ls='--', label=r"$e^{-\theta'\Delta t}\sinh(\theta\Delta t)$")
ax.axhline(0, color='black', lw=0.6)
ax.set_title(r"(c) with $\theta' > \theta$: both terms vanish", fontsize=12)
ax.set_xlabel(r'$\Delta t$')
ax.legend(frameon=False, loc='upper right')

fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures',
                   'hyperbolic_decay.pdf')
fig.savefig(out, bbox_inches='tight')
print('saved', os.path.normpath(out))
