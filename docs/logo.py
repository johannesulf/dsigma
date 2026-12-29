import matplotlib.pyplot as plt
import numpy as np

fig = plt.figure(figsize=(5, 2.5))

plt.rcParams['font.sans-serif'] = ['Comfortaa']
plt.rcParams['text.usetex'] = False

m = 0.5


def deflect(xy, m=0):
    beta = np.linalg.norm(xy, axis=1)
    theta = beta / 2 + np.sqrt((beta / 2)**2 + m)
    xy = xy / beta[:, np.newaxis] * theta[:, np.newaxis]
    return xy


for c, r in (([0.1, -0.5], 0.4), ([0.6, 0.4], 0.4), ([-0.6, 0.5], 0.45)):
    phi = np.linspace(0, 2 * np.pi, 1000)
    xy = np.column_stack([np.sin(phi), np.cos(phi)]) * r
    xy = xy + c
    xy = deflect(xy, m=m)
    plt.fill(xy[:, 0], xy[:, 1], color='#FFB66C')

plt.gca().add_patch(plt.Circle((0, 0), color='#0093D9', radius=0.27))

plt.axis('off')
plt.gca().set_aspect('equal', 'box')
plt.text(0.05, 0.07, 'dsigma', ha='center', va='center', size=90,
         color='dimgrey', fontname='Comfortaa', fontweight='bold', zorder=1)
plt.tight_layout(pad=0)
plt.savefig('dsigma.png', transparent=True)
plt.savefig('dsigma.webp', transparent=True, pil_kwargs={'lossless': True})
