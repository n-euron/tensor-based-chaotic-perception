
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
"""
# ============================================================
# Load J and initial condition
# ============================================================

J = np.load(r"F:\pnas\python codes\J_sompolinsky.npy")
X0 = np.load(r"F:\pnas\python codes\X0_sompolinsky.npy")
N_neurons = J.shape[0]

# ============================================================
# Parameters
# ============================================================

g = 1.22
observed_neuron = 0
n_steps = 5000
tau = 85          # fixed delay for reconstruction
m = 3
dt_values = [0.01, 0.25, 0.30, 0.35, 0.40, 0.45]

# ============================================================
# Activation function
# ============================================================

def phi(x):
    return np.tanh(x)

# ============================================================
# Delay embedding
# ============================================================

def delay_embedding(signal, tau, m=3):

    M = len(signal) - (m - 1) * tau

    Y = np.zeros((M, m))

    for k in range(m):
        Y[:, k] = signal[k * tau : k * tau + M]

    return Y

# ============================================================
# Plot
# ============================================================
fig = plt.figure(figsize=(12, 8))
for i, dt in enumerate(dt_values):

    # --------------------------------------------------------
    # Simulate network
    # --------------------------------------------------------

    X = X0.copy()

    trace = np.zeros(n_steps)

    for t in range(n_steps):

        trace[t] = X[observed_neuron]

        dX = -X + g * (J @ phi(X))

        X += dt * dX

    # --------------------------------------------------------
    # Remove transient
    # --------------------------------------------------------

    trace = trace[2000:]

    # --------------------------------------------------------
    # Reconstruction
    # --------------------------------------------------------

    Xrec = delay_embedding(
        trace,
        tau=tau,
        m=m
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2, 3, i + 1,
        projection='3d'
    )

    ax.plot(
        Xrec[:, 0],
        Xrec[:, 1],
        Xrec[:, 2],
        color='black',
        linewidth=1.5
    )


    # Position and orientation of the parameter label
    label_x = 0.4
    label_y = 0.19
    label_angle = -18

    ax.text2D(
    label_x,
    label_y,
    rf'$\mathbf{{\delta t={dt:.2f}}}$',
    transform=ax.transAxes,
    fontsize=15,
    fontweight='bold',
    rotation=label_angle,
    rotation_mode='anchor',
    ha='center',
    va='center'
)

 

    # Axis labels only for the first subplot
    if i == 0:
        ax.set_xlabel(r'$\mathbf{x(t)}$', fontsize=15, fontweight='bold', labelpad=1)
        ax.set_ylabel(r'$\mathbf{x(t+\tau)}$', fontsize=15, fontweight='bold', labelpad=1)
        ax.set_zlabel(r'$\mathbf{x(t+2\tau)}$', fontsize=15, fontweight='bold', labelpad=1)
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False


# ============================================================
# Save PDF
# ============================================================

with PdfPages("Sompolinsky_dt_effect.pdf") as pdf:
    pdf.savefig(fig, bbox_inches='tight')

plt.show()
plt.close(fig)
"""



#####################################################################################################
# # ============================================================
# # Load saved network and initial condition
# # ============================================================
#

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

J = np.load(r"F:\pnas\python codes\J_sompolinsky.npy")
X0 = np.load(r"F:\pnas\python codes\X0_sompolinsky.npy")
# ============================================================
# Parameters
# ============================================================

dt = 0.25
tau = 65
n_steps = 5000
m = 3
observed_neuron = 0

# Different gains
g_values = [1.05, 1.10, 1.15, 1.20, 1.25, 1.30]

# ============================================================
# Activation function
# ============================================================

def phi(x):
    return np.tanh(x)

# ============================================================
# Delay embedding
# ============================================================

def delay_embedding(signal, tau, m=3):

    M = len(signal) - (m - 1) * tau

    Y = np.zeros((M, m))

    for k in range(m):
        Y[:, k] = signal[k * tau : k * tau + M]

    return Y

# ============================================================
# Plot effect of g
# ============================================================

fig = plt.figure(figsize=(12, 8))

for i, g in enumerate(g_values):

    # --------------------------------------------------------
    # Simulate network
    # --------------------------------------------------------

    X = X0.copy()

    trace = np.zeros(n_steps)

    for t in range(n_steps):

        trace[t] = X[observed_neuron]

        dX = -X + g * (J @ phi(X))

        X += dt * dX

    # --------------------------------------------------------
    # Remove transient
    # --------------------------------------------------------

    trace = trace[2000:]

    # --------------------------------------------------------
    # Reconstruction
    # --------------------------------------------------------

    Xrec = delay_embedding(
        trace,
        tau=tau,
        m=m
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    ax = fig.add_subplot(
        2, 3, i + 1,
        projection='3d'
    )

    ax.plot(
        Xrec[:, 0],
        Xrec[:, 1],
        Xrec[:, 2],
        color='black',
        linewidth=1.5
    )

    # Position and orientation of the parameter label
    label_x = 0.4
    label_y = 0.19
    label_angle = -18
    
    ax.text2D(
    label_x,
    label_y,
    rf'$\mathbf{{g={g:.2f}}}$',
    transform=ax.transAxes,
    fontsize=18,
    fontweight='bold',
    rotation=label_angle,
    rotation_mode='anchor',
    ha='center',
    va='center'
    )

    # Axis labels only for the first subplot
    if i == 0:
        ax.set_xlabel(r'$\mathbf{x(t)}$', fontsize=18, fontweight='bold', labelpad=1)
        ax.set_ylabel(r'$\mathbf{x(t+\tau)}$', fontsize=18, fontweight='bold', labelpad=1)
        ax.set_zlabel(r'$\mathbf{x(t+2\tau)}$', fontsize=18, fontweight='bold', labelpad=1)
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

# ============================================================
# Save PDF
# ============================================================

with PdfPages("Sompolinsky_g_effect.pdf") as pdf:
    pdf.savefig(
        fig,
        bbox_inches='tight',
        pad_inches=0.3
    )

plt.tight_layout()

plt.show()
plt.close(fig)


"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ============================================================
# Load saved network and initial condition
# ============================================================

J = np.load(r"F:\pnas\python codes\J_sompolinsky.npy")
X0 = np.load(r"F:\pnas\python codes\X0_sompolinsky.npy")

# ============================================================
# Fixed parameters
# ============================================================

g = 1.25
dt = 0.2
n_steps = 5000
m = 3
observed_neuron = 0

# Different delays to test
tau_values = [10, 20, 30, 40, 50, 60]

# ============================================================
# Activation function
# ============================================================

def phi(x):
    return np.tanh(x)

# ============================================================
# Simulate network
# ============================================================

X = X0.copy()

trace = np.zeros(n_steps)

for t in range(n_steps):

    trace[t] = X[observed_neuron]

    dX = -X + g*(J @ phi(X))

    X += dt*dX

# Remove transient
trace = trace[2000:]

# ============================================================
# Delay embedding
# ============================================================

def delay_embedding(signal, tau, m=3):

    M = len(signal) - (m-1)*tau

    Y = np.zeros((M, m))

    for k in range(m):
        Y[:,k] = signal[k*tau : k*tau + M]

    return Y
    # Reconstruction

fig = plt.figure(figsize=(12,8))

for i, tau in enumerate(tau_values):

    Xrec = delay_embedding(trace, tau=tau, m=m)

    ax = fig.add_subplot(2,3,i+1, projection='3d')

    # x-z projection:
    # x(t) versus x(t+2tau)

    ax.plot(
        Xrec[:,0],
        Xrec[:,1],
        Xrec[:,2],
        'black',
        linewidth=1.5
    )

    # Position and orientation of the parameter label
    label_x = 0.4
    label_y = 0.19
    label_angle = -18
        
    ax.text2D(
    label_x,
    label_y,
    rf'$\mathbf{{\tau={tau}}}$',
    transform=ax.transAxes,
    fontsize=18,
    fontweight='bold',
    rotation=label_angle,
    rotation_mode='anchor',
    ha='center',
    va='center'
    )
    

    # Axis labels only for the first subplot
    if i == 0:
        ax.set_xlabel(r'$\mathbf{x(t)}$', fontsize=18, fontweight='bold', labelpad=1)
        ax.set_ylabel(r'$\mathbf{x(t+\tau)}$', fontsize=18, fontweight='bold', labelpad=1)
        ax.set_zlabel(r'$\mathbf{x(t+2\tau)}$', fontsize=18, fontweight='bold', labelpad=1)
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

plt.tight_layout()
# ============================================================
# Save PDF
# ============================================================

with PdfPages("Sompolinsky_tau_effect.pdf") as pdf:
    pdf.savefig(fig, bbox_inches='tight')

plt.show()
plt.close(fig)
"""