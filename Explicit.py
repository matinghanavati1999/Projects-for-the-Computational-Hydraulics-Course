# Explicit
# Matin Ghanavati
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider

T = 1.0  
dt = 0.005  
x = 1.0  
y = 1.0  
dx = 0.05  
dy = 0.04  
kx = 0.01  
ky = 0.02  

# Stability condition
Alpha = kx * dt / dx**2
Beta = ky * dt / dy**2

if Alpha + Beta > 0.5:
    raise ValueError("Stability condition not satisfied. Reduce dt or increase dx/dy.")

# Grid setup
Nx = int(x / dx) + 1
Ny = int(y / dy) + 1
Nt = int(T / dt) + 1

u = np.zeros((Ny, Nx, Nt))

# Initial condition: A pulse at the center of the domain
u[Ny // 2, Nx // 2, 0] = 1.0

# Explicit Method
for k in range(1, Nt):
    for i in range(1, Ny-1):
        for j in range(1, Nx-1):
            u[i, j, k] = (
                Alpha * (u[i, j-1, k-1] + u[i, j+1, k-1]) +  
                Beta * (u[i-1, j, k-1] + u[i+1, j, k-1]) + 
                (1 - 2 * Alpha - 2 * Beta) * u[i, j, k-1]    
            )

    # Boundary conditions
    u[0, :, k] = 0.0  
    u[-1, :, k] = 0.0 
    u[:, 0, k] = 0.0  
    u[:, -1, k] = 0.0  

#Animation of the pollutant dispersion
x_grid = np.linspace(0, x, Nx)
y_grid = np.linspace(0, y, Ny)
X, Y = np.meshgrid(x_grid, y_grid)

fig, ax = plt.subplots(figsize=(8, 6))
contour = ax.contourf(X, Y, u[:, :, 0], levels=50, cmap='viridis')
cbar = fig.colorbar(contour)
cbar.set_label('Pollutant Concentration')
ax.set_title('Pollutant Dispersion Over Time')
ax.set_xlabel('X')
ax.set_ylabel('Y')

def update(frame):
    """Update function for each frame in the animation."""
    ax.clear()
    contour = ax.contourf(X, Y, u[:, :, frame], levels=50, cmap='viridis')
    ax.set_title(f'Pollutant Dispersion at Time Step {frame}')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    return contour

anim = FuncAnimation(fig, update, frames=Nt, interval=50, repeat=True)
plt.show()

#3D surface plot for a specific time step
time_step = 200  
fig_3d = plt.figure(figsize=(10, 8))
ax_3d = fig_3d.add_subplot(111, projection='3d')

#surface plot
surf = ax_3d.plot_surface(X, Y, u[:, :, time_step], cmap='viridis', edgecolor='none')
fig_3d.colorbar(surf, label='Pollutant Concentration')

ax_3d.set_title(f'3D Surface Plot of Pollutant Dispersion at Time Step {time_step}')
ax_3d.set_xlabel('X (m)')
ax_3d.set_ylabel('Y (m)')
ax_3d.set_zlabel('Concentration')
plt.show()

# 2D Visualization with Slider for time steps
fig, ax = plt.subplots(figsize=(8, 6))
plt.subplots_adjust(left=0.1, bottom=0.25)

# 2D contour plot 
contour = ax.contourf(X, Y, u[:, :, 0], levels=50, cmap='viridis')
cbar = fig.colorbar(contour)
cbar.set_label('Pollutant Concentration')
ax.set_title('Pollutant Dispersion Over Time (2D View)')
ax.set_xlabel('X')
ax.set_ylabel('Y')

# Add a slider for time steps
ax_time = plt.axes([0.2, 0.1, 0.65, 0.03])  
time_slider = Slider(ax_time, 'Time Step', 0, Nt-1, valinit=0, valstep=1)

def update_2d(val):
    """Update 2D plot based on slider value."""
    t = int(time_slider.val)
    ax.clear()
    contour = ax.contourf(X, Y, u[:, :, t], levels=50, cmap='viridis')
    ax.set_title(f'Pollutant Dispersion at Time Step {t}')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    plt.draw()

time_slider.on_changed(update_2d)

# 3D Visualization toggle with key press
def plot_3d(time_step):
    """Plot 3D surface plot for a specific time step."""
    fig_3d = plt.figure(figsize=(10, 8))
    ax_3d = fig_3d.add_subplot(111, projection='3d')
    surf = ax_3d.plot_surface(X, Y, u[:, :, time_step], cmap='viridis', edgecolor='none')
    fig_3d.colorbar(surf, label='Pollutant Concentration')
    ax_3d.set_title(f'3D Pollutant Dispersion at Time Step {time_step}')
    ax_3d.set_xlabel('X')
    ax_3d.set_ylabel('Y')
    ax_3d.set_zlabel('Concentration')
    plt.show()

def on_key(event):
    if event.key == '3':
        t = int(time_slider.val)
        plot_3d(t)

fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()