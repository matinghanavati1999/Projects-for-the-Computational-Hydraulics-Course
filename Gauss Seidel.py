# Gauss Seidel method
# Matin Ghanavati
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Define parameters
Lx = 1000
Ly = 1000
dx = 10
dy = 10

nx = int(Lx/dx) + 1
ny = int(Ly/dy) + 1

h = 30 * np.ones((nx, ny))

# Boundary conditions
h_U = 40  # Top boundary
h_D = 30  # Bottom boundary

h[0, :] = h_U
h[-1, :] = h_D

# Iterative solver
tolerance = 1
while tolerance > 0.01:
    h_old = h.copy()
    for i in range(1, nx-1):
        h[i, 0] = (4 * h[i, 1] - h[i, 2] - 2 ) / 3  # Neumann BC: dh/dx = 0.1
        h[i, -1] = (4 * h[i, -2] - h[i, -3] + 4) / 3  # Neumann BC: dh/dx = 0.2
        for j in range(1, ny-1):
            h[i, j] = (h[i-1, j] + h[i+1, j] + h[i, j-1] + h[i, j+1]) / 4
    
    tolerance = np.max(abs(h_old - h))

# Plotting results
x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)
X, Y = np.meshgrid(x, y)

# 3D surface plot
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, h.T, cmap='viridis', edgecolor='k')
ax.set_title('3D Surface Plot of Hydraulic Head')
ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Head (h)')
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
plt.show()

# 2D contour plot
plt.figure(figsize=(8, 6))
contour = plt.contourf(X, Y, h.T, levels=50, cmap='viridis')
plt.colorbar(contour, label='Head (h)')
plt.title('2D Contour Plot of Hydraulic Head')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.show()

# Line plot along the centerline
plt.figure(figsize=(8, 6))
centerline = h[:, ny // 2]  # Midpoint along Y
plt.plot(x, centerline, label='Centerline Hydraulic Head')
plt.title('Hydraulic Head Along Centerline (Y = Ly/2)')
plt.xlabel('X (m)')
plt.ylabel('Head (h)')
plt.grid()
plt.legend()
plt.show()
