# Implicit 
# Matin Ghanavati
import numpy as np
import matplotlib.pyplot as plt

# Parameters
beta = 0.25
dt = 0.01
dy = 0.2
Y = 1
T = 0.1

# Grid setup
ny = int(Y / dy) + 1
nt = int(T / dt) + 1

# Initialize arrays
u = np.zeros((ny, nt))
u[0, :] = np.arange(11)  # Equivalent to MATLAB's `0:1:10`
c = np.zeros((ny, ny))

# Boundary conditions for the matrix c
c[0, 0] = 1
c[-1, -1] = 1

j = 0  # Start index for Python (adjust for 0-based indexing)

# Fill in the tridiagonal matrix
for i in range(1, ny - 1):
    c[i, j] = beta
    c[i, j + 1] = -(1 + 2 * beta)
    c[i, j + 2] = beta
    j += 1

# Time stepping
for t in range(1, nt):
    rhs = np.zeros(ny)
    rhs[0] = u[0, t]
    for i in range(1, ny):
        rhs[i] = -u[i, t - 1]
    
    # Solve the linear system c * u[:, t] = rhs
    u[:, t] = np.linalg.solve(c, rhs)

# Plot the results
for i in range(ny):
    plt.plot(range(nt), u[i, :], label=f'Row {i+1}')

plt.xlabel('Time Steps (t)')
plt.ylabel('Values')
plt.title('Plot of u over time')
plt.legend()
plt.show()
u = np.round(u,2)
print(u)