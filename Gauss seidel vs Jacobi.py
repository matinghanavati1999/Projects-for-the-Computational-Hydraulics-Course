# Matin Ghanavati 40261804
import numpy as np
import time
import matplotlib.pyplot as plt

n = 100
A = np.random.randint(1, 20, (n, n)).astype(float)
for i in range(n): # To create a Diagonally dominant matrix
        A[i, i] = np.sum(np.abs(A[i])) + 1
print(A)
b = np.random.randint(1, 20, (n, 1)).astype(float)
print(b)
x = np.zeros(n)

tol = 0.0001

start_time_gauss = time.time() 
iteration_gauss = 1  
errors_gauss = []  

# Gauss-Seidel Method
while True:
    x_old = x.copy()
    
    for i in range(n):
        sum1 = 0
        for j in range(i):
            sum1 += A[i][j] * x[j]
        
        sum2 = 0
        for j in range(i+1, n):
            sum2 += A[i][j] * x_old[j]
        
        x[i] = (b[i] - sum1 - sum2) / A[i][i]
    
    error = max(abs(x - x_old) )
    
    errors_gauss.append(error)  
    iteration_gauss += 1  
    
    if error < tol:
        break

end_time_gauss = time.time()
elapsed_time_gauss = end_time_gauss - start_time_gauss  
print('gauss seidel answer', x)

x = np.zeros(n)

start_time_jacobi = time.time() 
iteration_jacobi = 1  
errors_jacobi = []  

# Jacobi Method 
while True:
    x_old = x.copy()
    
    for i in range(n):
        sum1 = 0
        for j in range(i):
            sum1 += A[i][j] * x_old[j]
        
        sum2 = 0
        for j in range(i+1, n):
            sum2 += A[i][j] * x_old[j]
        
        x[i] = (b[i] - sum1 - sum2) / A[i][i]
    
    error = max(abs(x - x_old) )
    errors_jacobi.append(error)  
    iteration_jacobi += 1  
    
    if error < tol:
        break
print('jacobi answer ' , x)
end_time_jacobi = time.time()
elapsed_time_jacobi = end_time_jacobi - start_time_jacobi  

print(f"Jacobi runtime: {elapsed_time_jacobi:.6f} seconds, iterations: {iteration_jacobi}")
print(f"Gauss-Seidel runtime: {elapsed_time_gauss:.6f} seconds, iterations: {iteration_gauss}")

# Plot error comparison between Gauss-Seidel and Jacobi methods
plt.plot(errors_gauss, label='Gauss-Seidel')
plt.plot(errors_jacobi, label='Jacobi')
plt.xlabel('Iteration')
plt.ylabel('Error')
plt.title('Error Comparison: Gauss-Seidel vs Jacobi')
plt.legend()
plt.grid(True)
plt.show()