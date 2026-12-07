import numpy as np
import matplotlib.pyplot as plt

x1 = np.linspace(-2, 2, 25)
x2 = np.linspace(-2, 2, 25)
X1, X2 = np.meshgrid(x1, x2)
Y = np.cos(X1) * X2**3

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X1, X2, Y, cmap='viridis', edgecolor='none')
ax.set_title('Lab 02, variant 7: y = cos(x1) * x2^3')
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
plt.show()
