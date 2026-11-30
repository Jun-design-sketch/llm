import numpy as np

a = np.array([[2, 3]])
b = np.array([[4], [5]])
c = a @ b 
print(c, type(c), c.shape)