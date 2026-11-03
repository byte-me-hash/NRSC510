'''
dealing with opticktrack dat
right now just position data
'''
import matplotlib.pyplot as plt

from setup import *

## histogram for z position
ax = plt.subplot()
ax.hist(z, bins=500)

plt.show()
