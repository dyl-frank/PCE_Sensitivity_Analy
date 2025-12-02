import pickle
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  
import matplotlib.pyplot as plt
from scipy.interpolate import griddata

with open("/home/dfrank/Desktop/NUEN-430_final/modeling/data/N.200.Age.54_10Frac.0.07_0.03.Dens17.0_1.0.pkl", 'rb') as f:
    data = pickle.load(f)["results"]

keff, xi1, xi2, xi3 = [], [], [], []
for dp in data:
    keff.append(dp["keff_mean"])
    xi1.append(dp["Pu240_frac_initial"])
    xi2.append(dp["age_years"])
    xi3.append(dp["density"])
    print(dp["density"])

# # Convert lists to arrays
# x = np.array(xi1)
# y = np.array(xi2)
# z = np.array(keff)

# # Create grid for surface
# grid_res = 100
# xi = np.linspace(x.min(), x.max(), grid_res)
# yi = np.linspace(y.min(), y.max(), grid_res)
# XI, YI = np.meshgrid(xi, yi)

# # Interpolate Z values on grid
# ZI = griddata((x, y), z, (XI, YI), method='cubic')

# # Plot
# fig = plt.figure(figsize=(10,7))
# ax = fig.add_subplot(111, projection='3d')

# surf = ax.plot_surface(XI, YI, ZI, cmap="viridis", edgecolor='none')

# ax.set_xlabel("xi1")
# ax.set_ylabel("xi2")
# ax.set_zlabel("keff")
# ax.set_title("3D Surface Plot")

# fig.colorbar(surf, shrink=0.5, aspect=10)
# plt.show()

# plt.plot(xi2, keff, "ro")
# plt.show()
