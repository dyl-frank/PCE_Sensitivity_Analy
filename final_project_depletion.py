import chaospy
import openmc
import openmc.deplete
import numpy as np
import matplotlib.pyplot as plt

# Depletion still not functional. Through testing I'm still unsure what the exact problem is, but I think the integrator writes out data for all nuclides, including those that are not important or needed (like H4) 

# Defines parameter distributions then generates quadrature points.
# Called as 2 for 81 points for OpenMC; if needed order 3 for 256 points can be used but will take a while.
def generate_quadrature_inputs(order):

    # Nominal critical radius set to 5.03- not exact but close enough.
    # Assumed uniform for all distibutions.
    pu240_frac = chaospy.Uniform(0.04, 0.10)
    age_years = chaospy.Uniform(0.0, 50.0)
    density = chaospy.Uniform(19.3, 20.3)
    radius_scale = chaospy.Uniform(4.7785, 5.2815)

    # chaospy.J builds a product measure (independent inputs).
    dist = chaospy.J(pu240_frac, age_years, density, radius_scale)

    # Set order & distribution, "G" uses Gauss-Legendre.
    # Gives coordinates [:, j] for point j & weights[j] gives that point's weight (for expectations and PCE coefficients).
    nodes, weights = chaospy.generate_quadrature(order, dist, rule="G")

    # Changes data to more a more understandable format.
    n_points = nodes.shape[1]
    samples = []
    for j in range(n_points):
        xi1, xi2, xi3, xi4 = nodes[:, j]

        sample = {
            "pu240_frac": float(xi1),
            "age_years": float(xi2),
            "density_g_cm3": float(xi3),
            "radius_cm": float(xi4),
            "weight": float(weights[j]),
            "raw_node": nodes[:, j].copy(),
        }
        samples.append(sample)

    return samples

# OpenMC run model.
def run_openmc_from_sample(sample, chain_file="chain_endfb80_sfr.xml"):

    # Input parameters.
    pu240_frac = float(sample["pu240_frac"])
    age_years = float(sample["age_years"])
    density = float(sample["density_g_cm3"])
    radius_cm = float(sample["radius_cm"])

    # Plutonium of mixed isotopic composition.
    plutonium = openmc.Material(name="Plutonium", material_id=1)
    plutonium.set_density("g/cm3", density)
    plutonium.add_nuclide("Pu239", (1.0 - pu240_frac), "wo")
    plutonium.add_nuclide("Pu240", pu240_frac, "wo")

    # For depletion, volume must be set for depletable materials.
    sphere_volume_cm3 = 4.0 / 3.0 * np.pi * radius_cm**3
    plutonium.volume = sphere_volume_cm3

    # Simple sphere geometry.
    sphere = openmc.Sphere(r=radius_cm, boundary_type="vacuum")
    cell = openmc.Cell(fill=plutonium, region=-sphere)
    universe = openmc.Universe(cells=[cell])
    geometry = openmc.Geometry(universe)

    # Criticality settings.
    settings = openmc.Settings()
    settings.batches = 100
    settings.inactive = 10
    settings.particles = 2000
    settings.run_mode = "eigenvalue"

    # Depletion.
    materials = openmc.Materials([plutonium])
    depletion_model = openmc.Model(geometry, materials, settings)

    # CoupledOperator + PredictorIntegrator.
    operator = openmc.deplete.CoupledOperator(
        depletion_model,
        chain_file=chain_file,
        normalization_mode="fission-q",
        reduce_chain_level=2
    )
    timesteps = [age_years]
    integrator = openmc.deplete.CF4Integrator(
        operator,
        timesteps,
        source_rates=[0.0],
        timestep_units="a",
    )
    integrator.integrate()

    # Read results.
    results = openmc.deplete.Results("depletion_results.h5")
    last_step = results[-1]
    mat_id_key = str(plutonium.id)
    plutonium_decayed = last_step.get_material(mat_id_key)

    # Rebuild geometry using the decayed material.
    sphere = openmc.Sphere(r=radius_cm, boundary_type="vacuum")
    cell = openmc.Cell(fill=plutonium_decayed, region=-sphere)
    universe = openmc.Universe(cells=[cell])
    depleted_geometry = openmc.Geometry(universe)
    depleted_materials = openmc.Materials([plutonium_decayed])
    model = openmc.Model(depleted_geometry, depleted_materials, settings)
    statepoint_path = model.run()

    # Extract data.
    sp = openmc.StatePoint(statepoint_path)
    result = {
        "keff_mean": float(sp.keff.n),
        "keff_std": float(sp.keff.s),
        "weight": float(sample["weight"]),
        "sample": sample,
    }

    return result

# Use functions to generate quadrature points and run OpenMC.
# Remember the order will take much longer if changes to 3.
order = 2
samples = generate_quadrature_inputs(order)
print(f"Generated {len(samples)} quadrature points for order = {order}.")

# Store keff, weights, and their associated inputs for all quadrature points.
keff_values = []
weights = []
input_vectors = []

# Run OpenMC for each quadrature point.
for i, sample in enumerate(samples):
    print(f"\nRunning OpenMC for sample {i+1}/{len(samples)}:")

    result = run_openmc_from_sample(sample)

    keff_values.append({"mean": result["keff_mean"], "std": result["keff_std"],})
    weights.append(result["weight"])
    input_vectors.append(
        [
            sample["pu240_frac"],
            sample["age_years"],
            sample["density_g_cm3"],
            sample["radius_cm"],
        ]
    )

keff_means = np.array([kv["mean"] for kv in keff_values])
weights = np.array(weights)
input_vectors = np.array(input_vectors)

# Quadrature-based mean and variance of keff.
keff_mean_quad = np.sum(weights * keff_means)
keff_var_quad = np.sum(weights * (keff_means - keff_mean_quad) ** 2)
keff_std_quad = np.sqrt(keff_var_quad)

# Show stats in command line to diagnose.
print("\n=== Quadrature-based keff statistics (for this test) ===")
print(f"Weighted mean keff = {keff_mean_quad:.6f}")
print(f"Weighted std dev keff = {keff_std_quad:.6f}")
print(f"Number of OpenMC runs = {len(samples)}")


# Plots to diagnose results.

# 1) keff vs radius
plt.figure()
plt.scatter(input_vectors[:, 3], keff_values)
plt.xlabel("Radius [cm]")
plt.ylabel("k_eff")
plt.title("Quadrature points: k_eff vs radius")
plt.grid(True)
plt.tight_layout()

# 2) keff vs Pu-240 fraction
plt.figure()
plt.scatter(input_vectors[:, 0], keff_values)
plt.xlabel("Pu-240 mass fraction [-]")
plt.ylabel("k_eff")
plt.title("Quadrature points: k_eff vs Pu-240 fraction")
plt.grid(True)
plt.tight_layout()

plt.show()