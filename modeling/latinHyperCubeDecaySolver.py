"""
OpenMC Depletion Analysis with Latin Hypercube Sampling

This script performs uncertainty quantification for plutonium aging using
OpenMC with Latin Hypercube Sampling (LHS) to sample parameter space.

Workflow:
1. Decay plutonium (radioactive decay only, no burnup)
2. Measure k-eff of aged material

Simple approach: Use openmc.deplete with minimal transport for decay tracking
"""

import os
import pickle as pkl

import chaospy
import matplotlib.pyplot as plt
import numpy as np
import openmc
import openmc.deplete


def generate_lhs_samples(n_samples, mu_age, sigma_age, mu_conc, sigma_conc, mu_den, sigma_den):
    """
    Generate Latin Hypercube Samples for uncertainty quantification.
    
    Parameters
    ----------
    n_samples : int
        Number of samples to generate
    mu_age : float
        Mean age in years
    sigma_age : float
        Standard deviation of age in years
    mu_conc : float
        Mean Pu-240 fraction
    sigma_conc : float
        Standard deviation of Pu-240 fraction
    
    Returns
    -------
    list of dict
        List of sample dictionaries containing parameter values
    """
    # Define parameter distributions
    pu240_frac = chaospy.Normal(mu_conc, sigma_conc)
    age_years = chaospy.Normal(mu_age, sigma_age)
    density_gcm3  = chaospy.Normal(mu_den, sigma_den)
    joint_dist = chaospy.J(pu240_frac, age_years, density_gcm3)
    
    # Generate LHS samples
    lhs_samples = joint_dist.sample(n_samples, rule='latin_hypercube')
    
    # Convert to list of dictionaries
    samples = []
    for j in range(n_samples):
        xi1, xi2, xi3 = lhs_samples[:, j]
        sample = {
            "j": j,
            "pu240_frac": float(xi1),
            "age_years": float(xi2),
            "density_gcm3": float(xi3),
        }
        samples.append(sample)
    
    return samples


def run_openmc_from_sample(sample, chain_file="chain_endfb80_sfr.xml"):
    """
    Run OpenMC decay + k-eff calculation for a given sample.
    
    Workflow:
    1. Decay material for specified time (minimal neutronics)
    2. Extract aged composition
    3. Measure k-eff of aged material with full neutronics
    
    Parameters
    ----------
    sample : dict
        Dictionary containing 'pu240_frac' and 'age_years' parameters
    chain_file : str, optional
        Path to depletion chain file
    
    Returns
    -------
    dict
        Dictionary containing k-eff results and input parameters
    """
    # Extract input parameters
    pu240_frac = float(sample["pu240_frac"])
    age_years = float(sample["age_years"])
    density = float(sample["density_gcm3"])  # g/cm3
    radius_cm = 4.5  # cm
    
    # Create plutonium material with mixed isotopic composition
    plutonium = openmc.Material(name="Plutonium", material_id=1)
    plutonium.set_density("g/cm3", density)
    plutonium.add_nuclide("Pu239", (1.0 - pu240_frac), "wo")
    plutonium.add_nuclide("Pu240", pu240_frac, "wo")
    plutonium.depletable = True
    
    # Set volume for depletable material
    sphere_volume_cm3 = 4.0 / 3.0 * np.pi * radius_cm**3
    plutonium.volume = sphere_volume_cm3
    
    materials = openmc.Materials([plutonium])
    
    # ===================================================================
    # STEP 1: DECAY (with minimal transport to satisfy OpenMC)
    # ===================================================================
    print(f"  Decaying for {age_years} years...")
    
    # Create geometry
    sphere = openmc.Sphere(r=radius_cm, boundary_type="vacuum")
    cell = openmc.Cell(fill=plutonium, region=-sphere)
    universe = openmc.Universe(cells=[cell])
    geometry = openmc.Geometry(universe)
    
    # Minimal settings for decay step
    decay_settings = openmc.Settings()
    decay_settings.batches = 10
    decay_settings.inactive = 5
    decay_settings.particles = 100
    decay_settings.run_mode = "eigenvalue"
    
    # Create model for decay
    decay_model = openmc.Model(geometry, materials, decay_settings)
    
    # Set up depletion operator
    # Note: Even with power=0, OpenMC will track decay
    operator = openmc.deplete.CoupledOperator(
        decay_model,
        chain_file=chain_file
    )
    
    # Run decay with zero power
    timesteps = [age_years]
    integrator = openmc.deplete.PredictorIntegrator(
        operator,
        timesteps,
        power=0.0,  # Zero power = decay only (no burnup)
        timestep_units='a'  # years
    )
    integrator.integrate()
    
    # ===================================================================
    # STEP 2: MEASURE K-EFF of aged material
    # ===================================================================
    print(f"  Measuring k-eff of aged material...")
    
    # Get the aged material composition from depletion results
    results = openmc.deplete.Results("depletion_results.h5")
    aged_materials = results.export_to_materials(-1)  # -1 = final timestep
    
    # Find the aged plutonium material
    aged_plutonium = aged_materials[0]  # Should be the only material
    
    # Create new geometry with aged material
    sphere_keff = openmc.Sphere(r=radius_cm, boundary_type="vacuum")
    cell_keff = openmc.Cell(fill=aged_plutonium, region=-sphere_keff)
    universe_keff = openmc.Universe(cells=[cell_keff])
    geometry_keff = openmc.Geometry(universe_keff)
    
    # Configure criticality settings for k-eff measurement (full statistics)
    keff_settings = openmc.Settings()
    keff_settings.batches = 100
    keff_settings.inactive = 10
    keff_settings.particles = 200000
    keff_settings.run_mode = "eigenvalue"
    
    # Run k-eff calculation
    keff_model = openmc.Model(geometry_keff, aged_materials, keff_settings)
    keff_model.run()
    
    # Read k-eff results from statepoint
    with openmc.StatePoint("statepoint.100.h5") as sp:
        keff_mean = sp.keff.nominal_value
        keff_std = sp.keff.std_dev
    
    print(f"  k-eff: {keff_mean:.5f} +/- {keff_std:.5f}")
    
    # Get key isotopes from aged material for reporting
    aged_composition = {}
    for nuclide, atoms, atom_type in aged_plutonium.nuclides:
        aged_composition[nuclide] = atoms
    
    # Calculate aged Pu fractions if available
    pu239_aged = aged_composition.get('Pu239', 0.0)
    pu240_aged = aged_composition.get('Pu240', 0.0)
    pu_total = pu239_aged + pu240_aged
    
    # Package results
    result = {
        "keff_mean": float(keff_mean),
        "keff_std": float(keff_std),
        "density": density,
        "Pu239_frac_initial": 1.0 - pu240_frac,
        "Pu240_frac_initial": pu240_frac,
        "age_years": age_years,
        "aged_composition": aged_composition,
        "Pu239_frac_aged": float(pu239_aged / pu_total) if pu_total > 0 else 0.0,
        "Pu240_frac_aged": float(pu240_aged / pu_total) if pu_total > 0 else 0.0,
    }
    
    return result


def filter_samples(samples):
    """
    Filter out physically invalid samples.
    
    Parameters
    ----------
    samples : list of dict
        List of sample dictionaries
    
    Returns
    -------
    list of dict
        Filtered list containing only valid samples
    """
    filtered_samples = []
    
    for s in samples:
        frac = s["pu240_frac"]
        age = s["age_years"]
        
        # Check physical constraints
        if age > 0 and 0 < frac < 1:
            filtered_samples.append(s)
    
    return filtered_samples


def main():
    """Main execution function."""
    # Define parameter distributions
    avg_age = 54  # years
    sig_age = 10  # years
    avg_frac_240 = 0.07  # fraction
    sig_frac_240 = 0.03  # fraction
    avg_dens = 17.0 # g/cm3
    sig_dens = 1.0  # g/cm3
    n_samples = 200
    
    # Define output path
    outpath = (
        f"./data/N.{n_samples}.Age.{avg_age}_{sig_age}"
        f"Frac.{avg_frac_240}_{sig_frac_240}.Dens{avg_dens}_{sig_dens}.pkl"
    )
    
    # Ensure output directory exists
    os.makedirs("./data", exist_ok=True)
    
    # Generate samples
    print(f"Generating {n_samples} LHS samples...")
    samples = generate_lhs_samples(n_samples, avg_age, sig_age, avg_frac_240, sig_frac_240, avg_dens, sig_dens)
    
    # Filter samples
    filtered_samples = filter_samples(samples)
    print(f"Filtered to {len(filtered_samples)} valid samples\n")
    
    # Run OpenMC for each sample
    data = []
    chain_file = "/home/dfrank/openmc/data/depdata/chain_endfb80_pwr.xml"
    
    for idx, sample in enumerate(filtered_samples):
        print(f"Processing sample {idx + 1}/{len(filtered_samples)}")
        print(f"  Pu-240 fraction: {sample['pu240_frac']:.3f}")
        print(f"  Age: {sample['age_years']:.1f} years")
        print(f"  density: {sample['density_gcm3']:.1f} years")
        
        try:
            result = run_openmc_from_sample(sample, chain_file=chain_file)
            data.append(result)
            print(f"Success\n")
        except Exception as e:
            print(f"ERROR: {e}\n")
            import traceback
            traceback.print_exc()
            continue
    
        # periodically save results
        if data:
            print(f"\nSaving {len(data)} results to {outpath}")
            with open(outpath, "wb") as f:
                pkl.dump(data, f)
            print("Analysis complete!")
            print(f"\nSuccessfully processed {len(data)}/{len(filtered_samples)} samples")
        else:
            print("\nNo successful results to save.")

if __name__ == "__main__":
    main()