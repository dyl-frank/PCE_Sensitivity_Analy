"""
OpenMC Criticality Analysis with Latin Hypercube Sampling

This script performs uncertainty quantification for a criticality problem using
OpenMC with Latin Hypercube Sampling (lhs_samples) to sample parameter space.

Problem based on PU-MET-FAST-006 from ICSBEP.
https://github.com/mit-crpg/benchmarks/blob/master/icsbep/pu-met-fast-006/openmc/generate_materials.py
"""

import os
import pickle as pkl

import chaospy
import numpy as np
import openmc


def generate_lhs_samples_samples(n_samples, mu_r_pu_cm, sig_r_pu_cm, mu_r_u_cm, sig_r_u_cm, mu_m_pu_kg, sig_m_pu_kg, mu_m_u_kg, sig_m_u_kg, seed=None):
    """
    Generate Latin Hypercube Samples for uncertainty quantification.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    mu_r_pu_cm, sig_r_pu_cm : float
        Mean and std. dev. of Pu sphere radius (cm).
    mu_r_u_cm, sig_r_u_cm : float
        Mean and std. dev. of U reflector outer radius (cm).
    mu_m_pu_kg, sig_m_pu_kg : float
        Mean and std. dev. of Pu mass (kg).
    mu_m_u_kg, sig_m_u_kg : float
        Mean and std. dev. of U mass (kg).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    list of dict
        List of sample dictionaries containing parameter values
    """
    # Set random seed if provided
    if seed is not None:
        np.random.seed(seed)

    # Define parameter distributions
    r_pu_cm = chaospy.Normal(mu_r_pu_cm, sig_r_pu_cm)
    r_u_cm = chaospy.Normal(mu_r_u_cm, sig_r_u_cm)
    m_pu_kg = chaospy.Normal(mu_m_pu_kg, sig_m_pu_kg)
    m_u_kg = chaospy.Normal(mu_m_u_kg, sig_m_u_kg)
    joint = chaospy.J(r_pu_cm, r_u_cm, m_pu_kg, m_u_kg)

    # Generate lhs samples
    lhs_samples = joint.sample(n_samples, rule="latin_hypercube")

    # Convert to list of dictionaries
    samples = []
    for j in range(n_samples):
        xi1, xi2, xi3, xi4 = lhs_samples[:, j]
        sample = {
                "j": j,
                "r_pu_cm": float(xi1),
                "r_u_cm": float(xi2),
                "m_pu_kg": float(xi3),
                "m_u_kg": float(xi4),
            }
        samples.append(sample)

    return samples


def run_openmc_from_sample(sample):
    """
    Build and run an OpenMC criticality calculation for one lhs_samples sample.

    Parameters
    ----------
    sample : dict
        A single entry from the lhs_samples samples list.

    Returns
    -------
    dict
        Dictionary containing k-eff results and input parameters
    """
    # Extract input parameters
    r_pu_cm = float(sample["r_pu_cm"])
    r_u_cm = float(sample["r_u_cm"])
    m_pu_kg = float(sample["m_pu_kg"])
    m_u_kg = float(sample["m_u_kg"])

    # Volume calculation for each layer
    vol_pu_cm3 = (4.0 / 3.0) * np.pi * r_pu_cm**3
    vol_u_cm3 = (4.0 / 3.0) * np.pi * (r_u_cm**3 - r_pu_cm**3)

    # Converts from mass to density of each volume
    rho_pu_gcm3 = (m_pu_kg * 1000.0) / vol_pu_cm3
    rho_u_gcm3 = (m_u_kg * 1000.0) / vol_u_cm3

    # Create materials from example compositions
    core = openmc.Material(name='Core')
    core.add_nuclide('Pu239', 3.6697e-02)
    core.add_nuclide('Pu240', 1.8700e-03)
    core.add_nuclide('Pu241', 1.1639e-04)
    core.add_element('Ga', 1.4755e-03)

    reflector = openmc.Material(name='Reflector')
    reflector.add_nuclide('U234', 2.6438e-06)
    reflector.add_nuclide('U235', 3.4610e-04)
    reflector.add_nuclide('U238', 4.7721e-02)

    materials = openmc.Materials([core, reflector])


    # Create geometry
    s_pu = openmc.Sphere(r=r_pu_cm)
    s_u = openmc.Sphere(r=r_u_cm, boundary_type="vacuum")
    cell_pu = openmc.Cell(name="Pu sphere", fill=core, region=-s_pu)
    cell_u = openmc.Cell(name="U reflector", fill=reflector, region=+s_pu & -s_u)
    geometry = openmc.Geometry([cell_pu, cell_u])

    # Settings for k-eigenvalue
    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = 100
    settings.inactive = 10
    settings.particles = 200000

    model = openmc.Model(geometry=geometry, materials=materials, settings=settings)

    # Run OpenMC (statepoint file name will depend on batches)
    model.run()

    # Statepoint filename: for default eigenvalue mode, it's statepoint.<batches>.h5
    sp_filename = f"statepoint.{settings.batches}.h5"
    with openmc.StatePoint(sp_filename) as sp:
        keff_mean = sp.keff.nominal_value
        keff_std = sp.keff.std_dev

    result = {
        "keff_mean": float(keff_mean),
        "keff_std": float(keff_std),
        "r_pu_cm": r_pu_cm,
        "r_u_cm": r_u_cm,
        "m_pu_kg": m_pu_kg,
        "m_u_kg": m_u_kg,
        "rho_pu_gcm3": rho_pu_gcm3,
        "rho_u_gcm3": rho_u_gcm3,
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
    filtered = []

    for s in samples:
        r_pu = s["r_pu_cm"]
        r_u = s["r_u_cm"]
        m_pu = s["m_pu_kg"]
        m_u = s["m_u_kg"]

        # Check physical constraints
        if r_pu <= 0 or r_u <= 0:
            continue
        if r_pu >= r_u:
            continue
        if m_pu <= 0 or m_u <= 0:
            continue

        filtered.append(s)

    return filtered


def main():
    """Main execution function."""
    # Radii from input file in ICSBEP benchmark repo.
    mu_r_pu_cm = 4.5332 # cm
    sig_r_pu_cm = mu_r_pu_cm * 0.1 # cm
    mu_r_u_cm = 24.1420 # cm
    sig_r_u_cm = mu_r_u_cm * 0.1 # cm
    mu_m_pu_kg = 7.75   # Estimated mass from envelope calculation (kg)
    sig_m_pu_kg = mu_m_pu_kg * 0.1 # kg
    mu_m_u_kg = 1100.73  # Estimated mass from envelope calculation (kg)
    sig_m_u_kg = mu_m_u_kg * 0.1 # kg
    n_samples = 3

    # Set random seed for reproducibility (set to 42 for N=300 and 52 for N=30)
    random_seed = 42

    # Define output path
    outpath = (
        f"./data/N.{n_samples}.InnerRad.{mu_r_pu_cm}_{sig_r_pu_cm}"
        f"Frac.{mu_r_u_cm}_{sig_r_u_cm}.Dens{mu_m_pu_kg}_{sig_m_pu_kg}.pkl"
    )

    # Ensure output directory exists
    os.makedirs("./data", exist_ok=True)

    # Generate samples
    print(f"Generating {n_samples} lhs_samples samples for PU-MET-FAST-006 (seed={random_seed})...")
    samples = generate_lhs_samples_samples(n_samples, mu_r_pu_cm, sig_r_pu_cm, mu_r_u_cm, sig_r_u_cm, mu_m_pu_kg, sig_m_pu_kg, mu_m_u_kg, sig_m_u_kg, seed=random_seed)

    # Filter samples
    filtered_samples = filter_samples(samples)
    print(f"Filtered to {len(filtered_samples)} physically valid samples.\n")

    # Load previous checkpoint if it exists
    if os.path.exists(outpath):
        try:
            print(f"Loading checkpoint from {outpath}")
            with open(outpath, "rb") as f:
                data = pkl.load(f)
            print(
                f"Resuming from sample {data['last_run'] + 1}/"
                f"{len(filtered_samples)}"
            )
            print(f"Previously completed: {len(data['results'])} samples\n")
        except (EOFError, pkl.UnpicklingError) as e:
            print(f"WARNING: Checkpoint file corrupted ({e})")
            # Create backup of corrupted file
            backup_path = outpath + ".corrupted"
            os.rename(outpath, backup_path)
            print(f"Moved corrupted file to {backup_path}")
            print("Starting fresh...\n")
            data = {"last_run": -1, "results": []}
    else:
        print("No checkpoint found, starting fresh...\n")
        data = {"last_run": -1, "results": []}

    # Run simulations starting from last completed sample
    for idx in range(data["last_run"] + 1, len(filtered_samples)):
        sample = filtered_samples[idx]

        print(f"Processing sample {idx + 1}/{len(filtered_samples)}")
        print(f"  r_pu_cm = {sample['r_pu_cm']:.5f}")
        print(f"  r_u_cm = {sample['r_u_cm']:.5f}")
        print(f"  m_pu_kg = {sample['m_pu_kg']:.5f}")
        print(f"  m_u_kg = {sample['m_u_kg']:.5f}")

        try:
            result = run_openmc_from_sample(sample)
            data["results"].append(result)
            data["last_run"] = idx
            print(f"  keff = {result['keff_mean']:.5f} +/- {result['keff_std']:.5f}")
            print("  Success\n")
        except Exception as e:
            print(f"ERROR in sample {idx} : {e}\n")
            import traceback
            traceback.print_exc()
            # Save checkpoint even on failure
            data["last_run"] = idx
            print("Saving checkpoint after error...")
            tmp = outpath + ".tmp"
            with open(tmp, "wb") as f:
                pkl.dump(data, f)
            os.replace(tmp, outpath)
            continue

        # Save after each successful run
        tmp = outpath + ".tmp"
        print(f"Saving checkpoint ({len(data['results'])} results so far)")
        with open(tmp, "wb") as f:
            pkl.dump(data, f)
        # Atomic rename (prevents corruption if interrupted)
        os.replace(tmp, outpath)

    # Final summary
    print("\n" + "=" * 60)
    print("All samples complete!")
    print(f"Successfully processed: {len(data['results'])}/")
    print(f"{len(filtered_samples)} samples")
    print(f"Results saved to: {outpath}")
    print("=" * 60)


if __name__ == "__main__":
    main()