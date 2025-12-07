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
from scipy.constants import N_A

def generate_lhs_samples(n_samples, mu_burnTime, sig_burnTime, mu_iodineAf, sig_iodineAf, mu_powerDens, sig_powerDens, seed=None, distribution = "Normal"):
    """
    Generate Latin Hypercube Samples for uncertainty quantification.
    
    Parameters
    ----------
    n_samples : int
        Number of samples to generate
    mu_burnTime : float
        Mean time that fuel is irradiated form (hr)
    sig_burnTime : float
        Standard deviation of time that fuel is irradiated form (hr)
    mu_iodineAf : float
        Mean initial iodine atom fraction
    sigma_iodineAf : float
        Standard deviation of initial iodine atom fraction
    mu_powerDens : float
        Mean power density used for normalization in depletion (W/gHM)
    sigma_power : float
        Standard power density used for normalization in depletion (W/gHM)
    seed : int, optional
        Random seed for reproducibility. If None, uses random seed.
    distribution : string, "Normal"
        Distribution for LHS
    Returns
    -------
    list of dict
        List of sample dictionaries containing parameter values
    """
    # Set random seed if provided
    if seed is not None:
        np.random.seed(seed)
    
    # Define parameter distributions
    if distribution.lower() == "normal":
        burnTime_h     = chaospy.Normal(mu_burnTime, sig_burnTime)
        I135_af        = chaospy.Normal(mu_iodineAf, sig_iodineAf)
        powerDens_WgHM = chaospy.Normal(mu_powerDens, sig_powerDens)
        joint_dist     = chaospy.J(burnTime_h, I135_af, powerDens_WgHM)
    
    # Define parameter distributions
    elif distribution.lower() == "uniform":
        burnTime_h     = chaospy.Uniform(mu_burnTime - sig_burnTime, mu_burnTime + sig_burnTime)
        I135_af        = chaospy.Uniform(mu_iodineAf - sig_iodineAf, mu_iodineAf + sig_iodineAf)
        powerDens_WgHM = chaospy.Uniform(mu_powerDens - sig_powerDens, mu_powerDens + sig_powerDens)
        joint_dist     = chaospy.J(burnTime_h, I135_af, powerDens_WgHM)
    
    # Generate LHS samples
    lhs_samples = joint_dist.sample(n_samples, rule='latin_hypercube')
    
    # Convert to list of dictionaries
    samples = []
    for j in range(n_samples):
        xi1, xi2, xi3 = lhs_samples[:, j]
        sample = {
            "j": j,
            "burnTime_h"   : float(xi1),
            "I135_af"       : float(xi2),
            "powerDens_WgHM": float(xi3),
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
        Dictionary containing 'burnTime_h' and 'I135_wf', 'powerDens_WgHM' parameters
    chain_file : str, optional
        Path to depletion chain file
    
    Returns
    -------
    dict
        Dictionary containing final Xe-135 concentration and other relevant results and input parameters
    """
    # Extract input parameters
    burnTime_h     = float(sample["burnTime_h"])
    I135_af        = float(sample["I135_af"])
    powerDens_WgHM = float(sample["powerDens_WgHM"])
    radius_cm = 4.5  # cm
    
    # ///////
    # MATERIALS
    # ///////
    print("Adding Materials")
    # Create fuel material with initial I-135 weight fraction
    aDen_fuel = 4.794E-02 # per b-cm
    M_fuel = openmc.Material(name="Fuel", material_id=1)
    M_fuel.set_density('atom/b-cm', aDen_fuel)
    M_fuel.add_nuclide("U234", 0.000310*(1-I135_af), "ao") 
    M_fuel.add_nuclide("U235", 0.029967*(1-I135_af), "ao") 
    M_fuel.add_nuclide("U238", 0.969723*(1-I135_af), "ao") 
    M_fuel.add_nuclide("I135", I135_af, "ao")
    M_fuel.depletable = True
    M_fuel.volume = 1.0

    # Create moderator material
    M_moderator = openmc.Material(name="Moderator", material_id=2)
    M_moderator.add_nuclide('H1', 2.0, 'ao')    
    M_moderator.add_nuclide('O16', 1.0, 'ao')   
    M_moderator.add_s_alpha_beta('c_H_in_H2O')
    M_moderator.set_density('g/cm3', 1.0)

    # Create clad material
    M_clad = openmc.Material(name="clad", material_id=3)
    M_clad.add_element('O' , 0.006790, 'ao')
    M_clad.add_element('Cr', 0.001741, 'ao')
    M_clad.add_element('Fe', 0.003242, 'ao')
    M_clad.add_element('Zr', 0.977549, 'ao')
    M_clad.add_element('Sn', 0.010677, 'ao')
    M_clad.set_density('g/cm3', 6.56)


    materials = openmc.Materials([M_fuel, M_moderator, M_clad])
    
    # //////////
    # GEOMETRY
    # //////////
    print("Adding Geometry")
    # Boundary surfaces
    S_box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type='reflective', axis='z')
    # Fuel pin surfaces
    S_pin  = openmc.ZCylinder(r=0.936/2)
    S_clad = openmc.ZCylinder(r=1.092/2)

    # Cells
    C_pin = openmc.Cell(name="spentFuel", fill=M_fuel,
                        region = -S_pin, cell_id=1)
    C_clad = openmc.Cell(name="clad", fill=M_clad,
                        region = +S_pin & -S_clad & -S_box, cell_id=3)
    C_mod = openmc.Cell(name="moderator", fill=M_moderator,
                        region = +S_clad & -S_box, cell_id=2)
    # Build geometry
    geometry = openmc.Geometry([C_pin, C_clad, C_mod])

    # ///////
    # SETTINGS
    # ///////
    print("Generating Settings")
    settings = openmc.Settings()
    settings.batches = 100
    settings.inactive = 10
    settings.particles = 1000

    # Create an initial uniform spatial source distribution over fissionable zones
    bounds = [-0.62992, -0.62992, -1, 0.62992, 0.62992, 1]
    uniform_dist = openmc.stats.Box(bounds[:3], bounds[3:], only_fissionable=True)
    settings.source = openmc.source.IndependentSource(space=uniform_dist)
    
    # ///////////
    # DEPLETION
    # ///////////
    print("Creating Depletion settings")
    model = openmc.Model(geometry, materials, settings)
    depChain = openmc.deplete.Chain.from_xml(chain_file)
    depOperator = openmc.deplete.CoupledOperator(model, depChain)
    timeSteps = [burnTime_h]

    depIntegrator = openmc.deplete.PredictorIntegrator(depOperator, timeSteps, power_density=powerDens_WgHM, timestep_units = 'h')
    depIntegrator.integrate()

    # ///////////
    # EXTRACT RESULTS
    # ///////////
    print("Extracting Results")


    # Get the aged material composition from depletion results
    depResults = openmc.deplete.Results("./depletion_results.h5")
    Xe135_af_final = depResults.get_atoms("1", "Xe135", "atom/b-cm",)[1][-1]/aDen_fuel
    I135_af_final  = depResults.get_atoms("1", "I135", "atom/b-cm")[1][-1]/aDen_fuel

    # Package results
    result = {
        "Xe135_af_final": Xe135_af_final,
        "I135_af_final": I135_af_final,
        "burnTime_h": burnTime_h,
        "I135_af_initial": I135_af,
        "powerDens_WgHM": powerDens_WgHM,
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
        conc = s["I135_af"]
        powerDens = s["powerDens_WgHM"]
        
        # Check physical constraints
        if conc > 0 and conc < 1 and powerDens > 0:
            filtered_samples.append(s)
    
    return filtered_samples


def main():
    """Main execution function."""
    # Define parameter distributions for Xenon-135 transient
    mu_burnTime     = 10.0   # hours
    sig_burnTime    = 4.0    # hours
    mu_iodineAf     = 5e-7   # atom fraction
    sigma_iodineAf  = 2e-7   # atom fraction
    mu_powerDens    = 30.0   # W/g-HM
    sigma_powerDens = 20.0   # W/g-HM
    n_samples       = 20
    distribution    = "uniform"
    seed            = 42
    
    # """Main execution function."""
    # # Define parameter distributions for Xenon-135 transient
    # mu_burnTime     = 10.0   # hours
    # sig_burnTime    = 3.0    # hours
    # mu_iodineAf     = 5e-7   # atom fraction
    # sigma_iodineAf  = 1e-7   # atom fraction
    # mu_powerDens    = 40.0   # W/g-HM
    # sigma_powerDens = 15.0   # W/g-HM
    # n_samples       = 200
    # seed            = 42
    
    # Set random seed for reproducibility (set to None for random behavior)
    random_seed = seed
    
    # Define output path
    outpath = (
        f"./data/{distribution}.{n_samples}_time{mu_burnTime:.1f}_{sig_burnTime:.1f}"
        f"_I135_{mu_iodineAf:.1e}_{sigma_iodineAf:.1e}"
        f"_power{mu_powerDens:.1f}_{sigma_powerDens:.1f}.pkl"
    )
    
    # Ensure output directory exists
    os.makedirs("./data", exist_ok=True)
    
    # Generate samples
    print(f"Generating {n_samples} LHS samples for Xenon-135 transient (seed={random_seed})...")
    samples = generate_lhs_samples(
        n_samples, mu_burnTime, sig_burnTime, mu_iodineAf, sigma_iodineAf, 
        mu_powerDens, sigma_powerDens, seed=random_seed
    )
    
    # Filter samples
    filtered_samples = filter_samples(samples)
    print(f"Filtered to {len(filtered_samples)} valid samples\n")
    
    # Run OpenMC for each sample
    chain_file = "/home/dfrank/openmc/data/depdata/chain_endfb80_pwr.xml"

    # Load previous checkpoint if it exists
    if os.path.exists(outpath):
        try:
            print(f"Loading checkpoint from {outpath}")
            with open(outpath, "rb") as f:
                data = pkl.load(f)
            print(f"Resuming from sample {data['last_run'] + 1}/{len(filtered_samples)}")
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
        print(f"  Burn time: {sample['burnTime_h']:.2f} hours")
        print(f"  I-135 atom fraction: {sample['I135_af']:.3e}")
        print(f"  Power density: {sample['powerDens_WgHM']:.2f} W/g-HM")

        try:
            result = run_openmc_from_sample(sample, chain_file=chain_file)

            data["results"].append(result)
            data["last_run"] = idx
            print(f"  Xe-135 final: {result['Xe135_af_final']:.3e}")
            print(f"  Success\n")
        except Exception as e:
            print(f"ERROR: {e}\n")
            import traceback
            traceback.print_exc()
            # Save checkpoint even on failure
            data["last_run"] = idx
            print(f"Saving checkpoint after error...")
            temp_path = outpath + ".tmp"
            with open(temp_path, "wb") as f:
                pkl.dump(data, f)
            os.replace(temp_path, outpath)
            continue
    
        # Periodically save results after each successful run
        # Use atomic write to prevent corruption
        temp_path = outpath + ".tmp"
        print(f"Saving checkpoint ({len(data['results'])} results so far)")
        with open(temp_path, "wb") as f:
            pkl.dump(data, f)
        # Atomic rename (prevents corruption if interrupted)
        os.replace(temp_path, outpath)
    
    # Final summary
    print(f"\n{'='*60}")
    print(f"All samples complete!")
    print(f"Successfully processed: {len(data['results'])}/{len(filtered_samples)} samples")
    print(f"Results saved to: {outpath}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()