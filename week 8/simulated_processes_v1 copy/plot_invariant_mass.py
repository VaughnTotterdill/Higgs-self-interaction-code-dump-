
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. File names
# ==========================================

files = {
    "HH signal": "HH-rw.csv",
    "Top background": "top.csv",
    "Single Higgs background": "higgs.csv"
}


# ==========================================
# 2. Calculate invariant mass
# ==========================================

def invariant_mass(jet1, jet2):

    # Approximate each jet as massless: E = |p|
    E1 = np.sqrt(jet1["px"]**2 +
                 jet1["py"]**2 +
                 jet1["pz"]**2)

    E2 = np.sqrt(jet2["px"]**2 +
                 jet2["py"]**2 +
                 jet2["pz"]**2)

    # Add energies
    E_total = E1 + E2

    # Add momentum components
    px_total = jet1["px"] + jet2["px"]
    py_total = jet1["py"] + jet2["py"]
    pz_total = jet1["pz"] + jet2["pz"]

    # Invariant mass squared
    mass_squared = (
        E_total**2
        - px_total**2
        - py_total**2
        - pz_total**2
    )

    return np.sqrt(np.maximum(mass_squared, 0))


# ==========================================
# 3. Select jet pairs
# ==========================================

def select_pairs(df, tag_column):

    # Keep only jets with the requested tag
    tagged = df[df[tag_column] == 1].copy()

    # Transverse momentum
    tagged["pt"] = np.sqrt(
        tagged["px"]**2 + tagged["py"]**2
    )

    # Sort by event number, then highest pt
    tagged = tagged.sort_values(
        ["eventnumber", "pt"],
        ascending=[True, False]
    )

    # Keep only events containing at least 2 tagged jets
    counts = tagged.groupby("eventnumber").size()
    valid_events = counts[counts >= 2].index

    tagged = tagged[
        tagged["eventnumber"].isin(valid_events)
    ]

    # Select two highest-pt jets in each event
    pairs = tagged.groupby("eventnumber").head(2)

    # First jet and second jet
    jet1 = pairs.groupby("eventnumber").nth(0)
    jet2 = pairs.groupby("eventnumber").nth(1)

    # Align by event number
    jet1 = jet1.set_index("eventnumber")
    jet2 = jet2.set_index("eventnumber")

    masses = invariant_mass(jet1, jet2)

    return masses


# ==========================================
# 4. Process each dataset
# ==========================================

results = {}

for name, filename in files.items():

    print(f"\nProcessing {name}...")

    df = pd.read_csv(filename)

    # Number of collision events, not rows
    total_events = df["eventnumber"].nunique()

    # Events with at least two b-tagged jets
    b_counts = df.groupby("eventnumber")["btagged"].sum()

    # Events with at least two tau-tagged jets
    tau_counts = df.groupby("eventnumber")["tautagged"].sum()

    # Require BOTH conditions
    valid_events = b_counts.index[
        (b_counts >= 2) & (tau_counts >= 2)
    ]

    selected = df[
        df["eventnumber"].isin(valid_events)
    ].copy()

    # Calculate masses
    b_masses = select_pairs(selected, "btagged")
    tau_masses = select_pairs(selected, "tautagged")

    # One weight per event, not one per jet
    event_weights = selected.groupby(
        "eventnumber"
    )["weight_nom"].first()

    # Ensure all results refer to the same events
    common_events = (
        b_masses.index
        .intersection(tau_masses.index)
        .intersection(event_weights.index)
    )

    results[name] = {
        "b_mass": b_masses.loc[common_events].to_numpy(),
        "tau_mass": tau_masses.loc[common_events].to_numpy(),
        "weights": event_weights.loc[common_events].to_numpy()
    }

    print(f"Total events: {total_events}")
    print(f"Selected events: {len(common_events)}")

    if total_events > 0:
        efficiency = 100 * len(common_events) / total_events
        print(f"Selection efficiency: {efficiency:.3f}%")

    print(
        "Sum of selected event weights:",
        results[name]["weights"].sum()
    )


# ==========================================
# 5. Plot invariant mass distributions
# ==========================================

colors = {
    "HH signal": "red",
    "Top background": "blue",
    "Single Higgs background": "green"
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bins = np.linspace(0, 400, 81)

for name, data in results.items():

    # Normalize each process to unit area so
    # we can compare distribution shapes.
    weights = data["weights"]

    for ax, mass, title in [
        (axes[0], data["b_mass"], "b-tagged jets"),
        (axes[1], data["tau_mass"], "tau-tagged jets")
    ]:

        # Normalize within the plotted mass range
        in_range = (mass >= bins[0]) & (mass <= bins[-1])
        total_weight = weights[in_range].sum()

        if total_weight <= 0:
            continue

        normalized_weights = weights / total_weight

        ax.hist(
            mass,
            bins=bins,
            weights=normalized_weights,
            histtype="step",
            linewidth=2,
            label=name,
            color=colors[name]
        )

for ax, title in zip(
    axes,
    ["b-tagged jet pair", "tau-tagged jet pair"]
):

    ax.axvline(
        125,
        color="black",
        linestyle="--",
        alpha=0.6,
        label="Higgs mass (125 GeV)"
    )

    ax.set_title(f"Invariant mass: {title}")
    ax.set_xlabel("Invariant mass (GeV)")
    ax.set_ylabel("Fraction of weighted events / bin")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("invariant_mass_comparison.png", dpi=300)
plt.show()
