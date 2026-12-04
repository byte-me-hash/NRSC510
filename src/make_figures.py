'''
run every analysis script without opening windows and save its figures
these are the files in figures/ on Dataverse; the analysis scripts themselves are not changed

usage (from src/):
    uv run python make_figures.py              # writes to figures/ next to NRSC510/
    uv run python make_figures.py <out_dir>    # or anywhere else

the default follows the Dataverse layout, where figures/ sits beside NRSC510/ and flightlab/
(this overwrites a downloaded figures/; pass <out_dir> to keep it for comparison)

outputs
    <script>_<content>.png                 every figure, 150 dpi, default view
    pca_2_trial_overlaid_<layer>.png       the two rotated "Trial overlaid" views, 300 dpi
    pca_2_trial_overlaid_<layer>.pickle    the same two views as interactive Matplotlib figures
'''
import pickle      # save Python objects (here: whole figures) to a file
import re          # text search-and-replace, used to flip the show_* switches in pca_2.py
import runpy       # run another .py file from inside this one
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no windows: figures are drawn in memory and saved, never shown
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

warnings.filterwarnings("ignore", message=".*non-interactive.*")  # pca_test.py calls plt.show()

# output folder: first command-line argument, or figures/ next to the repository
src = Path(__file__).resolve().parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else src.parent.parent / "figures"
out.mkdir(parents=True, exist_ok=True)

# figures each script creates, in the order it creates them; None = not saved
# (pca_2.py's default "Trial overlaid" figure is replaced by the two views below)
FIGURES = {
    "pca_avg.py":  ["pca_avg_trajectory_and_variance"],
    "pca_2.py":    [None, "pca_2_cumulative_variance"],
    "PCA.py":      ["PCA_pc3_loadings_across_flights", "PCA_principal_angles", "PCA_flight0_loadings"],
    "pca_test.py": ["pca_test_trajectory", "pca_test_cumulative_variance"],
    "flight.py":   ["flight_z_histogram"],
}

# run each analysis script in turn and save every figure it makes
for script, names in FIGURES.items():
    plt.close("all")                    # start each script with no open figures
    runpy.run_path(str(src / script))   # run it as if from the command line
    nums = plt.get_fignums()            # the figures it created, in creation order
    # stop with a clear message if a script made a different number of figures than expected
    assert len(nums) == len(names), f"{script} made {len(nums)} figures, expected {len(names)}"
    for num, name in zip(nums, names):
        if name:
            # bbox_inches="tight" trims the empty margin around the figure
            plt.figure(num).savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
            print("saved", name + ".png")

# the two "Trial overlaid" views: pca_2.py with one layer switched off,
# viewed from the camera angles chosen by hand in the interactive window
# for each view: which layers to show and the camera angle (degrees): elevation, azimuth, roll
VIEWS = {
    "trajectories": dict(switches={"show_trajectory": True, "show_endpoints": False},
                         view=dict(elev=5.1, azim=-1.7, roll=-18.3)),
    "endpoints":    dict(switches={"show_trajectory": False, "show_endpoints": True},
                         view=dict(elev=-19.8, azim=-76.5, roll=86.1)),
}

code = (src / "pca_2.py").read_text()  # the source code of pca_2.py, as text
for layer, v in VIEWS.items():
    # set the switches by rewriting their lines in a copy of the source; pca_2.py is untouched
    variant = code
    for switch, value in v["switches"].items():
        # e.g. replace the line "show_endpoints  = True" with "show_endpoints = False"
        variant, n = re.subn(rf"^{switch}\s*=\s*\w+", f"{switch} = {value}", variant, flags=re.M)
        assert n == 1, f"could not find the {switch} line in pca_2.py"

    # run the modified copy; g collects its variables so we can reach the figure afterwards
    plt.close("all")
    g = {"__name__": "__main__", "__file__": str(src / "pca_2.py")}
    exec(compile(variant, str(src / "pca_2.py"), "exec"), g)
    fig, ax = g["fig"], g["ax"]
    ax.view_init(**v["view"])  # camera angle in degrees
    if layer == "endpoints":
        ax.zaxis.set_major_locator(MultipleLocator(0.1))  # avoid crowded PC3 tick labels
        ax.legend(loc="lower right")                       # keep the PC2 label visible

    fig.savefig(out / f"pca_2_trial_overlaid_{layer}.png", dpi=300, bbox_inches="tight")
    # the pickle stores the whole figure, so it can be reopened and rotated later (README section 8)
    with open(out / f"pca_2_trial_overlaid_{layer}.pickle", "wb") as f:
        pickle.dump(fig, f)
    print(f"saved pca_2_trial_overlaid_{layer}.png and .pickle")

print(f"all figures in {out}")
