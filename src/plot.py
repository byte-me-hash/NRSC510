'''
some generic plotting functions

    plot_raster_ks     spike raster (one row per unit), optionally with TTL event lines
    plot_spike_matrix  units x time matrix as an image
    plot_3D_pca        3-D trajectory through the first three PCs
    plot_cumsum        cumulative explained variance
the analysis scripts draw their own figures; these helpers are for quick looks
'''
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("ggplot")  # every script imports this module (via setup.py), so all figures use this style

def plot_raster_ks(
    spike_times,
    spike_clusters,
    ttl_times=None,
    clusters=None,
    tlim=None,
    ttl_kwargs=None,
    s=10,
):
    """
    Raster plot of spike times by cluster.

    Parameters
    ----------
    spike_times : (N,) array
    spike_clusters : (N,) array
    ttl_times : array-like, optional
        TTL event times for vertical lines.
    clusters : array-like, optional
        Subset of clusters to plot.
    tlim : (t0, t1), optional
        Restrict plotting window.
    ttl_kwargs : dict, optional
        Passed to ax.axvline().
    s : float
        Marker size.
    """

    # default: plot every unit that has spikes
    if clusters is None:
        clusters = np.unique(spike_clusters)

    clusters = np.asarray(clusters)

    # keep only spikes from the chosen units, and (optionally) inside the time window
    mask = np.isin(spike_clusters, clusters)
    if tlim is not None:
        mask &= (spike_times >= tlim[0]) & (spike_times <= tlim[1])

    t = spike_times[mask]
    c = spike_clusters[mask]

    # map each unit ID to a row number (0, 1, 2, ...) so units are stacked evenly on the y-axis
    cluster_to_row = {cl: i for i, cl in enumerate(clusters)}
    y = np.array([cluster_to_row[x] for x in c])

    fig, ax = plt.subplots(figsize=(12, 6))

    # one vertical tick per spike
    ax.scatter(
        t,
        y,
        s=s,
        color='k',
        marker='|',
        linewidths=0.5,
    )

    # red vertical lines at TTL events (e.g. stimulus block starts/ends)
    if ttl_times is not None:
        ttl_kwargs = ttl_kwargs or {}
        for ttl in ttl_times:
            ax.axvline(
                ttl,
                color='r',
                alpha=0.3,
                lw=1,
                **ttl_kwargs
            )

    ax.set_xlabel('Time', fontsize = 24)
    ax.set_ylabel('Cluster', fontsize = 24)
    # label rows with the original unit IDs, not the row numbers
    ax.set_yticks(np.arange(len(clusters)))
    ax.set_yticklabels(clusters)

    plt.tight_layout()
    return fig, ax


def plot_spike_matrix(spike_mat,
                      time=None,
                      neurons=None,
                      cmap="Greys"):
    """
    Plot neuron x time spike matrix.

    Parameters
    ----------
    spike_mat : (n_neurons, n_timepoints)
    time : optional time vector
    neurons : optional neuron labels
    """

    fig, ax = plt.subplots(figsize=(12, 6))

    # with a time vector, label the x-axis in those units instead of bin indices;
    # the y extent puts unit 0 at the top, like a table
    if time is None:
        extent = None
    else:
        extent = (
            time[0],
            time[-1],
            spike_mat.shape[0] - 0.5,
            -0.5
        )

    # aspect="auto" stretches the image to fill the axes; "nearest" keeps single spikes sharp
    im = ax.imshow(
        spike_mat,
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        extent=extent
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Neuron")

    if neurons is not None:
        ax.set_yticks(np.arange(len(neurons)))
        ax.set_yticklabels(neurons)

    plt.colorbar(im, ax=ax, label="Spike count")
    plt.tight_layout()

    return fig, ax

# 3-D trajectory of the first three PCs, coloured by time
# data: (time, PCs) array, e.g. the output of PCA.fit_transform; ax: a 3-D axis
def plot_3D_pca(data,
                ax,
                cmap="plasma",
                title=None):
    # points coloured by their index, i.e. by time
    ax.scatter(data[:, 0],
            data[:, 1],
            data[:, 2],
            c=np.arange(data.shape[0]),
            cmap=cmap)
    # thin grey line joining consecutive time points
    ax.plot(data[:, 0],
            data[:, 1],
            data[:, 2],
            color='lightgrey')
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(f"PCA for {title}")
 
    return ax

# cumulative explained variance against number of PCs, with 90% and 95% lines
def plot_cumsum(cumsum,
                ax,
                title=None):
    # x = number of PCs (1, 2, ..., n), y = fraction of variance they explain together
    ax.plot(np.linspace(1, cumsum.size, cumsum.size), 
            cumsum,
            "o-")
    ax.set_title(f"cumulative sum of {title}")
    ax.set_ylim(0, 1.05)
    # reference lines: how many PCs reach 90% and 95% of the variance
    ax.axhline(0.90, color="r", ls="--", alpha=0.5)
    ax.axhline(0.95, color="g", ls="--", alpha=0.5)

    return ax
