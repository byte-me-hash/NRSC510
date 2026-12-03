'''
some generic plotting functions
'''
import matplotlib.pyplot as plt
import numpy as np

plt.style.use("ggplot")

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

    if clusters is None:
        clusters = np.unique(spike_clusters)

    clusters = np.asarray(clusters)

    # time window
    mask = np.isin(spike_clusters, clusters)
    if tlim is not None:
        mask &= (spike_times >= tlim[0]) & (spike_times <= tlim[1])

    t = spike_times[mask]
    c = spike_clusters[mask]

    cluster_to_row = {cl: i for i, cl in enumerate(clusters)}
    y = np.array([cluster_to_row[x] for x in c])

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.scatter(
        t,
        y,
        s=s,
        color='k',
        marker='|',
        linewidths=0.5,
    )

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

    if time is None:
        extent = None
    else:
        extent = (
            time[0],
            time[-1],
            spike_mat.shape[0] - 0.5,
            -0.5
        )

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

def plot_3D_pca(data,
                ax,
                cmap="plasma",
                title=None):
    ax.scatter(data[:0],
            data[:1],
            data[:2],
            c=np.arange(data[:0].shape[0]),
            cmap=cmap)
    ax.plot(n[:,0],
            n[:,1],
            n[:,2],
            color='lightgrey')
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title(f"PCA for {title}")
 
    return ax

def plot_cumsum(cumsum,
                ax,
                title=None):
    ax.plot(np.linspace(1, cumsum.szie, cumsum.size), 
            cumsum,
            "o-")
    ax.set_title(f"cumuslative sum of {title}")
    ax.set_ylim(0, 1.05)
    ax.axhline(0.90, color="r", ls="--", alpha=0.5)
    ax.axhline(0.95, color="g", ls="--", alpha=0.5)

    return ax
