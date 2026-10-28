'''
sanity checks and simple SUA analysis
slicing my recording with TTL pulses
'''
import numpy as np

from utils import *

ks_dir = pick_path(isdir = True)
fname_st = ks_dir / 'spike_times.npy'
fname_cluid = ks_dir / 'spike_clusters.npy'
fname_cluinfo = ks_dir / 'cluster_info.tsv'

st = np.load(fname_st)
cluid = np.load(fname_cluid)

st_g, cluid_g, _ = good_unit_only(fname_st, fname_cluid, fname_cluinfo)

spks = make_time_neuron_matrix(st_g, 
                               cluid_g, 
                               st_bin=1, 
                               hz=1, 
                               stay_sparse = True)


