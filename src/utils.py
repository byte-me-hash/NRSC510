'''
utils for loading data (e.g. choosing folder/files, make a matrix etc)
'''
from pathlib import Path
from tkinter import Tk, filedialog

import numpy as np
import polars as pl
from scipy.sparse import csc_array

root = Tk()
root.withdraw()

def pick_path(isdir = False, data_name = 'data_name'):
    '''
    it will give you a windows to choose your file
    returns a Path and gets out of your way
    '''
    if isdir:
        path = filedialog.askdirectory(initialdir='../../data', title = data_name)
    else:
        path = filedialog.askopenfilename(initialdir='../../data', title = data_name)
    
    return Path(path) if path else None

def good_unit_only(fname_st, fname_cluid, fname_cluinfo): 
    '''
    for already curated phy data
    '''
    spike_time = np.load(fname_st)
    spike_cluid = np.load(fname_cluid)
    clu_info = pl.read_csv(fname_cluinfo, separator='\t')

    good_clu = (clu_info.filter(pl.col("group") == "good").get_column("cluster_id").to_numpy())
    mask = np.isin(spike_cluid, good_clu)

    return spike_time[mask], spike_cluid[mask], good_clu

def make_time_neuron_matrix(st, clu, hz=30000, st_bin=100, stay_sparse=False):
    '''
    Taken from Rastermap.io from Mouseland HHMI, Stringer and Pachitaru
    makes Spike time matrix from Kilsort output, spike_time.npy and spike_cluster.npy
    we assume they have been loaded by pick_file
    since sometime we filter them (eg. good unit), we will assume they are already np array.
    bin is in milsec, hz is sample rate
    '''
    st_bin = hz * st_bin
    st = st.squeeze()
    clu = clu.squeeze()
    _, clu = np.unique(clu, return_inverse=True)
    if len(st) != len(clu):
        raise ValueError("spike times and clusters must have same length")
    spks = csc_array((np.ones(len(st), "uint8"), 
                    (clu, np.floor(st / st_bin * 1000).astype("int"))))
    if stay_sparse == False:
       spks = spks.todense().astype("float32")
    return spks
