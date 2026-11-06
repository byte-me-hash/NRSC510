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

def make_time_neuron_matrix(st, clu, hz=30000, st_bin=1000, stay_sparse=False):
    '''
    Taken from Rastermap.io from Mouseland HHMI, Stringer and Pachitaru
    makes Spike time matrix from Kilsort output, spike_time.npy and spike_cluster.npy
    we assume they have been loaded in memory and can be passed as np.array
    since sometime we filter them (eg. good unit), we will assume they are already np array.
    bin is in milsec, hz is sample rate
    '''
    st = st.squeeze()
    clu = clu.squeeze()
    _, clu = np.unique(clu, return_inverse=True)
    if len(st) != len(clu):
        raise ValueError("spike times and clusters must have same length")
    spks = csc_array((np.ones(len(st), "uint8"), 
                    (clu, np.floor(st / hz * st_bin).astype("int"))))
    if stay_sparse == False:
       spks = spks.todense().astype("float32")
    return spks

def find_events(ttl):
    '''
    input:     TTL pulses of neuropixel recording that marks an event, it should be the in the same sampling rate
               as the voltage traces. this will be a 1D-array with 1 and 0 that represents a square wave
    output:    the index of each events in the original sample, or the rising edges of each square wave
    Rationale: In order to maximzie the precision, this is to be used witn an **unbinned** spike train
               also known as a binarized spike train, in its original sampling rate
    '''
    return np.where(np.diff(ttl)==1)[0] + 1

def find_trajectory(z, time, roi_min, roi_max):
    '''
    find trajectory based on if a bird passess through a region of interest fully
    return the index with 
    '''
    below = z < roi_min
    above = z > roi_max

    enter = np.flatnonzero(
        below[:-1] & ~below[1:]
    ) + 1

    exits = np.flatnonzero(
        ~above[:-1] & above[1:]
    ) + 1

    i = np.searchsorted(exits, enter)

    valid = i < len(exits)

    enter = enter[valid]
    exits = exits[i[valid]]
    
    start = time[enter]
    stop  = time[exits]

    return np.column_stack((start, stop))

def parse_flight():
    '''
    parse flights from optitrack dataframe
    return each fligt's timing
    '''
    
    return
