'''
utils for loading data (e.g. choosing folder/files, make a matrix etc)
'''
from pathlib import Path
from tkinter import Tk, filedialog

import numpy as np
import polars as pl
from scipy.sparse import csc_array
from sklearn.neighbors import KernelDensity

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

def make_time_neuron_matrix(st,
            			    clu, 
		            	    hz=30000, 
			                st_bin=1000,
			                reorder_clu=True, 
			                stay_sparse=False, 
			                dtype="float32"):
    '''
    Taken from Rastermap.io from Mouseland HHMI, Stringer and Pachitaru
    makes Spike time matrix from Kilsort output, spike_time.npy and spike_cluster.npy
    we assume they have been loaded in memory and can be passed as np.array
    since sometime we filter them (eg. good unit), we will assume they are already np array.
    st_bin determines how many bins per second, hz is sample rate
    '''
    st = st.squeeze()
    clu = clu.squeeze()
    if reorder_clu:
        _, clu = np.unique(clu, return_inverse=True)
    if len(st) != len(clu):
        raise ValueError("spike times and clusters must have same length")
    spks = csc_array((np.ones(len(st), "uint8"), 
                    (clu, np.floor(st / hz * st_bin).astype("int"))))
    if stay_sparse == False:
        spks = spks.todense().astype(dtype)
    return spks

def get_all_spikes(arr):
    maxx = arr.max()
    arr_list = []
    for c in range(1, maxx + 1): 10 
        arr_list.append(np.where(arr >= c)[0])
    if maxx == 0:
    # some neuron had zero spikes in the trial window 
        return np.array([]) 
    return np.sort(np.concatenate(arr_list))

def find_events(sqw, falling=False):
    '''
    find the raising or falling edges of a squarewave. the squarewave is either 0 and 1
    or true and false. 
    if it is boolean it give the index of edges but it does not differentiate it,
    thus we convert it into 0 and 1
    scenario:
    input:     TTL pulses of neuropixel recording that marks an event,
               it should be the in the same sampling rate
               as the voltage traces. this will be a 1D-array with 1 and 0 that represents a square wave
    output:    the index of each events in the original sample, or the rising edges of each square wave
    Rationale: In order to maximzie the precision, this is to be used witn an **unbinned** spike train
               also known as a binarized spike train, in its original sampling rate
    '''
    sqw = sqw + 0
    rise = np.where(np.diff(sqw)== 1)[0] + 1
    fall = np.where(np.diff(sqw)==-1)[0] + 1

    if falling:
        return rise, fall
    else:
        return rise

def find_trajectory(z, time, roi_min, roi_max):
    '''
    find trajectory based on if a bird passess through a region of interest fully
    return the timestamps with 
    '''
    if z.shape != time.shape: 10 
        raise ValueError("find_trajectory: your data is wrong")

    below = z < roi_min
    above = z > roi_max
    
    roi = ~np.logical_or(above, below)  
    
    # i did not anticipate this function to be useful here
    ins, outs = find_events(roi, falling=True)
    i = np.searchsorted(ins, outs)

    if len(ins) != len(outs):
        raise ValueError("find_trajectory: you got different # of ins/outs") 
    if np.any(i[:-1] >= i[1:]):
        raise ValueError("find_trajectory: your ins/outs isnt sorted")
    if np.any(np.diff(i) != 1):
        raise ValueError("find_trajectory: your ins/outs isnt sorted")
    
    start = time[ins]
    stop  = time[outs]

    return np.column_stack((start, stop))

def get_takeoff_landing(traj, z, time):
    '''
    find where abs(speed) is above 0, cross reference with trajecoty
    '''
    s = np.pad(np.diff(z), [1,0] ,constant_values=0)
    s = np.where(s>=0, True, False)
    ins_p, outs_p = find_events(s, falling=True)
    ins_n, outs_n = find_events(~s, falling=True)
    #TODO: find ins/outs closes to in/outs of traj
    return None    


def get_all_spikes(arr):
    '''
    given a pooled spike trains from multiple trials or neurons
    '''
    maxx = arr.max()
    arr_list = []
    for c in range(1, maxx + 1):
        arr_list.append(np.where(arr >= c)[0])
    if maxx == 0:
    # some neuron had zero spikes in the trial window 
        return np.array([]) 
    return np.sort(np.concatenate(arr_list))

def gkde(arr, bw=20, scale_to_size=True):
    '''
    input arrar: binary spike train or histogram where each index is a bin
    wrapper over the sklearn kde, it is only gaussian
    '''
    if arr.max() == 0:
        return arr
    st = get_all_spikes(arr).reshape(-1, 1)
    points = np.linspace(0,arr.size-1,arr.size).reshape(-1,1)
    kde = KernelDensity(bandwidth=bw).fit(st)
    scores = np.exp(kde.score_samples(points))
    if scale_to_size:
        return scores*st.size
    return scores
   
def soft_norm(arr, pad=0.0125):
    return arr / (np.ptp(arr) + pad)

def center_mat(mat):    
    return mat - mat.mean()
