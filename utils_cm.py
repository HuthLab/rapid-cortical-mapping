import os
import numpy as np
import random
import consts, paths
from em.ridge import get_valinds
from em.npp import zscore
from em.utils import make_delayed

def save_npy(save_path, data):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, data)

def save_npz(save_path, **kwargs):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, **kwargs)

def read_stimulus(feature, stimuli):
    ds_vecs = {stim : np.load(paths.FEATURE % (feature, stim)) for stim in stimuli}
    ds_mat = np.vstack([zscore(ds_vecs[stim][5+consts.TRIM:-consts.TRIM]) for stim in stimuli])    
    del_mat = make_delayed(ds_mat, consts.STIM_DELS)
    return np.nan_to_num(del_mat)

def read_mri(subject, stimuli, vox = None):
    response = {}
    for stimulus in stimuli:
        response[stimulus] = np.nan_to_num(np.load(paths.MRI % (subject, stimulus)))
        if vox is not None: response[stimulus] = response[stimulus][:, vox]
    return np.vstack([response[stimulus] for stimulus in stimuli])

def make_valinds(trs):
    np.random.seed(42)
    random.seed(42)
    nchunks = int(np.ceil(trs / 5 / consts.CHUNKLEN))
    valinds = get_valinds(trs, consts.NBOOTS, consts.CHUNKLEN, nchunks)
    return valinds

def mean_wt(wt):
    return np.mean(np.split(wt, 4, axis = 0), axis = 0)