import numpy as np
import scipy.stats
from em.npp import zscore

def get_randinds(blocks, boots):
    np.random.seed(42)
    return np.random.randint(0, blocks, (blocks, boots))

def get_score(resp, zpred):
    zresp = zscore(resp)
    return (zresp * zpred).mean(0)

def get_permutation_scores(sample, resp, zpred, blocklen):
    index = []
    for i in sample:
        start, end = i*blocklen, (i+1)*blocklen
        index.extend(range(start, end))
    return get_score(resp[index], zpred)

def fdr_correct(pval, thres):
    """Find the fdr corrected p-value thresholds
    pval - vector of p-values
    thres - FDR level
    pID - p-value thres based on independence or positive dependence
    pN - Nonparametric p-val thres"""
    # remove NaNs
    p = pval[np.nonzero(np.isnan(pval)==False)[0]]
    p = np.sort(p)
    V = float(len(p))
    I = np.arange(V) + 1

    cVID = 1
    cVN = (1/I).sum()

    th1 = np.nonzero(p <= I/V*thres/cVID)[0]
    th2 = np.nonzero(p <= I/V*thres/cVN)[0]
    if len(th1)>0:
        pID = p[th1.max()]
    else:
        pID = -np.inf
    if len(th2)>0:
        pN =  p[th2.max()]
    else:
        pN = -np.inf

    return pID, pN

def get_sig_voxels(p_test):    
    perm_corrs = p_test[1]
    perm_corrs = np.array(perm_corrs)
    print(perm_corrs.shape)
    fisher_perm_corrs = np.arctanh(perm_corrs)
    fisher_perm_means = fisher_perm_corrs.mean(0)
    fisher_perm_stds = fisher_perm_corrs.std(0)
    
    fisher_corrs = np.arctanh(p_test[2])
    fisher_z_corrs = (fisher_corrs - fisher_perm_means) / fisher_perm_stds
    
    para_pvals = 1 - scipy.stats.norm.cdf(fisher_z_corrs, 0, 1)
    
    thresholded_p = fdr_correct(para_pvals, 0.05)
    sig_voxels = np.where(p_test[0] < thresholded_p[0])[0]
    
    return sig_voxels, thresholded_p