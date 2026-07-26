import numpy as np
import scipy.stats
import paths, dpaths
from em.SemanticModel import SemanticModel
from em.npp import zscore

def get_word_selectivity(wtceil, wtsmall, ntop = 20):
    # e1k data is zscored such that the emb for each word has mean 0, std 1
    zemb = SemanticModel.load(paths.ENGLISH1000).data
    rankcorr = []
    overlap = []
    for vox in range(wtceil.shape[1]):
        rankceil = zscore(wtceil[:, vox]).dot(zemb)
        ranksmall = zscore(wtsmall[:, vox]).dot(zemb)
        rankcorr.append(scipy.stats.spearmanr(rankceil, ranksmall).correlation)
        topceil = np.argsort(rankceil)[-ntop:]
        topsmall = np.argsort(ranksmall)[-ntop:]
        overlap.append(len(set(topceil) & set(topsmall)) / ntop)
    return np.array(rankcorr), np.array(overlap)

def get_phone_selectivity(wtceil, wtsmall):
    # 39 different phonemes (like words)
    # 22 different articulates (like features)
    artdict = {'B': ['bilabial', 'plosive', 'voiced'], 
               'CH': ['postalveolar', 'affricate', 'unvoiced'], 
               'D': ['alveolar', 'plosive', 'voiced'], 
               'DH': ['dental', 'fricative', 'voiced'], 
               'F': ['labiodental', 'fricative', 'unvoiced'], 
               'G': ['velar', 'plosive', 'voiced'], 
               'HH': ['glottal', 'fricative', 'unvoiced'], 
               'JH': ['postalveolar', 'affricate', 'voiced'], 
               'K': ['velar', 'plosive', 'unvoiced'], 
               'L': ['alveolar', 'lateral', 'voiced'], 
               'M': ['bilabial', 'nasal', 'voiced'], 
               'N': ['alveolar', 'nasal', 'voiced'], 
               'NG': ['velar', 'nasal', 'voiced'], 
               'P': ['bilabial', 'plosive', 'unvoiced'], 
               'R': ['alveolar', 'approximant', 'voiced'], 
               'S': ['alveolar', 'fricative', 'unvoiced'], 
               'SH': ['postalveolar', 'fricative', 'unvoiced'], 
               'T': ['alveolar', 'plosive', 'unvoiced'], 
               'TH': ['dental', 'fricative', 'unvoiced'], 
               'V': ['labiodental', 'fricative', 'voiced'], 
               'W': ['velar', 'approximant', 'voiced'], 
               'Y': ['palatal', 'approximant', 'voiced'], 
               'Z': ['alveolar', 'fricative', 'voiced'], 
               'ZH': ['postalveolar', 'fricative', 'voiced'], 
               'AA': ['low', 'back'], 
               'AE': ['low', 'front'], 
               'AH': ['mid', 'central'], 
               'AO': ['mid', 'back'], 
               'AW': ['low', 'central', 'mid', 'back'], 
               'AY': ['low', 'central', 'mid', 'front'], 
               'EH': ['mid', 'front'], 
               'ER': ['mid', 'central'], 
               'EY': ['mid', 'front'], 
               'IH': ['mid', 'front'], 
               'IY': ['high', 'front'], 
               'OW': ['mid', 'back'], 
               'OY': ['mid', 'back', 'high', 'front'], 
               'UH': ['high', 'back'], 
               'UW': ['high', 'back']}
    phonemes = list(artdict.keys())
    articulates = ['bilabial','postalveolar','alveolar','dental','labiodental',
                    'velar','glottal','palatal', 'plosive','affricative','fricative',
                    'nasal','lateral','approximant','voiced','unvoiced','low', 'mid',
                    'high','front','central','back']
    emb = np.array([np.isin(articulates, artdict[phoneme]).astype(int) for phoneme in phonemes]).T
    zemb = np.nan_to_num(zscore(emb))
    rankceil = zscore(wtceil).T.dot(zemb)
    ranksmall = zscore(wtsmall).T.dot(zemb)
    rankcorr = []
    for vox in range(wtceil.shape[1]):
        rankcorr.append(scipy.stats.spearmanr(rankceil[vox], ranksmall[vox]).correlation)
    return np.array(rankcorr)

def get_spectral_selectivity(wtceil, wtsmall):
    soundstories = ['goldiethegoldfish', 'quietfire', 'cocoonoflove', 'comingofageondeathrow', 'leavingbaghdad', 'mybackseatviewofagreatromance', 'reachingoutbetweenthebars', 'afatherscover', 'wildwomenanddancingqueens', 'notontheusualtour', 'food']
    emb = np.vstack([np.load(paths.FEATURE % ('spectral', story)) for story in soundstories]).T
    zemb = np.nan_to_num(zscore(emb))
    rankceil = zscore(wtceil).T.dot(zemb)
    ranksmall = zscore(wtsmall).T.dot(zemb)
    rankcorr = []
    for vox in range(wtceil.shape[1]):
        rankcorr.append(scipy.stats.spearmanr(rankceil[vox], ranksmall[vox]).correlation)
    return np.array(rankcorr)