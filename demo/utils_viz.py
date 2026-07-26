import cortex
import numpy as np
from em.npp import rs

def flatmap(subject, data, vmin = 0.0, vmax = 0.35, cmap = 'hot', web = False, recache = False):
    mask = cortex.db.get_mask(subject, f'{subject}_auto')
    data_3d = cortex.unmask(mask, data)
    data_vol = cortex.Volume(data_3d, subject, f'{subject}_auto', cmap=cmap, vmin=vmin, vmax=vmax)
    if web: return data_vol
    cortex.quickshow(data_vol, with_labels=False, with_colorbar=False, with_rois=False, with_curvature=True, curvature_threshold=True, linewidth=5, thick=1, recache = recache)

def flatmap_2d(subject, data1, data2, vmin = -0.1, vmax = 0.1, vmin2 = 0.0, vmax2 = 0.35, cmap = 'RdBu_2D_r', compare = True, web = False, recache = False):
    if compare: data1, data2 = data2 - data1, np.maximum(data1, data2)
    mask = cortex.db.get_mask(subject, f'{subject}_auto')
    data1_3d = cortex.unmask(mask, data1)
    data2_3d = cortex.unmask(mask, data2)
    data_vol = cortex.Volume2D(data1_3d, data2_3d, subject, f'{subject}_auto', cmap=cmap, vmin=vmin, vmax=vmax, vmin2=vmin2, vmax2=vmax2)
    if web: return data_vol
    cortex.quickshow(data_vol, with_labels=False, with_colorbar=False, with_rois=False, with_curvature=True, curvature_threshold=True, linewidth=5, thick=1, recache = recache)
    
def project_rgb(wtpc):
    rgbpcs=[0,1,2]
    clip_lim = 3
    rgbdata = wtpc[rgbpcs,:]
    zrgb = rs(rgbdata.T).T
    crgb = np.clip(zrgb, -clip_lim, clip_lim) ## clip to 3 standard deviations
    srgb = crgb/clip_lim/2.0 + 0.5 ## scale to 0..1
    return srgb

def flatmap_rgb(subject, wtpc, alpha = None, web = False, recache = False):
    mask = cortex.db.get_mask(subject, f'{subject}_auto')
    data = project_rgb(wtpc).T
    r,g,b = data[:, 0], data[:, 1], data[:, 2]
    red = cortex.Volume(r, subject, f'{subject}_auto', mask = mask)
    green = cortex.Volume(g, subject, f'{subject}_auto', mask = mask)
    blue = cortex.Volume(b, subject, f'{subject}_auto', mask = mask)
    data_vol = cortex.VolumeRGB(red, green, blue, subject, alpha = alpha, shared_range = True, shared_vmin =0, share_vmax = 1)
    if web: return data_vol
    cortex.quickshow(data_vol, with_labels=False, with_colorbar=False, with_rois=False, with_curvature=True, curvature_threshold=True, linewidth=5, thick=1, recache = recache)