import os, pathlib

BASE = pathlib.Path(__file__).resolve().parent

# response
MRI_RAW = os.path.join(BASE, 'mri/raw/%s/%s.npy') # subject, stimulus
MRI_MOTION = os.path.join(BASE, 'mri/motion/%s/%s.npy') # subject, stimulus

# model
CEILING = os.path.join(BASE, 'data/ceiling/%s/%s.npz') # feature, goal
WITHIN = os.path.join(BASE, 'data/within/%s/%s/%s/%s.npz') # feature, goal, nstim, nboot
CROSS = os.path.join(BASE, 'data/cross/%s/%s/%s/%s.npz') # feature, goal, nstim, nboot
SCALE_STORY = os.path.join(BASE, 'data/scale/story/%s/%s/%s/%s.npz') # goal, goal stories, reference minutes, nboot
SCALE_SUBJECT = os.path.join(BASE, 'data/scale/subject/%s/%s/%s/%s.npz') # goal, goal stories, reference participants, nboot