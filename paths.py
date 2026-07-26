import os, pathlib

BASE = pathlib.Path(__file__).resolve().parent

# data
ENGLISH1000 = os.path.join(BASE, 'data/english1000.hf5')
ENGLISH1000_GRPC = os.path.join(BASE, 'data/english1000_grpc.npy')
TRANSCRIPT = os.path.join(BASE, 'data/transcript/%s.TextGrid') # stimulus

# feature
FEATURE = os.path.join(BASE, 'feature/%s/%s.npy') # model, stimulus

# response
MRI = os.path.join(BASE, 'mri/%s/%s.npy') # subject, stimulus

# reference configuration
CONFIG = os.path.join(BASE, 'config/%s.npz') # key