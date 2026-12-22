"""Shared output grid and sample times for the 3D records."""
import numpy as np


def coordinates():
    """As sampled by transfer/src/run.cpp. Depth is positive down."""
    return dict(x_m=64*np.arange(48), y_m=64*np.arange(48),
                z_m=64*np.arange(1,40), volume_time_s=(np.arange(70)-19)*.04,
                receiver_x_m=32*np.arange(96), receiver_y_m=1536, receiver_z_m=160,
                receiver_time_s=(np.arange(140)-39)*.02)
