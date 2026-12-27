"""Offline subset of the archived controller. No policy service or ground truth."""
import numpy as np
from detectors import StreamingDetector,load_locks
from velocity_feedforward import CameraPlaneMapper,decode_pixel_velocity,frozen_direction_gain,clip_world_delta_xy

class VisualVelocityProvider:
    """Only causal16-channel image motion and causal tracked center are accepted."""
    def __init__(self,model,locks,mapper):
        self.detector=StreamingDetector(model,locks.get(model),.5)
        self.gain=frozen_direction_gain(model,locks);self.mapper=mapper
    def step(self,index,u,center_xy):
        self.detector.step(index,u)
        vector=self.detector.V.copy();flow=decode_pixel_velocity(vector,self.gain)
        center=np.asarray(center_xy,float)if center_xy is not None else np.full(2,np.nan)
        available=bool(center.shape==(2,)and np.isfinite(center).all())
        delta=self.mapper.pixel_delta_to_world(center,flow)if available else np.zeros(3)
        return np.asarray(delta,float),vector,flow,self.gain,available
