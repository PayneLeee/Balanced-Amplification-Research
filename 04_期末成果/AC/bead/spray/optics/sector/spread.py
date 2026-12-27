"""Matched control. Keep the same punched cells and expand angular pitch to 36°."""
from importlib.util import module_from_spec,spec_from_file_location
import numpy as np
from .. import sensor as _base

def _spread_pattern(rng):
    # Follow _sector_pattern in precisely the same order. Positions, sizes and
    # all rendering noise sources are paired except for the column angle.
    start=rng.uniform(0.,2*np.pi)
    azimuth=start+np.arange(8)*np.pi/4
    holes=54.*np.c_[np.cos(azimuth),np.sin(azimuth)]
    phi=rng.uniform(0.,2*np.pi)
    row,column=np.divmod(np.sort(rng.choice(20,16,replace=False)),10)
    r=np.where(row==0,21.6,28.8)
    a=phi+(column-4.5)*np.deg2rad(36.)
    dots=r[:,None]*np.c_[np.cos(a),np.sin(a)]+rng.uniform(-.1,.1,(16,2))
    radii=np.r_[np.full(8,3.15),rng.uniform(1.45,1.78,16)]
    return np.vstack((holes,dots)),radii

_spec=spec_from_file_location(__name__+'._spread_sensor',_base.__file__)
_camera_module=module_from_spec(_spec)
_spec.loader.exec_module(_camera_module)
_camera_module._pattern=_spread_pattern
Camera=_camera_module.Camera
render=_camera_module.render
measurements=_base.measurements
FrameReader=_base.FrameReader

def measure(center_mm,angle,seed,*,jitter_mm=_base.DEFAULT_JITTER_MM):
    """Like optics.sector.measure with 36° intervals for the stamped cells."""
    return measurements(render(center_mm,angle,seed,jitter_mm=jitter_mm))

__all__=['Camera','render','FrameReader','measurements','measure']
