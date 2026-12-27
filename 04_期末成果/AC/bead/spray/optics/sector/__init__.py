"""Optical robustness check: dot punches concentrated on one inner sector.

All rendering except the manufacturing layout, and all measurement code, come
from optics.sensor. The private module copy keeps simultaneous use of the
ordinary camera independent of this one.
"""
from importlib.util import module_from_spec, spec_from_file_location
import numpy as np
from .. import sensor as _base

def _sector_pattern(rng):
    """8 symmetric bolt holes plus 16 visible punches in a two-row part code."""
    start=rng.uniform(0.,2*np.pi)
    azimuth=start+np.arange(8)*np.pi/4
    holes=54.*np.c_[np.cos(azimuth),np.sin(azimuth)]
    # Constant-weight 2 x 10 test pattern, independently oriented on each part.
    # The missing cells, orientation and manufacturing deviations are sampled
    # without conditioning on their eventual effect on any motion estimator.
    phi=rng.uniform(0.,2*np.pi)
    row,column=np.divmod(np.sort(rng.choice(20,16,replace=False)),10)
    r=np.where(row==0,21.6,28.8)
    a=phi+(column-4.5)*np.deg2rad(13.)
    dots=r[:,None]*np.c_[np.cos(a),np.sin(a)]+rng.uniform(-.1,.1,(16,2))
    radii=np.r_[np.full(8,3.15),rng.uniform(1.45,1.78,16)]
    return np.vstack((holes,dots)),radii

_spec=spec_from_file_location(__name__+'._sector_sensor',_base.__file__)
_camera_module=module_from_spec(_spec)
_spec.loader.exec_module(_camera_module)
_camera_module._pattern=_sector_pattern
Camera=_camera_module.Camera
render=_camera_module.render
measurements=_base.measurements
FrameReader=_base.FrameReader

def measure(center_mm,angle,seed,*,jitter_mm=_base.DEFAULT_JITTER_MM):
    """See optics.measure. Only the simulated placement of the 16 dots changes."""
    return measurements(render(center_mm,angle,seed,jitter_mm=jitter_mm))

__all__=['Camera','render','FrameReader','measurements','measure']
