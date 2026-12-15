import unittest,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'02_核心代码与复现'))
from exp02_offline_2x2_perception.canonical_metrics import score_reversal_detections, totals_to_metric_rates
from core.models import FrozenTemporalModel, DIRECTION_VECTORS as D, LOCKED_DIRECTION_GAIN as G
from core.readout_channels import decode_adc_4bit_servo_step

class Course(unittest.TestCase):
    def score(self,v=None,h=0,r=30):
        v=np.zeros(60) if v is None else v
        s=np.ones(len(v)); s[:r]=-1
        return score_reversal_detections(np.c_[v,np.zeros(len(v))],[1,0],s,[r],[h])[0]
    def test_zero(self):
        self.assertEqual(self.score().tolist(),[0,0,1,1,0,31,0,0])
    def test_hit_at_positive_threshold(self):
        v=np.zeros(60); v[33]=.2
        a=self.score(v,.2)
        self.assertEqual(totals_to_metric_rates(a)[0],150)
    def test_last_included(self):
        v=np.zeros(60);v[41]=1
        self.assertEqual(self.score(v)[0],11)
    def test_first_excluded_and_alarm(self):
        v=np.zeros(60);v[42]=1
        self.assertEqual(self.score(v)[2],1)
        self.assertEqual(self.score(-v)[4],1)
    def test_no_artificial_onset(self):
        v=np.zeros(60);v[36:54]=-1
        self.assertEqual(self.score(v)[4],0)
    def test_warmup(self):
        v=np.ones(60);v[25:]=0
        self.assertEqual(self.score(v)[4],0)
    def test_two_distinct_alarms(self):
        v=np.zeros(60);v[16:20]=1;v[23:25]=1
        self.assertEqual(self.score(v,1.)[4],2)
    def test_boundaries(self):
        self.assertEqual(self.score(r=59)[5],42)
        self.assertEqual(self.score(r=0)[5],45)
    def test_negative_threshold(self):
        with self.assertRaises(ValueError): self.score(h=-.1)
    def test_gain(self):
        a,b=FrozenTemporalModel('IIR2'),FrozenTemporalModel('IIR2_scaled')
        for u in np.random.default_rng(2).uniform(size=(40,16)):
            np.testing.assert_allclose(a.step(u)@D,(b.step(u)@D)/G,atol=1e-14)
    def test_range(self):
        v=np.random.default_rng(2).normal(size=(200,2))*12
        def f(x,g,s):return decode_adc_4bit_servo_step(x,g,v_full_scale=s,delta_q=s/7)[0]
        np.testing.assert_allclose(f(G*v,G,16),f(v,1,16/G),atol=1e-14)

if __name__=='__main__':unittest.main()
