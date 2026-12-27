from pathlib import Path
p=Path('verify.py')
s=p.read_text()
s=s.replace('from common7 import ROOT','from filters import Filter\nconfig=json.loads(Path("params.json").read_text())\nfrom common7 import ROOT')
s=s.replace("self.filter=FrozenFilter(model)if model not in ['No-FF','GT-Vel-FF']else None;self.last_position=None","""self.last_position=None
        assert condition=='Q3_Float64_Shake'
        p,z=config[model]
        if model in ('BA','BA60'):
            self.filter=FrozenFilter('BA')
            self.filter.p=dict(self.filter.p,tau=p)
        else:self.filter=Filter('Linear' if model=='Lin60' else model,p,z)""")
s=s[:s.index('        if self.filter:')]+"""        if self.model.endswith('pos'):
            ff=self.filter.step(raw[:2] if not rejected else np.zeros(2),not rejected).copy()
        else:
            if self.model in ('BA','BA60'):
                y=self.filter.step(u);v=y@DIR;flow=v/(4*GAIN)
            else:flow=self.filter.step(u@DIR/4)
            ff=self.mapper.pixel_delta_to_world(center,flow)[:2]
"""+s[s.index('        if rejected:ff'):];s=s.replace("'common7.py']","'common7.py','filters.py','params.json']")
p.write_text(s)
