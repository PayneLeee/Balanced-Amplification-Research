import json,glob,numpy as np,sys
for f in sorted(glob.glob('runs/*/result.json')):
 if not any(t in f for t in (sys.argv[1:] or ['check','probe'])): continue
 d=json.load(open(f));m=d['metrics'];a=np.load(f.replace("result.json","trajectory.npz"))
 print(d['spec']['key'],round(d['seconds'],2),'s',*[round(m[k] or 0,3) for k in ['full_track_rmse_mm','post_rev_rmse_mm','eef_jerk_mps3','out_of_view_frames','contact_steps','tracking_dropout_rate','jump_reject_rate','clipped_action_rate','max_target_lift_m','corrected_RGB_error_p95_mm']],m['halfperiod_frames'][:10],a['target'][:,:2].min(0).round(3),a['target'][:,:2].max(0).round(3))
