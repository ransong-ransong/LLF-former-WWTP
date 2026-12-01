"""Train-defined observed-change candidates, used solely for evaluation."""
import numpy as np
import pandas as pd


def fit_thresholds(truth,train_end):
    a=truth[:train_end];diff=np.diff(a,axis=0);result=[]
    for j in range(4):
        z=diff[:,j];z=z[np.isfinite(z)];absolute=np.abs(z);positive=absolute[absolute>0]
        median=np.median(z);mad=np.median(np.abs(z-median))
        # The positive-change floor is empirical, not an invented instrument range.
        floor=float(np.quantile(positive,.1)) if len(positive) else np.finfo(float).eps
        result.append(max(float(np.quantile(absolute,.95)),3*1.4826*float(mad),floor))
    return np.array(result)


def events(truth,thresholds,post_hours=6):
    difference=np.vstack([np.full((1,4),np.nan),np.diff(truth,axis=0)])
    jumps=np.isfinite(difference)&(np.abs(difference)>thresholds)
    event_start=np.full(truth.shape,-1,dtype=np.int64)
    for j in range(4):
        last_end=-1
        for start in np.flatnonzero(jumps[:,j]):
            # Merge overlapping six-hour change-following segments.
            onset=start if start>last_end else event_start[start,j]
            end=min(len(truth),start+post_hours+1)
            event_start[start:end,j]=onset;last_end=end-1
    return jumps,event_start


def score_events(block,pred,full_truth,thresholds,targets,index,post_hours=6):
    jumps,onsets=events(full_truth,thresholds,post_hours)
    pos=block['anchor_pos'];iy=pos[:,None]+1+np.arange(24)
    active=onsets[iy]>=0;start=onsets[iy]
    y=block['y'];mask=block['mask'];previous=full_truth[pos]
    p0=np.repeat(block['x'][:,-1,index][:,None,:],24,axis=1)
    out=[]
    for j,t in enumerate(targets):
        for subset,take in [('all',mask[:,:,j]),('change_segment',mask[:,:,j]&active[:,:,j]),
                            ('before_onset',mask[:,:,j]&active[:,:,j]&(pos[:,None]<start[:,:,j])),
                            ('after_onset',mask[:,:,j]&active[:,:,j]&(pos[:,None]>=start[:,:,j]))]:
            for h in range(24):
                valid=take[:,h];n=int(valid.sum())
                if not n:continue
                e=pred[:,h,j][valid]-y[:,h,j][valid];r=p0[:,h,j][valid]-y[:,h,j][valid]
                rmse=float(np.sqrt(np.mean(e*e)));reference=float(np.sqrt(np.mean(r*r)))
                out.append(dict(Target=t,Horizon=h+1,Subset=subset,N=n,MAE=float(np.mean(abs(e))),RMSE=rmse,
                    RMSE_skill=1-rmse/reference if reference>0 else None,Persistence_RMSE=reference))
    metrics=pd.DataFrame(out)
    # Jump timing is evaluation against real future labels, never a model input.
    pp=np.concatenate([previous[:,None,:],pred],axis=1)
    yy=np.concatenate([previous[:,None,:],y],axis=1)
    valid=np.concatenate([np.isfinite(previous)[:,None,:],mask],axis=1)
    valid=valid[:,1:]&valid[:,:-1]
    predicted=np.abs(np.diff(pp,axis=1))>thresholds
    actual=np.abs(np.diff(yy,axis=1))>thresholds
    classification=[]
    for j,t in enumerate(targets):
        tp=int((predicted[:,:,j]&actual[:,:,j]&valid[:,:,j]).sum())
        fp=int((predicted[:,:,j]&~actual[:,:,j]&valid[:,:,j]).sum())
        fn=int((~predicted[:,:,j]&actual[:,:,j]&valid[:,:,j]).sum())
        classification.append(dict(Target=t,True_positive=tp,False_positive=fp,False_negative=fn,
            Precision=tp/(tp+fp) if tp+fp else None,Recall=tp/(tp+fn) if tp+fn else None))
    # Full forecast events: peak/trough amplitude and timing within observed segments.
    extreme=[]
    for j,t in enumerate(targets):
        amplitudes=[];delays=[];low_amplitudes=[];low_delays=[]
        for i in range(len(pos)):
            starts=np.unique(start[i,:,j][(start[i,:,j]>=0)&mask[i,:,j]])
            for onset in starts:
                ids=np.flatnonzero((start[i,:,j]==onset)&mask[i,:,j])
                if len(ids)<2:continue
                tr=y[i,ids,j];pr=pred[i,ids,j]
                amplitudes.append(abs(float(pr.max()-tr.max())))
                delays.append(abs(int(ids[pr.argmax()]-ids[tr.argmax()])))
                low_amplitudes.append(abs(float(pr.min()-tr.min())))
                low_delays.append(abs(int(ids[pr.argmin()]-ids[tr.argmin()])))
        extreme.append(dict(Target=t,Forecast_event_pairs=len(amplitudes),
            Peak_amplitude_MAE=float(np.mean(amplitudes)) if amplitudes else None,
            Peak_timing_MAE_h=float(np.mean(delays)) if delays else None,
            Trough_amplitude_MAE=float(np.mean(low_amplitudes)) if amplitudes else None,
            Trough_timing_MAE_h=float(np.mean(low_delays)) if amplitudes else None))
    return metrics,classification,extreme


def macro_skill(frame,subset):
    s=frame[(frame.Subset==subset)&frame.RMSE_skill.notna()]
    return float(s.groupby('Target').RMSE_skill.mean().mean()) if len(s) else None
