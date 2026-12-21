"""Plane-wave checks for the interior operator. Velocities in m/s, frequencies in Hz."""
from earth import *
from math import sin,cos,pi,sqrt
def symbol(q,order):
    return sin(q) if order==2 else 1.125*sin(q)-sin(3*q)/24
def check(v,h,dt,f,order):
    c=v*dt/h
    target=sin(pi*f*dt)/c
    if target>=symbol(pi/2,order):return None
    lo,hi=0,pi/2
    for i in range(70):
        mid=(lo+hi)/2
        if symbol(mid,order)<target:lo=mid
        else:hi=mid
    phase=(pi*f*h/v)/mid
    group=(cos(mid) if order==2 else 1.125*cos(mid)-.125*cos(3*mid))/cos(pi*f*dt)
    return dict(phase_error_pct=100*(phase-1),group_error_pct=100*(group-1))
def survey():
    rows=[]
    for label,v,h,dt,p,order in [
            ('legacy12',900,640/48,.001,12,2),('legacy16',900,640/48,.001,16,2),
            ('matched12',900,3.125,.00025,12,4),('matched16',900,3.125,.00025,16,4),
            ('sector16',1280,32,.0025,1.6,4),('sector18',1280,32,.0025,1.8,4),
            ('fine16',1280,16,.00125,1.6,4),('half16',1280,32,.00125,1.6,4),('patch12',1280,4,.0003125,12,4),
            ('patch16',1280,4,.0003125,16,4),('control12',1280,8,.000625,12,4),('control16',1280,8,.000625,16,4)]:
        rows.append(dict(case=label,vs=v,h=h,dt=dt,f=p,order=order,ppw_peak=v/(h*p),
                         ppw_edge=v/(h*p*2.78),peak=check(v,h,dt,p,order),edge=check(v,h,dt,p*2.78,order)))
    return rows
def angular():
    t=np.linspace(0,np.pi/2,9001);s=np.sin(t);z=np.cos(t)
    records=[]
    for name,vp,vs,rho,e,de,g in ROCK:
        c=vp**2;l=vs**2;a=c*(1+2*e);h=l*(1+2*g);f=np.sqrt((c-l)*(c-l+2*de*c))-l
        assert (a-h)*c>f*f and l>0 and h>0
        X=a*s*s+l*z*z;Y=c*z*z+l*s*s
        b=np.hypot(X-Y,2*(f+l)*s*z)
        vmax=np.sqrt(np.max((X+Y+b)*.5))
        vmin=np.sqrt(np.min(np.minimum((X+Y-b)*.5,h*s*s+l*z*z)))
        records.append(dict(rock=name,min_phase=float(vmin),max_phase=float(vmax)))
    return records
if __name__=='__main__':
    rows=survey();speeds=angular()
    low=min(x['min_phase'] for x in speeds)
    high=max(x['max_phase'] for x in speeds)
    # Verify that the conservative bounds used by the C++ screen still hold.
    assert low>=min(prop[2] for prop in ROCK)-1e-6
    assert high<=max(prop[1]*sqrt(1+2*prop[4]) for prop in ROCK)+1e-6
    if abs(low-1280)>1e-6:
        raise ValueError('Update the dispersion study for this new minimum phase speed')
    for hz in {shot[7] for shot in SHOTS.values()}:
        if low/(32*2.78*hz)<6 or high*.0025/32*sqrt(3)*7/6>=1:
            raise ValueError('The proposed sector design does not pass the sampling checks')
    for x in rows:
        print(x['case'],*(round(x[k],3) for k in ['ppw_peak','ppw_edge']),
              *[round(x[k]['phase_error_pct'],4) if x[k] else 'cutoff' for k in ['peak','edge']])
    print(min(x['min_phase'] for x in speeds),max(x['max_phase'] for x in speeds))
    (ROOT/'results/sampling.json').write_text(json.dumps(dict(rock=speeds,dispersion=rows),indent=2)+'\n')
