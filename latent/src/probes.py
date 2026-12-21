"""Produce the single calibration pulse for each source support."""
from cases import TEST, VALID, WORK, prepare
import subprocess, time,sys

def probe(key):
    folder=WORK/key
    prepare(folder,key)
    print(time.strftime('%H:%M:%S'),'probe',key,flush=True)
    subprocess.run([WORK/'probe'],cwd=folder,check=True)
    assert (folder/'probe-vol.f32').stat().st_size == 165*39*48*48*3*4
    assert (folder/'probe-line.f32').stat().st_size == 165*96*4

if __name__=='__main__':
    for key in (sys.argv[1:] or VALID+TEST):
        probe(key)
    print('probes complete')
