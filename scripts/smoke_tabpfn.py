"""Container smoke test: startup, real forecast, unchanged response contract."""
import argparse
import json
import time
import subprocess
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8004')
    p.add_argument('--container',help='Fail immediately if this Docker container exits during startup')
    a = p.parse_args()
    for attempt in range(150):
        try:
            with urlopen(a.url+'/health',timeout=2) as response:
                assert json.load(response)['status'] == 'ok'
            break
        except OSError:
            if a.container:
                state = subprocess.run(['docker','inspect','--format','{{.State.Running}}',a.container],capture_output=True,text=True,check=True)
                if state.stdout.strip() != 'true':
                    raise RuntimeError('TabPFN container exited during startup')
            if attempt == 149:
                raise
            time.sleep(2)
    payload = json.dumps({'station':'TR169','features':{'foF2':5.4,'foF2_state':5.4}}).encode()
    with urlopen(Request(a.url+'/api/v1/predict',data=payload,headers={'Content-Type':'application/json'}),timeout=60) as response:
        result = json.load(response)
    assert set(result) == {'station','parameter','prediction','unit','horizon','model','model_version'}
    assert result['model'] == 'TabPFNRegressor-v2-experimental'
    assert isinstance(result['prediction'],(int,float)) and 0 < result['prediction'] < 50
    print(json.dumps(result))


if __name__ == '__main__':
    main()
