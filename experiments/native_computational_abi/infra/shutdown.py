"""Delete the named experiment Pod and its local disks after results are copied."""
import argparse
import json
import os
import re
import urllib.request

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pod_id')
    p.add_argument('--expected-name', required=True)
    args = p.parse_args()
    if not re.fullmatch('[a-z0-9]+', args.pod_id) or not args.expected_name.startswith('reflex-abi-'):
        p.error('supply the owned experiment Pod ID and its exact reflex-abi- name')
    url = 'https://api.runpod.io/v2/pods/' + args.pod_id
    headers = {'Authorization': 'Bearer ' + os.environ['RUNPOD_API_KEY']}
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=30) as r:
        pod = json.load(r)
    if pod.get('id')!=args.pod_id or pod.get('name')!=args.expected_name:
        p.error('identity or name mismatch')
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers,method='DELETE'),timeout=30) as r:
        if r.status != 204:
            raise RuntimeError(r.status)
    print('Deleted experiment Pod',args.pod_id)
if __name__=='__main__':
    main()
