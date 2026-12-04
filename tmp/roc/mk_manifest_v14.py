#!/usr/bin/env python
"""Build the v14 manifests: the 14 v13 curves plus the four RGB-T detectors."""
import json
import os

BASE_HIST = json.load(open('tmp/roc/manifest_v6.json', encoding='utf-8'))['methods']
BASE_PR = {m['label']: m['pr'] for m in json.load(open('tmp/roc/manifest_target_pr.json', encoding='utf-8'))['methods']}

NEW = ['ICAFusion', 'C2Former', 'EI2Det', 'SFFR']

hist = [{'label': m['label'], 'hist': m['hist']} for m in BASE_HIST]
pr = [{'label': m['label'], 'pr': BASE_PR[m['label']]} for m in BASE_HIST]

for name in NEW:
    hist.append({'label': name, 'hist': os.path.join('tmp/roc/v14', f'{name}.hist.json')})
    pr.append({'label': name, 'pr': os.path.join('tmp/roc/v14', f'{name}.pr.json')})

for path, data in (('tmp/roc/manifest_v14.json', {'methods': hist}),
                   ('tmp/roc/manifest_v14_pr.json', {'methods': pr})):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    print(path, len(data['methods']), [m['label'] for m in data['methods']])
