import json, os, sys, hashlib
from pathlib import Path
repo=Path(__file__).resolve().parents[1]
output=repo/'data'/'section7_evaluation_reproduced'
output.mkdir(exist_ok=True)
os.chdir(repo);sys.path.insert(0,str(repo))
n=json.loads(Path('7-explainability-llms.ipynb').read_text());ns={'__name__':'__main__'}
exec(compile(''.join(n['cells'][2]['source']),'setup','exec'),ns)
# Exclude all earlier recorded development/final-review examples by feature values.
# Old numeric age labels are mapped to their current Younger/Older equivalents.
def fingerprint(contributions):
 values={c['feature']:c['value'] for c in contributions}
 if values.get('binary-age') in ['0','1']:
  values['binary-age']={'0':'Younger','1':'Older'}[values['binary-age']]
 return tuple(sorted(values.items()))
excluded=set()
for folder in ['validation12','holdout12']:
 for r in json.loads((repo/'section7_evaluation'/folder/'explanations.json').read_text()):
  excluded.add(fingerprint(r['contributions']))
ns['excluded']=excluded
selection='''validation = X_val.iloc[4:]
probabilities = classifier.predict_proba(validation)[:, 1]
selected_positions = []
for lower, upper in [(0,.2),(.2,.8),(.8,1.00001)]:
    found = []
    for pos in np.flatnonzero((probabilities >= lower) & (probabilities < upper)):
        row = validation.iloc[pos]
        key = tuple(sorted((c, str(row[c])) for c in validation.columns))
        if key not in excluded:
            found.append(pos)
        if len(found) == 4:
            break
    assert len(found) == 4
    selected_positions.extend(found)
examples = validation.iloc[selected_positions]
assert len(examples) == 12
'''
code=''.join(n['cells'][4]['source'])
code=code.replace("out = CLASSIFICATION_OUTPUT_DIR.parent / 'section7_outputs'",f'out = Path({str(output)!r})').replace('examples = X_val.iloc[:4]',selection)
exec(compile(code,'current_shap','exec'),ns)
records=ns['records'];assert not any(fingerprint(r['contributions']) in excluded for r in records)
llm=''.join(n['cells'][7]['source'])
manifest={'model_sha256':hashlib.sha256((repo/'data/classification/classifier.joblib').read_bytes()).hexdigest(),'age_categories':ns['X_train']['binary-age'].cat.categories.tolist(),'selection':'Four previously unused validation examples in each P(>50K) band [0,.2), [.2,.8), [.8,1]. Excludes demo rows and previous development/holdout records by feature values.','prompt_unchanged':True,'temperature':0,'llm':'qwen3-4b-instruct-2507-mlx','sample_size':12}
(output/'protocol.json').write_text(json.dumps(manifest,indent=2))
for i,r in enumerate(records):
 print('CASE',i,'EXPECTED',round(r['probability_gt50k']*100,2),[(c['feature'],round(c['contribution_probability']*100,2)) for c in r['contributions'][:3]],flush=True)
 exec(compile(llm.replace('records[0]',f'records[{i}]'),'llm','exec'),ns)
 (output/'qwen_response.json').replace(output/f'qwen_response_{i}.json')
 (output/'qwen_explanation.txt').replace(output/f'qwen_explanation_{i}.txt')
 print('END CASE',i,flush=True)
print('All 12 generations complete. Manual review required.',flush=True)
