"""Two-phase immutable EXP130, EXP127 and EXP124 inheritance; development stays unread until lock."""
import ast
import copy
from pathlib import Path
from runtime import HERE,read,sha
from selection import prefix_choice

MATCHED_CONTROLS=('fredf_context','context_huber')
INHERITED_NEURAL=(*MATCHED_CONTROLS,'fixed_clean','lstm_huber','tcn_huber','operator_huber','affine_huber')
INHERITED_FIXED=('persistence','daily_seasonal','weekly_seasonal','seven_day_mean')


def parent_run():return Path(read(HERE/'infrastructure_origin.json')['parent_run'])


def protected_check():
    checks=[]
    for spec in read(HERE/'infrastructure_origin.json')['protected_experiments']:
        base=Path(spec['directory']);assert sha(base/'source_manifest.json')==spec['source_manifest_sha256']
        for relative,digest in spec['files'].items():
            path=(base/relative).resolve();assert path.is_relative_to(base) and sha(path)==digest
        checks.append(dict(experiment=spec['experiment'],source_manifest_and_all_frozen_files_unchanged=True))
    return checks


def check_inherited():
    origin=read(HERE/'infrastructure_origin.json');run=parent_run()
    assert sha(run/'output_manifest.json')==origin['parent_output_manifest_sha256']
    manifest=read(run/'output_manifest.json')['files']
    for relative in ('final_selection.json','selection_commit.json','source_manifest.json'):
        assert sha(run/relative)==manifest[relative]
    assert sha(run/'final_selection.json')==read(run/'selection_commit.json')['selection_sha256']
    for name,ref in (('reference_trainer.py','trainer.py'),('control_objectives_reference.py','objectives.py')):
        assert sha(HERE/name)==manifest['source/'+ref], name
    parent_cfg=read(run/'source'/'protocol.json')
    current_cfg=read(HERE/'protocol.json')
    for field in ('training','budget_caps','fixed_methods'):
        assert current_cfg[field]==parent_cfg[field], field
    assert current_cfg['inherited_seeds']==parent_cfg['seeds']
    assert set(current_cfg['seeds']).isdisjoint(current_cfg['inherited_seeds'])
    for field in ('methods','lambdas','weighted_form','numerical_validity'):
        assert current_cfg['ridge'][field]==parent_cfg['ridge'][field], field
    unchanged={'data.py','metrics.py','legacy_metrics.py','reference_metrics.py','conditioning.py',
               'conditioning_spec.json','input_manifest.json','previous_data_identity.json','selection.py',
               'reference_models.py','reference_ablation_model.py'}
    for item in origin['sources']:
        assert sha(item['source'])==item['sha256']
        if item['destination'] in unchanged:assert sha(HERE/item['destination'])==item['sha256']
    source=next(r['source'] for r in origin['sources'] if r['destination']=='trainer.py')
    old=ast.parse(Path(source).read_text(encoding='utf-8-sig'));new=ast.parse((HERE/'trainer.py').read_text(encoding='utf-8-sig'))
    # Inference dispatch is deliberately extended; its original-control equality
    # is checked with saved complete monitor predictions, not asserted by AST.
    names=('_groups','HierarchicalStream','training_stream','monitor_indices','_select',
           '_scale','_baseline','_seed','_device')
    for name in names:
        a=next(n for n in old.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
        b=next(n for n in new.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
        assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False),name
    baseline=ast.parse((HERE/'reference_trainer.py').read_text(encoding='utf-8-sig'))
    def outside_fit(module):
        return [ast.dump(node,include_attributes=False) for node in module.body
                if not (isinstance(node,ast.FunctionDef) and node.name=='fit_neural')]
    assert outside_fit(baseline)==outside_fit(new)
    # Legacy namespaces only change local imports, preserving the exact graph.
    for new_file,old_file in (('legacy_models.py','reference_models.py'),('legacy_ablation_model.py','reference_ablation_model.py')):
        original=(HERE/old_file).read_text(encoding='utf-8-sig')
        expected=original.replace('from reference_ablation_model import make','from legacy_ablation_model import make')
        expected=expected.replace('import reference_models as models','import legacy_models as models')
        actual=(HERE/new_file).read_text(encoding='utf-8-sig')
        if new_file=='legacy_models.py':
            # Reverse the Context feature extraction and require exact old code.
            start=actual.index('class ContextPatch(');end=actual.index('class LevelShape(',start)
            extracted=actual[start:end]
            extracted=extracted.replace('def features(self,x,calendar):','def forward(self,x,calendar):')
            extracted=extracted.replace('return torch.cat((raw,query,context),dim=-1)\n\n    def forward(self,x,calendar):\n        return self.head(self.features(x,calendar)).squeeze(-1)','return self.head(torch.cat((raw,query,context),dim=-1)).squeeze(-1)')
            actual=actual[:start]+extracted+actual[end:]
        assert actual==expected,new_file
    protected_check()
    return dict(parent_run=str(run),parent_manifest_sha256=origin['parent_output_manifest_sha256'],
                sampler_optimizer_and_original_reference_source_checked=True,development_predictions_read=False)


def latest_parent():
    origin=read(HERE/'infrastructure_origin.json')
    run=Path(origin['latest_parent_run'])
    assert sha(run/'output_manifest.json')==origin['latest_parent_output_sha256']
    manifest=read(run/'output_manifest.json')['files']
    for file in ('final_selection.json','selection_commit.json','source_manifest.json'):
        assert sha(run/file)==manifest[file]
    assert sha(run/'final_selection.json')==read(run/'selection_commit.json')['selection_sha256']
    cfg=read(HERE/'protocol.json')
    prior=read(run/'source'/'protocol.json')
    for field in ('seeds','inherited_seeds','training','budget_caps'):
        assert cfg[field]==prior[field], field
    assert sha(HERE/'reference_fredf_objectives.py')==manifest['source/objectives.py']
    assert sha(HERE/'reference_trainer.py')==manifest['source/trainer.py']
    for file in ('legacy_models.py','input_manifest.json','conditioning_spec.json'):
        assert sha(HERE/file)==manifest['source/'+file], file
    return run,manifest


def locked_parent_records(cfg):
    """Read only the parent's pre-development selection document."""
    check_inherited();run,_=latest_parent();rows=read(run/'final_selection.json')
    methods=set(INHERITED_NEURAL)|{'ridge','ridge_balanced'}|set(INHERITED_FIXED)
    selected=[copy.deepcopy(r) for r in rows if r['method'] in methods]
    assert len(selected)==85 and not any('external_development' in r or 'evaluation_predictions' in r for r in selected)
    common=('max_updates','batch_size','learning_rate','minimum_learning_rate','cosine_total_updates',
            'weight_decay','gradient_clip','validation_every','extra_validation_steps','monitor_per_building',
            'huber_delta','raw_loss_weight','raw_unit_scale_kwh')
    for row in selected:
        seeds=cfg['seeds'] if row['method'] in MATCHED_CONTROLS else cfg['inherited_seeds']
        assert row['budget'] in (0,*cfg['budget_caps']) and row['seed'] in (None,*seeds)
        if row['weight_path']:assert sha(row['weight_path'])==row['weight_sha256']
        assert sha(row['monitor_prediction_path'])==row['monitor_prediction_sha256']
        if row['kind']=='neural':
            for key in common:assert row['fit']['training'][key]==cfg['training'][key],key
            chosen,details=prefix_choice(row['fit'],row['budget'])
            assert chosen['selected_step']==row['selected_step'] and details==row['selection']
            if row['budget']==max(cfg['budget_caps']):assert len(row['fit']['trace'])==12
        row['inherited']=True
    return selected


def development_after_lock(out,cfg):
    """The sole parent development-index read, guarded by the new global lock."""
    out=Path(out);assert (out/'selection_commit.json').exists()
    assert sha(out/'final_selection.json')==read(out/'selection_commit.json')['selection_sha256']
    allowed={r['case_id'] for r in read(out/'final_selection.json') if r.get('inherited')}
    assert len(allowed)==85
    run,manifest=latest_parent()
    assert sha(run/'evaluation_records.json')==manifest['evaluation_records.json']
    rows={r['case_id']:r for r in read(run/'evaluation_records.json') if r['case_id'] in allowed}
    assert len(rows)==85
    for row in rows.values():
        spec=row['evaluation_predictions']['external_development'];assert sha(spec['path'])==spec['sha256']
    return rows
