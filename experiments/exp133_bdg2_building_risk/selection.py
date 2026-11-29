"""Budget-prefix choices use monitor scores from the same completed trajectory."""
import copy


def prefix_choice(info,budget):
    trace=[p for p in info['trace'] if p['step']<=budget]
    assert trace and trace[-1]['step']==budget
    best=trace[0]
    for point in trace[1:]:
        if point['monitor_score']<best['monitor_score']-1e-8: best=point
    checkpoint=next(c for c in info['retained_checkpoints'] if c['step']==best['step'])
    chosen=copy.deepcopy(info)
    chosen.update(weights_path=checkpoint['weights_path'],selected_step=best['step'],best_step=best['step'],
                  best_monitor_score=best['monitor_score'],trace=trace,selection_budget=budget,
                  trajectory_updates_completed=info['updates_completed'],
                  retained_checkpoints=[c for c in info['retained_checkpoints'] if c['step']<=budget])
    return chosen,dict(budget=budget,selected_step=best['step'],selected_monitor_score=best['monitor_score'],
                       last_checkpoint_monitor_score=trace[-1]['monitor_score'],candidate_checkpoints=len(trace),
                       checkpoint_sha256=checkpoint['sha256'])
