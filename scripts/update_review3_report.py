"""Refresh completed review-3 evidence and build the self-contained paper.

Exit 0: rebuilt or unchanged; exit 1+: invalid evidence/build failure.
An overlapping invocation exits 0 with status=busy. No GPU/inference calls.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'template'
WORK = Path('/tmp/tekai324_deer/review3/report')
VERSION = 'v4_case_sensitive_option_markers'


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in {
            'updated_at', 'created_at', 'elapsed_seconds', 'audit_snapshot_utc',
            'declared_at_utc', 'frozen_at', 'generated_at', 'audited_at', 'audit_sha256'}}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def collect():
    evidence, provenance = {}, {}

    def add(name, relative, transform=None):
        path = ROOT / relative
        raw = path.read_bytes()
        value = json.loads(raw)
        selected = transform(value) if transform else value
        if selected is None:
            return
        evidence[name] = stable(selected)
        provenance[name] = {'source': relative, 'source_sha256': hashlib.sha256(raw).hexdigest(),
                            'included_content_sha256': digest(stable(selected))}

    for name in ['comparison', 'curves', 'selection', 'learned_gate', 'oracle', 'audit',
                 'frozen_for_transfer', 'histogram_null', 'histogram_null_audit']:
        add(name, f'results/review3/policy_{name}.json')
    assert evidence['audit']['passed'] and evidence['histogram_null_audit']['passed']
    add('independent_audit', 'results/review3/independent_audit.json')
    add('scoring_amendment', 'configs/review3_scoring_amendment.json')
    add('nextqa_protocol', 'configs/review3_nextqa.json')
    accuracy_path = ROOT / 'results/review3/accuracy_cost_replay.json'
    if accuracy_path.exists():
        selected_path = ROOT / 'results/review3/accuracy_cost_selected.json'
        selected_sha = hashlib.sha256(selected_path.read_bytes()).hexdigest()
        audit = json.loads((ROOT / 'results/review3/accuracy_cost_audit.json').read_text())
        replay = json.loads(accuracy_path.read_text())
        assert audit['passed'] and audit['selected_sha256'] == replay['selected_sha256'] == selected_sha
        assert len(replay['table']) == 36
        assert all(r['n'] == {'pooled': 480, 'mmvu': 180, 'tempcompass': 120, 'videomme': 180}[r['dataset']]
                   for r in replay['table'])
        for name, relative in [('accuracy_cost_design', 'configs/review3_accuracy_cost.json'),
                               ('accuracy_cost_selected', 'results/review3/accuracy_cost_selected.json'),
                               ('accuracy_cost_replay', 'results/review3/accuracy_cost_replay.json'),
                               ('accuracy_cost_audit', 'results/review3/accuracy_cost_audit.json')]:
            add(name, relative)
        target = ROOT / 'results/review3/accuracy_cost_nextqa.json'
        if target.exists():
            def accuracy_nextqa(value):
                if value['status'] != 'complete':
                    return None
                assert value['completed'] == value['expected'] == 180 and value['policies_refit'] is False
                assert value['selected_sha256'] == selected_sha
                assert len(value['table']) == 36
                # The analysis helper's schema predates these metadata fields.
                # Verify its real frozen inputs and replay every displayed row
                # rather than inventing an audit or rejecting valid results.
                from common import read_jsonl, regrade_mcq
                from round2_policy import replay_dense
                native_path=ROOT/'results/review3/nextqa_native.jsonl'
                assert hashlib.sha256(native_path.read_bytes()).hexdigest()==value['raw_sha256']
                rows=[regrade_mcq(r) for r in read_jsonl(native_path)]
                assert len(rows)==len({r['id'] for r in rows})==180
                assert {r['scoring_version'] for r in rows}=={VERSION}
                for result in value['table']:
                    subset=[r for r in rows if result['subject']=='pooled' or r['subject']==result['subject']]
                    predictions=[replay_dense(r,result['policy']) for r in subset]
                    n=len(subset);assert n==result['n']
                    correct=sum(p['answer']==r['gold'] for r,p in zip(subset,predictions))
                    h=sum(r['full_correct'] and p['answer']!=r['gold'] for r,p in zip(subset,predictions))
                    g=sum(not r['full_correct'] and p['answer']==r['gold'] for r,p in zip(subset,predictions))
                    assert correct==result['correct'] and h==result['harms'] and g==result['gains']
                    assert abs(sum(p['tokens'] for p in predictions)/n-result['mean_output_tokens'])<1e-10
                return value|{'scoring_versions':[VERSION], 'audit_passed':True,
                              'independent_report_replay_verified':True}
            add('accuracy_cost_nextqa', str(target.relative_to(ROOT)), accuracy_nextqa)

    def direct(value):
        groups = {k: v for k, v in value['groups'].items()
                  if v['expected'] > 0 and v['n'] == v['expected']}
        if not groups:
            return None
        assert value['scoring_versions'] == [VERSION], 'Completed direct groups require v4 regrading'
        return {k: value[k] for k in ['profile', 'config_sha256', 'scoring_versions',
                                     'scoring_amendment_sha256']} | {'groups': groups}

    for name in ['direct', 'direct_tag']:
        path = ROOT / f'results/review3/{name}_summary.json'
        if path.exists():
            add(name, str(path.relative_to(ROOT)), direct)
    for profile in ['native', 'direct_boxed', 'direct_tag', 'auto', 'eva']:
        path = ROOT / f'results/review3/nextqa_{profile}_summary.json'
        if not path.exists():
            continue

        def nextqa(value):
            if not value.get('complete'):
                return None
            assert value['n'] == value['expected'] == 180
            assert value['scoring_versions'] == [VERSION], 'Completed NExTQA requires v4 regrading'
            return value

        add('nextqa_' + profile, str(path.relative_to(ROOT)), nextqa)
    path = ROOT / 'results/review3/nextqa_transfer.json'
    if path.exists():
        def transfer(value):
            if not value.get('complete'):
                return None
            assert value['n'] == value['expected'] == 180
            assert value['scoring_versions'] == [VERSION] and value['audit_passed']
            audit_path = ROOT / 'results/review3/nextqa_transfer_audit.json'
            raw = audit_path.read_bytes()
            audit = json.loads(raw)
            assert audit['passed'] and audit['full_180_validation'] == 'passed'
            assert hashlib.sha256(raw).hexdigest() == value['audit_sha256']
            assert len(value['table']) == 60
            return value
        add('frozen_nextqa_transfer', str(path.relative_to(ROOT)), transfer)
        if 'frozen_nextqa_transfer' in evidence:
            add('frozen_nextqa_transfer_audit', 'results/review3/nextqa_transfer_audit.json')
    path = ROOT / 'results/review3/visual_summary.json'
    if path.exists():
        current = json.loads(path.read_text())
        if (current.get('completed_source_triples') == 24 and current.get('collected_condition_runs') == 72
                and current.get('scoring_versions') != [VERSION]):
            status_path = ROOT / 'results/review3/visual_status.json'
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if status.get('stage') == 'complete':
                env = os.environ.copy()
                env['CUDA_VISIBLE_DEVICES'] = ''
                result = subprocess.run([sys.executable, str(ROOT / 'scripts/review3_visual_pilot.py'), 'summarize'],
                                        cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError('CPU v4 visual regrading failed: ' + result.stdout[-2000:])
        def visual(value):
            if value['completed_source_triples'] != 24 or value['collected_condition_runs'] != 72:
                return None
            assert value['expected_sources'] == 24
            if value.get('scoring_versions') != [VERSION]:
                return None  # An active collector may still own the summary; retry after completion.
            audit_path = ROOT / 'results/review3/visual_fidelity.json'
            if not audit_path.exists():
                return None
            audit = json.loads(audit_path.read_text())
            if not audit.get('complete') or not audit.get('publication_eligible_as_complete_group'):
                return None
            assert audit['validation_error_count'] == 0 and audit['scoring_version'] == VERSION
            assert audit['observed_condition_runs'] == 72 and audit['complete_source_triples'] == 24
            raw_path = Path(audit['raw_snapshot']['path'])
            assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == audit['raw_snapshot']['snapshot_sha256']
            return value
        add('visual', str(path.relative_to(ROOT)), visual)
        if 'visual' in evidence:
            add('visual_fidelity', 'results/review3/visual_fidelity.json')
    for profile in ['auto', 'native']:
        path = ROOT / f'results/review3/latency_{profile}_summary.json'
        if not path.exists():
            continue
        def latency(value):
            if not value.get('complete') or not value.get('replay_audit_complete'):
                return None
            assert value['audit_passed'] and value['scoring_versions'] == [VERSION]
            shared = value['all_matched_shared_deployment_cohort']
            assert shared['source_clusters'] == 36 and shared['requests_per_method'] == 108
            assert value['completed'] == value['expected'] == 108*len(shared['table'])
            assert value['fidelity']['pending'] == 0
            assert value['fidelity']['checked'] == value['expected']
            clean = value['all_observed_clean_cohort']
            assert 0 <= clean['source_clusters'] <= 36
            assert clean['requests_per_method'] == 3*clean['source_clusters']
            return value
        add('latency_' + profile, str(path.relative_to(ROOT)), latency)
        if 'latency_' + profile in evidence:
            relative = evidence['latency_' + profile]['fidelity']['audit_path']
            add('latency_' + profile + '_fidelity', relative)
            records = evidence['latency_' + profile + '_fidelity']['records']
            summary = evidence['latency_' + profile]
            assert len(records) == summary['expected']
            assert all(r['status'] == 'checked' for r in records)
            assert sum(r['agrees'] is False for r in records) == summary['fidelity']['mismatches']
            if 'latency_cpu_audit' not in evidence:
                add('latency_cpu_audit', 'results/review3/latency_cpu_audit.json')
                assert evidence['latency_cpu_audit']['passed']
    for key, relative in [('auto_system', 'results/review3/auto_system_comparison.json'),
                          ('auto_simple', 'results/review3/auto_simple_controls_posthoc.json')]:
        if (ROOT/relative).exists():
            def auto_controls(value):
                assert value['complete'] and value['n']==660
                for row in value['table']:
                    assert row['n']=={'pooled':660,'mmvu':180,'tempcompass':120,'videomme':180,'nextqa':180}[row['dataset']]
                return value
            add(key, relative, auto_controls)
    simple_path = ROOT / 'results/review3/auto_simple_latency_summary.json'
    if simple_path.exists() and json.loads(simple_path.read_text()).get('complete'):
        # This schema has 12 paired sources x two repeats, not the earlier
        # 36-source x three-repeat study. Require the independent raw audit.
        audit_path = ROOT / 'results/review4/simple_latency/independent_audit.json'
        if audit_path.exists():
            from run_review3_auto_simple_latency import CFG as simple_cfg_path
            from run_review3_auto_simple_latency import checked_records, load, verify
            cfg = load(simple_cfg_path)
            verify(cfg)
            records, expected = checked_records(cfg)
            audit = json.loads(audit_path.read_text())
            summary = json.loads(simple_path.read_text())
            raw_path = Path(summary['raw_records'])
            assert set(records) == expected and len(records) == 96
            assert summary['completed'] == summary['expected'] == 96
            assert summary['audit_passed'] and summary['scoring_versions'] == [VERSION]
            assert summary['fidelity'] == {'checked': 96, 'mismatches': 0, 'pending': 0}
            assert audit['passed'] and audit['requests'] == 96 and audit['mismatches'] == 0
            assert audit['raw_sha256'] == hashlib.sha256(raw_path.read_bytes()).hexdigest()
            assert audit['config_sha256'] == summary['config_sha256'] == hashlib.sha256(simple_cfg_path.read_bytes()).hexdigest()
            assert audit['runner_sha256'] == summary['script_sha256']
            assert len({r['physical_gpu'] for r in records.values()}) == 1
            assert all(r['replay_fidelity']['agrees'] for r in records.values())
            shared = summary['all_matched_shared_deployment_cohort']
            assert shared['source_clusters'] == 12 and shared['requests_per_method'] == 24
            assert {r['method'] for r in shared['table']} == {p['name'] for p in cfg['methods']}
            for result in shared['table']:
                rows = [r for r in records.values() if r['method'] == result['method']]
                assert len(rows) == 24
                assert abs(sum(r['elapsed_seconds'] for r in rows)/24-result['mean_seconds']) < 1e-10
                assert abs(sum(r['online_decode_tokens_including_probes'] for r in rows)/24-result['mean_output_tokens_including_probes']) < 1e-10
            add('simple_latency', str(simple_path.relative_to(ROOT)))
            add('simple_latency_audit', str(audit_path.relative_to(ROOT)))
            add('simple_latency_design', str(simple_cfg_path.relative_to(ROOT)))

    # Independently verify the answer-invariance diagnostic from its frozen
    # raw references; equal aggregate accuracy alone would not justify it.
    auto_oracle_path = ROOT / 'results/review4/simple_latency/auto_oracle_posthoc.json'
    if auto_oracle_path.exists():
        from run_review3_auto_simple_latency import refs
        from common import regrade_mcq
        auto_rows = [regrade_mcq(r) for r in refs().values()]
        assert len(auto_rows) == len({r['id'] for r in auto_rows}) == 660
        diagnostic = json.loads(auto_oracle_path.read_text())
        probes = [(r, c['neutral']) for r in auto_rows for c in r['checkpoints'] if c['neutral']['valid']]
        assert len(probes) == diagnostic['recorded_valid_probes']
        assert sum(p['answer'] != r['final_answer'] for r, p in probes) == diagnostic['valid_probe_exact_answer_changes_vs_full'] == 0
        assert all(r['initial']['answer'] == r['prefix_answer']['answer'] == r['final_answer'] for r in auto_rows)
        assert sum(not r['full_correct'] for r in auto_rows) == 200
        for result in diagnostic['table']:
            rows = [r for r in auto_rows if result['dataset'] == 'pooled' or r['dataset'] == result['dataset']]
            assert len(rows) == result['n']
            assert sum(r['full_correct'] for r in rows) == result['full_correct']
            assert result['full_wrong_repairable_by_any_recorded_valid_probe'] == 0
        def compact_auto(value):
            return {k: v for k, v in value.items() if k != 'table'} | {
                'independent_report_raw_verified': True,
                'table': [{k: v for k, v in row.items() if k != 'repairable_ids'} for row in value['table']]}
        add('auto_answer_invariance', str(auto_oracle_path.relative_to(ROOT)), compact_auto)

    headroom_path = ROOT / 'results/review4/headroom/audit.json'
    signals_path = ROOT / 'results/review4/headroom/signal_uncertainty.json'
    if headroom_path.exists() and signals_path.exists():
        audit = json.loads(headroom_path.read_text())
        assert audit['complete'] and audit['cpu_only'] and audit['n'] == audit['source_groups'] == 660
        assert audit['assertions']['standard_exact_replay_matches'] == 9240
        assert hashlib.sha256((ROOT/'scripts/review4_headroom.py').read_bytes()).hexdigest() == audit['script_sha256']
        for relative, expected_hash in audit['input_sha256'].items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected_hash, relative
        from common import read_jsonl, regrade_mcq
        from round2_policy import replay_dense
        from scipy.stats import rankdata
        import numpy as np
        rows = [regrade_mcq(r) for relative in audit['input_sha256'] if 'development' not in relative
                for r in read_jsonl(ROOT/relative)]
        assert len(rows) == len({r['id'] for r in rows}) == 660
        fixed = {'name': 'fixed32', 'gate': 'none', 'mode': 'fixed', 'budget': 32}
        valid = []
        for row in rows:
            checkpoint = next((c for c in row['checkpoints'] if c['thought_tokens'] == 32), None)
            if checkpoint is None or not checkpoint['neutral']['valid']:
                continue
            short_correct = replay_dense(row, fixed)['answer'] == row['gold']
            valid.append({'dataset': row['dataset'], 'score': -checkpoint['neutral']['margin'],
                          'short_correct': short_correct, 'full_correct': row['full_correct']})
        signals = json.loads(signals_path.read_text())
        assert len(valid) == signals['valid_cp32_n'] == 637 and len(signals['rows']) == 15
        for result in signals['rows']:
            selected = [r for r in valid if result['dataset'] == 'pooled' or r['dataset'] == result['dataset']]
            if result['target'] == 'rescue_vs_ruin_only':
                selected = [r for r in selected if r['short_correct'] != r['full_correct']]
            scores = np.array([r['score'] for r in selected])
            target = np.array([not r['short_correct'] if result['target'] == 'short_wrong'
                               else not r['short_correct'] and r['full_correct'] for r in selected])
            n, positives = len(selected), int(target.sum())
            assert n == result['n'] and positives == result['positives'] and n-positives == result['negatives']
            auc = (rankdata(scores)[target].sum()-positives*(positives+1)/2)/(positives*(n-positives))
            assert abs(auc-result['auroc']) < 1e-12
            assert 0 <= result['source_bootstrap_95ci'][0] <= result['source_bootstrap_95ci'][1] <= 1
        groups = {'pooled', 'mmvu', 'tempcompass', 'videomme', 'nextqa',
                  'nextqa/subject/causal', 'nextqa/subject/temporal', 'nextqa/subject/descriptive'}
        add('headroom_audit', str(headroom_path.relative_to(ROOT)))
        add('headroom_oracles', 'results/review4/headroom/oracles.json',
            lambda value: value | {'rows': [r for r in value['rows'] if r['group'] in groups]})
        add('headroom_tables', 'results/review4/headroom/tables.json',
            lambda value: value | {'rows': [r for r in value['rows'] if r['group'] in groups and r['policy'] in {'full', 'fixed32', 'vmap075'}]})
        add('headroom_signals', str(signals_path.relative_to(ROOT)))
    hard_protocol = ROOT/'configs/review4_holmes_runtime.json'
    hard_audit_path = ROOT/'results/review4/hard_audit/complete_groups.json'
    if hard_protocol.exists() and hard_audit_path.exists():
        cfg = json.loads(hard_protocol.read_text())
        audit = json.loads(hard_audit_path.read_text())
        protocol_sha = hashlib.sha256(hard_protocol.read_bytes()).hexdigest()
        assert audit['protocol_sha256'] == protocol_sha
        included = []
        for profile in cfg['profiles']:
            status = audit['progress'].get(profile, {})
            verified = audit['raw_groups'].get(profile, {})
            path = ROOT/f'results/review4/{profile}_summary.json'
            if (not status.get('complete') or not verified.get('audit_passed')
                    or not verified.get('summary_agreement_verified') or not path.exists()):
                continue
            value = json.loads(path.read_text())
            expected = 28 if profile.endswith('64') else 140
            assert status['completed'] == status['expected'] == expected
            assert value['complete'] and value['completed'] == value['expected'] == expected
            assert value['audit_passed'] and value['all_outcomes_preserved']
            assert value['source_groups'] == expected and value['protocol_sha256'] == protocol_sha
            assert verified['summary_agreement_verified']
            assert verified['summary_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert verified['raw_files'] == value['raw_files']
            for raw in value['raw_files']:
                assert hashlib.sha256(Path(raw['path']).read_bytes()).hexdigest() == raw['sha256']
            add('hard_' + profile, str(path.relative_to(ROOT)))
            included.append(profile)
        if included:
            manifest = ROOT/'configs/review4_holmes_manifest.json'
            assert hashlib.sha256(manifest.read_bytes()).hexdigest() == cfg['manifest_sha256']
            for relative, expected_hash in cfg['source_sha256'].items():
                assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected_hash
            add('hard_protocol', str(hard_protocol.relative_to(ROOT)))
            add('hard_sources', str(manifest.relative_to(ROOT)), lambda value: {
                k: value[k] for k in ['dataset_id', 'revision', 'sampling', 'selection_label_blindness_verified',
                                     'official_train_test_video_overlap', 'annotation_sha256', 'nested64']
            } | {'rows': [{k: row[k] for k in ['id', 'source_group', 'subject', 'youtube_id']}
                          for row in value['rows']]})
            def compact_hard_audit(value):
                selected = {k: value[k] for k in ['scope', 'protocol_sha256', 'manifest_sha256', 'source_sha256']}
                selected['progress'] = {k: value['progress'][k] for k in included}
                selected['raw_groups'] = {k: value['raw_groups'][k] for k in included}
                for profile in included:
                    if profile in value:
                        entry = dict(value[profile])
                        direct_profile = 'direct64' if profile.endswith('64') else 'direct32'
                        if profile.startswith('native') and direct_profile not in included:
                            entry['table'] = [{k: v for k, v in row.items() if k != 'vs_direct'}
                                              for row in entry['table'] if row['policy'] != 'direct']
                        selected[profile] = entry
                if {'native32', 'native64'} <= set(included) and 'matched_32_vs_64' in value:
                    selected['matched_32_vs_64'] = value['matched_32_vs_64']
                return selected
            add('hard_audit', str(hard_audit_path.relative_to(ROOT)), compact_hard_audit)
            preflight = ROOT/'results/review4/hard_audit/preflight.json'
            preflight_value = json.loads(preflight.read_text())
            assert preflight_value['passed'] and preflight_value['protocol_sha256'] == protocol_sha
            assert preflight_value['ready_media_complete'] and preflight_value['source_hashes_match']
            add('hard_preflight', str(preflight.relative_to(ROOT)))
    analysis_path = ROOT/'results/review4/complete_analysis/independent_complete_analysis.json'
    paired_path = ROOT/'results/review4/visual_budget/paired_marginals.json'
    if analysis_path.exists() and paired_path.exists() and 'hard_native32' in evidence:
        analysis = json.loads(analysis_path.read_text())
        paired = json.loads(paired_path.read_text())
        assert analysis['passed'] and analysis['complete'] and analysis['n'] == 140
        assert analysis['paired_all_420_answers_and_costs_verified']
        assert analysis['main_complete_groups_sha256'] == hashlib.sha256(hard_audit_path.read_bytes()).hexdigest()
        assert analysis['paired_summary_sha256'] == hashlib.sha256(paired_path.read_bytes()).hexdigest()
        assert paired['complete'] and paired['source_clusters'] == 28
        for profile, records in paired['raw_files'].items():
            assert paired['groups'][profile]['complete']
            for raw in records:
                assert hashlib.sha256(Path(raw['path']).read_bytes()).hexdigest() == raw['sha256']
        for profile, verified in analysis['text_only_audit'].items():
            assert verified['passed'] and verified['n'] == 28
            assert hashlib.sha256(Path(verified['raw_path']).read_bytes()).hexdigest() == verified['raw_sha256']
        learner_design = ROOT/'results/review4/utility_probe/design.json'
        learner_models = ROOT/'results/review4/utility_probe/frozen_models.json'
        learner_audit = ROOT/'results/review4/hard_audit/utility_probe_audit.json'
        verified = json.loads(learner_audit.read_text())
        design = json.loads(learner_design.read_text())
        assert verified['passed'] and verified['no_new_fitting_or_tuning'] and verified['n'] == 660
        assert verified['frozen_models_sha256'] == hashlib.sha256(learner_models.read_bytes()).hexdigest()
        assert verified['script_sha256'] == design['script_sha256'] == hashlib.sha256((ROOT/'scripts/review4_utility_probe.py').read_bytes()).hexdigest()
        for relative, expected_hash in design['input_sha256'].items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected_hash
        add('hard_learner_design', str(learner_design.relative_to(ROOT)))
        add('hard_learner_models', str(learner_models.relative_to(ROOT)))
        add('hard_learner_audit', str(learner_audit.relative_to(ROOT)))
        add('hard_complete_analysis', str(analysis_path.relative_to(ROOT)))
        add('hard_visual_paired', str(paired_path.relative_to(ROOT)))
    auto_raw_path = ROOT/'results/review4/hard_audit/auto_raw_box_audit.json'
    if auto_raw_path.exists() and 'hard_auto32' in evidence:
        auto_raw = json.loads(auto_raw_path.read_text())
        assert auto_raw['passed'] and auto_raw['n'] == 140
        assert auto_raw['protocol_sha256'] == evidence['hard_auto32']['protocol_sha256']
        assert auto_raw['raw_files'] == evidence['hard_auto32']['raw_files']
        assert auto_raw['counts']['first_last_same_letter'] == 140
        assert auto_raw['counts']['label0_matches_last_letter'] == 140
        add('hard_auto_raw', str(auto_raw_path.relative_to(ROOT)))
    schedule_dir = ROOT/'results/review4/improvement'
    if (schedule_dir/'holmes_exploratory_transfer.json').exists() and 'hard_native32' in evidence:
        from review4_improved_policy import replay as schedule_replay, metrics as schedule_metrics
        schedule_policy = ROOT/'configs/review4_improved_policy.json'
        schedule_online = ROOT/'configs/review4_sparse_online.json'
        config_sha = hashlib.sha256(schedule_policy.read_bytes()).hexdigest()
        policy = json.loads(schedule_policy.read_text())
        design = json.loads((schedule_dir/'design.json').read_text())
        development = json.loads((schedule_dir/'development_diagnostics.json').read_text())
        independent = json.loads((schedule_dir/'independent_audit.json').read_text())
        online = json.loads((schedule_dir/'online_cpu_audit.json').read_text())
        target = json.loads((schedule_dir/'holmes_exploratory_transfer.json').read_text())
        assert policy['training_n'] == 660 and policy['all_hypotheses_preserved']
        assert policy['selected']['name'] == 'sparse8_32' and len(design['hypotheses']) == 3
        assert design['new_target_inputs_read'] == independent['new_target_inputs_read'] == []
        assert not design['learning'] and not design['threshold_search']
        assert design['source_sha256'] == independent['source_sha256'] == hashlib.sha256((ROOT/'scripts/review4_improved_policy.py').read_bytes()).hexdigest()
        for relative, expected_hash in design['input_sha256'].items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected_hash
        assert development['development_only'] and not development['target_outcomes_read']
        assert development['config_sha256'] == independent['config_sha256'] == config_sha
        assert development['audit']['label_identity_future_poison'] == 2640
        assert independent['old660_development_only'] and not independent['actual_latency_measured']
        assert independent['checks']['independent_replay'] == independent['checks']['same_answer_as_fixed32'] == 660
        assert independent['checks']['past_only_decision'] == 1320
        assert independent['checks']['outcome_poison'] == 660
        assert online['passed'] and not online['gpu_used'] and not online['actual_latency_measured']
        assert len(online['cases']) == 12 and all(r['exact_trunk_and_replay'] for r in online['cases'])
        assert online['exception_restores_context'] and online['frozen_policy_sha256'] == config_sha
        assert online['config_sha256'] == hashlib.sha256(schedule_online.read_bytes()).hexdigest()
        online_config = json.loads(schedule_online.read_text())
        for relative, expected_hash in online_config['source_sha256'].items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected_hash
        assert target['complete'] and target['n'] == 140 and target['no_refit']
        assert target['frozen_policy_sha256'] == config_sha
        assert target['target_protocol_sha256'] == evidence['hard_native32']['protocol_sha256']
        assert not target['actual_latency_measured']
        # Recompute every candidate's complete target table from the hash-verified raw sources.
        raw_rows = [json.loads(line) for raw in evidence['hard_native32']['raw_files']
                    for line in Path(raw['path']).read_text().splitlines() if line.strip()]
        assert len(raw_rows) == len({r['id'] for r in raw_rows}) == 140
        policies = [design['baseline']] + design['hypotheses']
        prediction = {p['name']: [schedule_replay(r, p) for r in raw_rows] for p in policies}
        reference = prediction['fixed32']
        for row in target['table']:
            if row['policy'] not in prediction:
                continue
            indexes = [i for i, r in enumerate(raw_rows) if row['group'] == 'pooled' or r['subject'] == row['group']]
            metrics = schedule_metrics([raw_rows[i] for i in indexes],
                [prediction[row['policy']][i] for i in indexes], [reference[i] for i in indexes])
            assert all(row[k] == v for k, v in metrics.items()), (row['group'], row['policy'])
            assert row['answer_changes_vs_fixed32'] == sum(prediction[row['policy']][i]['answer'] != reference[i]['answer'] for i in indexes)
        assert all(a['answer'] == b['answer'] for a, b in zip(prediction['sparse8_32'], reference))
        for name, relative in [('schedule_policy',schedule_policy), ('schedule_online_config',schedule_online),
                ('schedule_design',schedule_dir/'design.json'),
                ('schedule_development',schedule_dir/'development_diagnostics.json'),
                ('schedule_independent_audit',schedule_dir/'independent_audit.json'),
                ('schedule_online_cpu_audit',schedule_dir/'online_cpu_audit.json'),
                ('schedule_holmes_exploratory',schedule_dir/'holmes_exploratory_transfer.json')]:
            add(name, str(relative.relative_to(ROOT)))
    pending_path = ROOT/'results/review4/pending_audit.json'
    if pending_path.exists():
        pending = json.loads(pending_path.read_text())
        assert pending['version'] == 'review4_pending_v1'
        specifications = {
            'holmes_latency': ('results/review4/hard_latency/summary.json', 'configs/review4_holmes_latency.json', 112),
            'eva': ('results/review4/eva/summary.json', 'configs/review4_holmes_eva.json', 140),
            'mvp': ('results/review4/mvp/summary.json', 'configs/review4_mvp_runtime.json', 192),
        }
        for group, (summary_relative, protocol_relative, expected) in specifications.items():
            verified = pending.get('groups', {}).get(group, {})
            if not (verified.get('complete') and verified.get('audit_passed')
                    and verified.get('summary_agreement_verified')):
                continue
            audit_source = ROOT/'scripts/review4_pending_audit.py'
            assert pending['script_sha256'] == hashlib.sha256(audit_source.read_bytes()).hexdigest()
            assert verified['summary_path'] == summary_relative and verified['protocol_path'] == protocol_relative
            summary_path, protocol_path = ROOT/summary_relative, ROOT/protocol_relative
            assert verified['summary_sha256'] == hashlib.sha256(summary_path.read_bytes()).hexdigest()
            assert verified['protocol_sha256'] == hashlib.sha256(protocol_path.read_bytes()).hexdigest()
            assert verified['n'] == expected
            value = json.loads(summary_path.read_text())
            protocol = json.loads(protocol_path.read_text())
            assert value['complete'] and value['completed'] == value['expected'] == expected
            assert value.get('protocol_sha256', value.get('config_sha256')) == verified['protocol_sha256']
            assert verified['raw_files'] and any(raw['sha256'] == value['raw_sha256']
                                               and raw['path'] == value['raw_path'] for raw in verified['raw_files'])
            for raw in verified['raw_files']:
                assert hashlib.sha256(Path(raw['path']).read_bytes()).hexdigest() == raw['sha256']
            for relative, expected_hash in protocol['source_sha256'].items():
                assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected_hash
            if group == 'holmes_latency':
                assert value['audit_passed'] and not value['fidelity_failures']
                assert value['source_clusters'] == verified['sources'] == 14 and value['repeats_per_source'] == 2
                assert {r['method'] for r in value['table']} == {r['name'] for r in protocol['methods']}
                assert all(r['sources'] == 14 and r['repeats'] == 2 and r['requests'] == 28 for r in value['table'])
                full_time = next(r['mean_seconds'] for r in value['table'] if r['method'] == 'full')
                assert all(r['mean_seconds'] > 0 and abs(full_time/r['mean_seconds']-r['full_over_method_ratio']) < 1e-10
                           for r in value['table'])
            elif group == 'eva':
                assert value['source_groups'] == 140
                assert {r['type'] for r in value['table']} == {'pooled'} | {r['subject'] for r in evidence['hard_sources']['rows']}
                pooled = next(r for r in value['table'] if r['type'] == 'pooled')
                assert pooled['n'] == 140 and 0 <= pooled['correct'] <= 140
                assert abs(pooled['accuracy']-pooled['correct']/140) < 1e-12
            else:
                assert value['audit_passed'] and value['timing_complete'] and not value['fidelity_failures']
                assert value['pair_clusters'] == verified['pair_clusters'] == 24 and value['members'] == 48
                assert set(value['profile_counts']) == {'native', 'direct', 'online_fixed32', 'online_sparse8_32'}
                assert set(value['profile_counts'].values()) == {48}
                assert {r['policy'] for r in value['table']} == {r['name'] for r in protocol['policies']} | {'dev_route_margin05', 'sparse8_32', 'direct'}
                assert all(r['n'] == 48 and 0 <= r['correct'] <= 48 and 0 <= r['both_correct_pairs'] <= 24
                           and abs(r['accuracy']-r['correct']/48) < 1e-12
                           and abs(r['pair_accuracy']-r['both_correct_pairs']/24) < 1e-12 for r in value['table'])
                assert value['timing']['pair_clusters'] == 24 and value['timing']['members'] == 48
                for name in ['manifest', 'selection']:
                    relative = f'configs/review4_mvp_{name}.json'
                    assert protocol[name+'_sha256'] == hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
                    add('pending_mvp_'+name, relative)
            add('pending_'+group, summary_relative)
            add('pending_'+group+'_protocol', protocol_relative)
            add('pending_'+group+'_audit', str(pending_path.relative_to(ROOT)),
                lambda v, group=group: {'version':v['version'], 'script_sha256':v['script_sha256'],
                                       'group':group, 'validation':v['groups'][group]})
    contrastive_path = ROOT/'results/review4/contrastive/independent_audit.json'
    if contrastive_path.exists():
        ca = json.loads(contrastive_path.read_text())
        assert ca['schema'] == 'review4_contrastive_independent_audit_v1'
        assert ca['passed'] and ca['complete'] and not ca['independent_audit_pending']
        assert ca['expected_records'] == ca['observed_records'] == 48
        assert ca['expected_forward_passes'] == ca['observed_forward_passes'] == 96
        assert ca['pair_clusters'] == 24 and 'pending_mvp' in evidence
        assert hashlib.sha256((ROOT/ca['audit_script']).read_bytes()).hexdigest() == ca['audit_script_sha256']
        ce = ca['evidence']
        for key in ['protocol', 'manifest', 'parent_protocol', 'raw', 'warmup', 'runner_summary', 'parent_raw']:
            assert hashlib.sha256((ROOT/ce[key]['path']).read_bytes()).hexdigest() == ce[key]['sha256']
        cp = json.loads((ROOT/ce['protocol']['path']).read_text())
        cs = json.loads((ROOT/ce['runner_summary']['path']).read_text())
        assert cp['alpha'] == .5 and cp['labels'] == 'AB' and cp['prefix'] == '<answer>'
        assert cp['manifest_sha256'] == ce['manifest']['sha256']
        assert cp['parent_mvp_protocol_sha256'] == ce['parent_protocol']['sha256']
        assert cs['complete'] and cs['pair_clusters'] == 24
        assert cs['protocol_sha256'] == ca['protocol_sha256'] == ce['protocol']['sha256']
        assert cs['raw_sha256'] == ca['raw_sha256'] == ce['raw']['sha256']
        for relative, expected_hash in cp['source_sha256'].items():
            assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == expected_hash
        assert hashlib.sha256(Path(cp['external_code_path']).read_bytes()).hexdigest() == cp['external_code_sha256'] == ce['external_code_sha256']
        for relative, expected_hash in ce['logit_files'].items():
            assert hashlib.sha256(Path(relative).read_bytes()).hexdigest() == expected_hash
        checks = ca['checks']
        assert checks['actual_processor_input_hashes_reproduced'] == 96
        assert checks['full_vocabulary_score_and_unrestricted_checks'] == 144
        assert checks['runner_summary_core_metrics_agree'] and checks['timing_both_prefills_and_readouts_verified']
        assert checks['actual_local_model_weights_pinned_lfs_sha_verified']
        assert ca['bootstrap']['samples'] == 10000 and not ca['cross_job_speedup_claim_supported']
        for method in ['visual', 'text', 'buzzy_alpha05']:
            for key, value in cs['methods'][method].items():
                assert ca['methods'][method][key] == value
        add('contrastive_protocol', ce['protocol']['path'])
        add('contrastive_summary', ce['runner_summary']['path'])
        add('contrastive_audit', str(contrastive_path.relative_to(ROOT)),
            lambda v: {k: v[k] for k in v if k not in {'source_checks', 'cache_checks', 'input_checks'}})
    direct_readout_path = ROOT/'results/review4/direct_readout/summary.json'
    if direct_readout_path.exists():
        dr = json.loads(direct_readout_path.read_text())
        assert dr['status'] == 'complete' and dr['audit_passed'] and dr['n'] == 848
        assert not dr['failures'] and dr['no_actual_latency_measured'] and dr['no_GPU_used']
        assert dr['no_primary_scoring_changes'] and dr['prefix_future_invariance_checks'] == 492
        assert hashlib.sha256((ROOT/'results/review4/direct_readout/strict_token_source.py').read_bytes()).hexdigest() == dr['script_sha256']
        dp = ROOT/'results/review4/direct_readout/protocol.json'
        assert hashlib.sha256(dp.read_bytes()).hexdigest() == dr['protocol_sha256']
        for path, expected_hash in (dr['input_sha256'] | dr['tokenizer_files_sha256']).items():
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == expected_hash
        assert hashlib.sha256(Path(dr['predictions_path']).read_bytes()).hexdigest() == dr['predictions_sha256']
        assert {k:v['n'] for k,v in dr['by_stage'].items()} == {'old480':480,'nextqa180':180,'holmes140':140,'mvp48':48}
        assert dr['by_stage']['mvp48']['final_correct'] == 40
        assert dr['by_stage']['mvp48']['first_correct'] == 41
        assert dr['by_stage']['mvp48']['harms'] == 1 and dr['by_stage']['mvp48']['gains'] == 2
        add('direct_readout_protocol', str(dp.relative_to(ROOT)))
        add('direct_readout_sensitivity', str(direct_readout_path.relative_to(ROOT)))
        semantic_path = ROOT/'results/review4/direct_readout/semantic_prefix_summary.json'
        if semantic_path.exists():
            sm = json.loads(semantic_path.read_text())
            assert sm['status'] == 'complete' and sm['audit_passed'] and sm['n'] == 848
            assert sm['strict_summary_sha256'] == hashlib.sha256(direct_readout_path.read_bytes()).hexdigest()
            assert sm['strict_source_snapshot_sha256'] == dr['script_sha256']
            assert hashlib.sha256((ROOT/sm['strict_source_snapshot']).read_bytes()).hexdigest() == dr['script_sha256']
            assert hashlib.sha256((ROOT/'scripts/review4_direct_readout_audit.py').read_bytes()).hexdigest() == sm['script_sha256']
            sp = ROOT/'results/review4/direct_readout/semantic_prefix_protocol.json'
            assert hashlib.sha256(sp.read_bytes()).hexdigest() == sm['protocol_sha256']
            assert hashlib.sha256(Path(sm['predictions_path']).read_bytes()).hexdigest() == sm['predictions_sha256']
            assert sm['no_GPU_used'] and sm['no_actual_latency_measured'] and sm['no_primary_scoring_changes']
            assert sm['merged_token_early_exits'] == 602 and sm['pooled_descriptive_only']['early_exits'] == 848
            assert sm['mvp_pair_accuracy'] == {'pairs':24, 'final_both_correct':18, 'first_both_correct':18}
            assert all(sm['by_stage'][k]['first_correct'] == dr['by_stage'][k]['first_correct']
                       and sm['by_stage'][k]['harms'] == dr['by_stage'][k]['harms']
                       and sm['by_stage'][k]['gains'] == dr['by_stage'][k]['gains'] for k in dr['by_stage'])
            add('direct_semantic_prefix_protocol', str(sp.relative_to(ROOT)))
            add('direct_semantic_prefix_sensitivity', str(semantic_path.relative_to(ROOT)))
            da_path = ROOT/'results/review4/direct_readout/independent_audit.json'
            da = json.loads(da_path.read_text())
            assert da['audit_passed'] and da['rows'] == 848 and da['independent_boundary_checks'] == 5088
            assert da['strict_summary_sha256'] == hashlib.sha256(direct_readout_path.read_bytes()).hexdigest()
            assert da['semantic_summary_sha256'] == hashlib.sha256(semantic_path.read_bytes()).hexdigest()
            assert da['current_script_sha256'] == sm['script_sha256']
            assert da['strict_source_snapshot_sha256'] == dr['script_sha256']
            assert da['all_frozen_raw_and_manifest_hashes_unchanged'] and da['no_GPU_used']
            add('direct_readout_independent_audit', str(da_path.relative_to(ROOT)))


    dualbox_path = ROOT/'results/review4/hard_audit/auto_800_first_last_audit.json'
    if dualbox_path.exists() and 'hard_auto_raw' in evidence and 'auto_answer_invariance' in evidence:
        dualbox = json.loads(dualbox_path.read_text())
        assert dualbox['combined_n'] == 800 and dualbox['combined_first_last_same_letter'] == 799
        assert dualbox['old_n'] == 660 and dualbox['old_first_last_same_letter'] == 659
        assert sum(v['n'] for v in dualbox['old_groups']) == 660
        assert sum(v['at_least_two_boxes'] for v in dualbox['old_groups']) == 659
        for source in dualbox['old_groups']:
            assert hashlib.sha256((ROOT/source['path']).read_bytes()).hexdigest() == source['sha256']
        assert evidence['hard_auto_raw']['counts']['first_last_same_letter'] == 140
        add('auto_dualbox_audit', str(dualbox_path.relative_to(ROOT)))
    return {'schema_version': 2, 'evidence': evidence, 'provenance': provenance,
            'semantic_sha256': digest(evidence)}


def pipeline_fingerprint():
    names = ['main.tex', 'appendix.tex', 'references_verified.json', 'README.md', 'NEXT_STEPS.zh.md',
             'build_assets.py', 'build_review3_assets.py', 'build_review4_assets.py',
             'build_timing_assets.py', 'build_report.py', 'cvpr.sty', 'ieeenat_fullname.bst']
    return digest({name: hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names} |
                  {'updater': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})


def publish_ready(data, audit):
    package = json.loads((HERE/'package_audit.json').read_text())
    assert package['passed'] and package['extracted_assets_and_pdf_rebuilt']
    assert package['extracted_pdf_text_identical'] and package['extracted_pdf_pixels_identical']
    pdf_sha = hashlib.sha256((HERE/'main.pdf').read_bytes()).hexdigest()
    zip_sha = hashlib.sha256((HERE/'paper_sources.zip').read_bytes()).hexdigest()
    assert audit['pdf_sha256'] == pdf_sha and package['source_zip_sha256'] == zip_sha
    visual_path = ROOT/'results/review4/report_integration/final_audit.json'
    visual = json.loads(visual_path.read_text()) if visual_path.exists() else {}
    visual_current = (visual.get('passed') is True and visual.get('pdf_sha256') == pdf_sha
                      and visual.get('source_zip_sha256') == zip_sha
                      and visual.get('all_pages_visual_contact_reviewed') is True
                      and visual.get('pages') == audit['pages'])
    ready = {'ready': True, 'command': f'{sys.executable} {Path(__file__).resolve()}',
             'actual_pdf_pages': audit['pages'], 'updater_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'pdf_sha256': pdf_sha, 'source_zip_sha256': zip_sha, 'figures': audit['figures'],
             'tables': audit['tables'], 'cited_references': audit['cited_references'],
             'source_zip_files': package['files'], 'extracted_source_rebuild_passed': True,
             'extracted_pdf_pixels_identical': True, 'completed_evidence': sorted(data['evidence']),
             'semantic_sha256': data['semantic_sha256'], 'main_queue_complete': True,
             'simple_auto_latency': 'complete_96_of_96' if 'simple_latency' in data['evidence'] else 'not_included',
             'published_contrastive_control': 'complete_audited_48records_96forwards' if 'contrastive_audit' in data['evidence'] else 'not_included',
             'hard_target_complete_profiles': sorted(k[5:] for k in data['evidence'] if k in {
                 'hard_native32', 'hard_direct32', 'hard_auto32', 'hard_native64', 'hard_direct64'}),
             'additional_complete_groups': sorted(k.removeprefix('pending_') for k in data['evidence']
                 if k in {'pending_holmes_latency', 'pending_eva', 'pending_mvp'}),
             'published_at_taipei': datetime.now(timezone(timedelta(hours=8))).isoformat(),
             'exit_semantics': {'rebuilt': 0, 'unchanged': 0, 'busy': 0, 'invalid_or_failed_build': 'nonzero'},
             'manual_visual_review': {'status': 'passed_current_artifacts' if visual_current else 'pending_current_artifacts',
                                      'audit_path': str(visual_path.relative_to(ROOT)),
                                      'pdf_sha256': pdf_sha, 'source_zip_sha256': zip_sha,
                                      'matching_audit': visual_current}}
    target = ROOT/'results/review3/report_updater_ready.json'
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(ready, indent=2)+'\n')
    os.replace(temporary, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Rebuild even when completed evidence is unchanged')
    parser.add_argument('--snapshot-only', action='store_true', help='Refresh snapshot without compiling (does not mark built)')
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / 'updater.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({'status': 'busy'}))
            return
        data = collect()
        pipeline_sha = pipeline_fingerprint()
        state_path = HERE / 'review3_build_state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if (not args.force and not args.snapshot_only and state.get('semantic_sha256') == data['semantic_sha256']
                and state.get('pipeline_sha256') == pipeline_sha):
            publish_ready(data, json.loads((HERE/'report_audit.json').read_text()))
            print(json.dumps({'status': 'unchanged', 'semantic_sha256': data['semantic_sha256']}))
            return
        target = HERE / 'review3_data.json'
        temporary = target.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(data, indent=2) + '\n')
        os.replace(temporary, target)
        if args.snapshot_only:
            print(json.dumps({'status': 'snapshot_updated', 'semantic_sha256': data['semantic_sha256']}))
            return
        ready_path = ROOT/'results/review3/report_updater_ready.json'
        prior_ready = json.loads(ready_path.read_text()) if ready_path.exists() else {}
        building = {'ready':False, 'status':'building', 'semantic_sha256':data['semantic_sha256'],
                    'last_verified_artifacts':{k:prior_ready[k] for k in ['pdf_sha256','source_zip_sha256'] if k in prior_ready}}
        ready_temporary = ready_path.with_suffix('.json.tmp')
        ready_temporary.write_text(json.dumps(building, indent=2)+'\n')
        os.replace(ready_temporary, ready_path)
        env = os.environ.copy()
        env['XDG_CACHE_HOME'] = '/tmp/tekai324_deer/tex/cache'
        result = subprocess.run([sys.executable, str(HERE / 'build_report.py')], cwd=HERE,
                                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (WORK / 'latest_build.log').write_text(result.stdout)
        if result.returncode:
            building['status'] = 'build_failed'
            building['build_log'] = str(WORK/'latest_build.log')
            ready_temporary.write_text(json.dumps(building, indent=2)+'\n')
            os.replace(ready_temporary, ready_path)
            print(result.stdout[-12000:])
            raise SystemExit(result.returncode)
        audit = json.loads((HERE / 'report_audit.json').read_text())
        state = {'semantic_sha256': data['semantic_sha256'], 'pages': audit['pages'],
                 'pipeline_sha256': pipeline_sha,
                 'pdf_sha256': audit['pdf_sha256'], 'completed_evidence': sorted(data['evidence'])}
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        publish_ready(data, audit)
        print(json.dumps({'status': 'rebuilt', **state}))


if __name__ == '__main__':
    main()
