#!/usr/bin/env python3
"""Measure the existing holdout workflow from saved first-pass audit files.

No model is trained and no predictions are regenerated. Automatic changes are
replayed exactly once, dates are normalized as in process.run_processing, and
only initially pending applications undergo the shared production recheck.
Ground-truth labels are used exclusively for measurement after processing.

Example:
    python tools/measure_workflow.py --evaluation output/eval-ml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def git_metadata(project, source_files):
    """Git is optional: an unpacked ZIP remains a valid measurement project."""
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=project, check=True,
                              text=True, capture_output=True).stdout.strip()
        changes = subprocess.run(['git', 'status', '--porcelain', '--', *source_files], cwd=project,
                                 check=True, text=True, capture_output=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None, None, [
            'Git metadata is unavailable (Git is not installed or the project is not a Git repository). '
            'This does not affect the measurement; source files are identified by their SHA-256 hashes.'
        ]
    return head, bool(changes.strip()), []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    in_project = (here.parent / 'rail_validator').is_dir()
    default_project = here.parent if in_project else here.parent / 'rail-validator'
    parser.add_argument('--project', type=Path, default=default_project)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--evaluation', type=Path,
                        default=default_project / 'output' / 'eval-ml' if in_project else here / 'evaluation')
    parser.add_argument('--output', type=Path,
                        default=default_project / 'metrics' / 'dec04' / 'workflow_metrics.json' if in_project else here / 'workflow_metrics.json')
    args = parser.parse_args()
    project = args.project.resolve()
    data = args.data.resolve() if args.data else project / 'data'
    evaluation = args.evaluation.resolve()
    output = args.output.resolve()
    sys.path.insert(0, str(project))

    from rail_validator.data import FIELDS, read_applications
    from rail_validator.engine import equivalent
    from rail_validator.evaluate import partition
    from rail_validator.recheck import recheck_fields, review_application
    from rail_validator.reference import References, read_table
    from rail_validator.split import SEED
    from rail_validator.validation import parse_date
    from rail_validator.capacity import CAPACITY_POLICY, post_auto_capacity_issue

    first_pass = json.loads((evaluation / 'metrics.json').read_text(encoding='utf-8'))
    if first_pass.get('capacity_policy') != CAPACITY_POLICY:
        raise ValueError('Re-run evaluation using the current capacity policy')
    if first_pass['seed'] != SEED:
        raise ValueError('Saved evaluation and current partition use different seeds')
    train = sorted((row for row in read_applications(data / 'applications_raw.csv') if row['split'] == 'train'),
                   key=lambda row: (row['created_at'], row['app_id']))
    holdout = partition(train)
    rows = [row for row in train if row['app_id'] in holdout]
    train_count = len(train)
    del train
    if len(holdout) != first_pass['holdout_applications'] or len(rows) != len(holdout):
        raise ValueError('Holdout differs from the saved evaluation or application IDs are not unique')
    labels = defaultdict(lambda: defaultdict(list))
    label_rows = []
    for label in read_table(data / 'labels_train.csv'):
        if label['app_id'] in holdout:
            if label['field'] not in FIELDS:
                raise ValueError('An unknown field occurs in ground truth')
            labels[label['app_id']][label['field']].append(label['correct_value'])
            label_rows.append(label)
    refs = References(data)

    def row_errors(raw, current):
        """All labelled errors plus changes to originally unlabelled fields."""
        truth = labels.get(raw['app_id'], {})
        bad = []
        introduced = []
        for field in FIELDS:
            targets = truth.get(field)
            if targets:
                correct = all(equivalent(field, current[field], target) for target in targets)
            else:
                correct = equivalent(field, current[field], raw[field])
                if not correct:
                    introduced.append(field)
            if not correct:
                bad.append(field)
        return bad, introduced

    methods = {}
    audit_paths = {}
    for method in ('baseline', 'g3', 'ml'):
        expected = first_pass['methods'][method]
        audit_path = evaluation / f'{method}_audit.csv'
        audit_paths[method] = audit_path
        audit = defaultdict(dict)
        for item in read_table(audit_path):
            app_id, field = item['app_id'], item['field']
            if app_id not in holdout or field not in FIELDS:
                raise ValueError(f'{method}: audit contains an unknown application or field')
            if field in audit[app_id]:
                raise ValueError(f'{method}: duplicate audit key {(app_id, field)}')
            if item['action'] not in ('auto', 'review'):
                raise ValueError(f'{method}: unknown first-pass action')
            audit[app_id][field] = item

        # Verify that these audit files belong to the supplied first-pass report.
        outcomes = Counter()
        for label in label_rows:
            finding = audit.get(label['app_id'], {}).get(label['field'])
            outcome = ('missed' if finding is None else 'review' if finding['action'] == 'review'
                       else 'correct' if equivalent(label['field'], finding['candidate'], label['correct_value'])
                       else 'incorrect')
            outcomes[outcome] += 1
        for key in ('correct', 'incorrect', 'review', 'missed'):
            if outcomes[key] != expected[key]:
                raise ValueError(f'{method}: audit does not match the first-pass report for {key}')

        counter = Counter()
        by_channel = defaultdict(Counter)
        newly_open_by_field = Counter()
        closed_historical_by_field = Counter()
        examples = {'auto_closed': [], 'newly_open_current': [], 'approved_with_residual_errors': []}
        for raw in rows:
            app_id = raw['app_id']
            findings = audit.get(app_id, {})
            current = dict(raw)
            historical = {}
            wrong_auto_this_app = False
            for field, finding in findings.items():
                if finding['action'] == 'review':
                    historical[field] = finding
                    continue
                if not finding['candidate'] or field == 'app_id':
                    raise ValueError(f'{method}: invalid automatic replacement')
                current[field] = finding['candidate']
                counter['auto_fields'] += 1
                targets = labels.get(app_id, {}).get(field)
                if targets:
                    ok = all(equivalent(field, current[field], target) for target in targets)
                    counter['auto_correct_fields_by_labels'] += int(ok)
                    counter['wrong_auto_fields_on_labeled_errors'] += int(not ok)
                else:
                    ok = equivalent(field, current[field], raw[field])
                    counter['auto_fields_without_error_label'] += 1
                    counter['new_wrong_auto_fields_on_originally_clean_fields'] += int(not ok)
                    counter['unlabelled_semantically_unchanged_auto_fields'] += int(ok)
                counter['incorrect_auto_fields_total'] += int(not ok)
                wrong_auto_this_app |= not ok
            counter['applications_with_incorrect_auto_changes'] += int(wrong_auto_this_app)

            # Same normalization performed by process.run_processing.
            planned = parse_date(current['planned_date'])
            if planned is not None:
                current['planned_date'] = planned.isoformat()
            bad_fields, introduced = row_errors(raw, current)
            counter['residual_error_applications_all_rows'] += int(bool(bad_fields))
            counter['residual_error_fields_all_rows'] += len(bad_fields)
            counter['introduced_error_fields_all_rows'] += len(introduced)

            counter['first_pass_queue_applications'] += int(bool(historical))
            if 'weight_t' not in historical:
                new_issue = post_auto_capacity_issue(current, refs)
                if new_issue is not None:
                    counter['post_auto_capacity_fields'] += 1
                    counter['post_auto_capacity_new_queue_applications'] += int(not historical)
                    historical['weight_t'] = new_issue
            if not historical:
                counter['initial_ready_applications'] += 1
                counter['initial_ready_with_residual_errors'] += int(bool(bad_fields))
                approved = True
            else:
                counter['initial_queue_applications'] += 1
                counter['initial_queue_fields'] += len(historical)
                before_check = dict(current)
                checks = recheck_fields(current, refs, historical)
                review = review_application(historical, checks, {}, {})
                if current != before_check:
                    raise AssertionError('The recheck unexpectedly modified a field value')
                if review['rejected']:
                    raise AssertionError('No rejection is possible without an operator decision')
                newly_open = [field for field, state in review['fields'].items()
                              if field not in historical and state['requires_decision']]
                counter['newly_open_current_fields'] += len(newly_open)
                counter['applications_with_newly_open_current_fields'] += int(bool(newly_open))
                newly_open_by_field.update(newly_open)
                if newly_open and len(examples['newly_open_current']) < 5:
                    examples['newly_open_current'].append({'app_id': app_id, 'fields': newly_open})
                approved = review['unresolved_fields'] == 0
                if approved:
                    counter['auto_closed_applications'] += 1
                    resolved = [field for field, state in review['fields'].items() if state['recheck_resolved']]
                    counter['auto_closed_historical_fields_in_approved'] += len(resolved)
                    counter['auto_closed_applications_with_residual_errors'] += int(bool(bad_fields))
                    closed_historical_by_field.update(resolved)
                    if len(examples['auto_closed']) < 5:
                        examples['auto_closed'].append({'app_id': app_id, 'resolved_fields': resolved,
                                                       'residual_error_fields': bad_fields})
                else:
                    counter['queue_after_recheck_applications'] += 1
                    counter['queue_after_recheck_required_fields'] += review['unresolved_fields']
                    counter['queued_applications_with_residual_errors'] += int(bool(bad_fields))
                    counter['queued_applications_without_ground_truth_errors'] += int(not bad_fields)

            # Отдельная область пилота: Excel и email. Считаем заявки,
            # а не строки разметки, и сохраняем независимые знаменатели.
            channel = by_channel[raw['channel']]
            channel['applications'] += 1
            channel['input_erroneous'] += int(bool(labels.get(app_id)))
            channel['queue'] += int(not approved)
            channel['correct_without_review'] += int(approved and not bad_fields)
            channel['approved_with_residual_error'] += int(approved and bool(bad_fields))
            if approved:
                counter['automatic_approved_applications'] += 1
                counter['clean_without_review_after_ground_truth'] += int(not bad_fields)
                counter['ready_with_residual_errors_after_recheck'] += int(bool(bad_fields))
                if bad_fields and len(examples['approved_with_residual_errors']) < 5:
                    examples['approved_with_residual_errors'].append({'app_id': app_id, 'fields': bad_fields})

        # Counter only stores observed keys; retain explicit zeros in the report.
        required_counts = (
            'first_pass_queue_applications', 'post_auto_capacity_fields', 'post_auto_capacity_new_queue_applications',
            'initial_queue_applications', 'initial_queue_fields', 'initial_ready_applications',
            'initial_ready_with_residual_errors', 'queue_after_recheck_applications',
            'queue_after_recheck_required_fields', 'auto_closed_applications',
            'auto_closed_historical_fields_in_approved', 'auto_closed_applications_with_residual_errors',
            'newly_open_current_fields', 'applications_with_newly_open_current_fields',
            'automatic_approved_applications', 'clean_without_review_after_ground_truth',
            'ready_with_residual_errors_after_recheck', 'queued_applications_with_residual_errors',
            'queued_applications_without_ground_truth_errors', 'residual_error_applications_all_rows',
            'residual_error_fields_all_rows', 'introduced_error_fields_all_rows', 'auto_fields',
            'auto_correct_fields_by_labels', 'wrong_auto_fields_on_labeled_errors',
            'auto_fields_without_error_label', 'new_wrong_auto_fields_on_originally_clean_fields',
            'unlabelled_semantically_unchanged_auto_fields', 'incorrect_auto_fields_total',
            'applications_with_incorrect_auto_changes',
        )
        result = {key: counter[key] for key in required_counts}
        if result['first_pass_queue_applications'] != expected['queue_applications']:
            raise AssertionError(f'{method}: initial queue differs from evaluation')
        if result['auto_fields'] != expected['auto_fields'] or result['auto_correct_fields_by_labels'] != expected['auto_correct_fields']:
            raise AssertionError(f'{method}: automatic replacements differ from evaluation')
        if result['automatic_approved_applications'] + result['queue_after_recheck_applications'] != len(rows):
            raise AssertionError(f'{method}: output applications do not partition holdout')
        if result['initial_ready_applications'] + result['auto_closed_applications'] != result['automatic_approved_applications']:
            raise AssertionError(f'{method}: approval count does not match production sequence')
        result.update(
            initial_queue_rate=counter['initial_queue_applications'] / len(rows),
            queue_after_recheck_rate=counter['queue_after_recheck_applications'] / len(rows),
            automatic_approved_rate=counter['automatic_approved_applications'] / len(rows),
            clean_without_review_after_ground_truth_rate=counter['clean_without_review_after_ground_truth'] / len(rows),
            ready_with_residual_errors_share_of_all=counter['ready_with_residual_errors_after_recheck'] / len(rows),
            ready_with_residual_errors_share_of_approved=counter['ready_with_residual_errors_after_recheck'] / counter['automatic_approved_applications'] if counter['automatic_approved_applications'] else None,
            residual_error_rate_all_rows=counter['residual_error_applications_all_rows'] / len(rows),
            wrong_auto_rate=counter['incorrect_auto_fields_total'] / counter['auto_fields'] if counter['auto_fields'] else None,
            first_pass_label_outcomes=dict(outcomes),
            newly_open_current_fields_by_name=dict(newly_open_by_field),
            auto_closed_historical_fields_in_approved_by_name=dict(closed_historical_by_field),
            examples=examples,
        )
        keys = ('applications', 'input_erroneous', 'queue', 'correct_without_review', 'approved_with_residual_error')
        def channel_result(c):
            return {**{k:c[k] for k in keys}, 'queue_rate':c['queue']/max(1,c['applications']),
                    'not_clean_without_review_rate':1-c['correct_without_review']/max(1,c['applications'])}
        result['by_channel'] = {name:channel_result(c) for name,c in sorted(by_channel.items())}
        result['pilot_scope_excel_email'] = channel_result(by_channel['Excel-импорт']+by_channel['email'])
        methods[method] = result

    source_files = ('rail_validator/data.py', 'rail_validator/evaluate.py', 'rail_validator/engine.py',
                    'rail_validator/process.py', 'rail_validator/recheck.py', 'rail_validator/reference.py',
                    'rail_validator/split.py', 'rail_validator/validation.py', 'rail_validator/capacity.py')
    git_head, sources_changed, metadata_warnings = git_metadata(project, source_files)
    result = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'measurement': 'First-pass audit replay, post-auto capacity gate and production recheck of pending applications; no operator decisions.',
        'capacity_policy': CAPACITY_POLICY,
        'seed': SEED,
        'official_train_applications': train_count,
        'fit_applications': train_count - len(rows),
        'holdout_applications': len(rows),
        'holdout_label_rows': len(label_rows),
        'holdout_unique_erroneous_fields': sum(len(fields) for fields in labels.values()),
        'holdout_ids_sha256': hashlib.sha256('\n'.join(sorted(holdout)).encode('utf-8')).hexdigest(),
        'project_head': git_head,
        'relevant_project_sources_have_uncommitted_changes': sources_changed,
        'metadata_warnings': metadata_warnings,
        'source_sha256': {name: sha256(project / name) for name in source_files},
        'data_sha256': {name: sha256(data / name) for name in (
            'applications_raw.csv', 'labels_train.csv', 'stations.csv', 'cargo.csv', 'clients.csv', 'wagon_types.csv')},
        'evaluation_sha256': {'metrics.json': sha256(evaluation / 'metrics.json'),
                              **{f'{method}_audit.csv': sha256(path) for method, path in audit_paths.items()}},
        'script_sha256': sha256(__file__),
        'methods': methods,
        'definitions': {
            'automatic_approved_applications': 'Initially ready plus initially pending applications closed by recheck; no operator action.',
            'clean_without_review_after_ground_truth': 'Approved applications whose complete final row matches all labels and preserves every originally unlabelled field under equivalent().',
            'newly_open_current_fields': 'Fields requiring a decision after recheck but absent from the initial manual queue of that application.',
            'auto_closed_historical_fields_in_approved': 'Historical findings resolved by recheck in applications that actually enter the approved output.',
            'incorrect_auto_fields_total': 'Wrong automatic replacements on labelled erroneous fields plus damaging automatic changes to originally unlabelled fields.',
            'ready_with_residual_errors_after_recheck': 'Ground-truth erroneous applications in the approved output, including initially ready applications that production does not recheck.',
        },
        'limitations': [
            'Repeated measurement on the already known holdout; this is not a new independent test set.',
            'No real operator decisions were collected; no claim about time savings or hours is measured.',
            'Initially ready applications are not rechecked, matching current production behavior.',
            'The common recheck uses the advanced G3 engine for pending applications of every method, including baseline; this is a shared workflow-stage comparison, not three standalone detector comparisons.',
            'A field without an error annotation is assumed correct; labels must be complete.',
            'Dates and numeric values are compared with the project equivalent() function; formatting-only date normalization is not counted as corruption.',
            'A closed workflow status does not by itself prove ground-truth correctness; output quality is measured separately.',
            'Reference tables and synthetic error patterns are the same as in the original evaluation.',
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    concise = {method: {key: values[key] for key in (
        'initial_queue_applications', 'queue_after_recheck_applications', 'auto_closed_applications',
        'auto_closed_historical_fields_in_approved', 'newly_open_current_fields',
        'automatic_approved_applications', 'automatic_approved_rate',
        'clean_without_review_after_ground_truth', 'clean_without_review_after_ground_truth_rate',
        'ready_with_residual_errors_after_recheck', 'incorrect_auto_fields_total',
    )} for method, values in methods.items()}
    print(json.dumps({'output': str(output), 'methods': concise}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
