"""Проверка профиля достоверности в реальном CSV-процессе веб-карточки."""
import csv
import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rail_validator.data import FIELDS
from rail_validator.field_confidence import FieldConfidenceBuilder, save_profile
from rail_validator.process import AUDIT_FIELDS, REVIEW_FIELDS, run_processing, resolve
from rail_validator.reference import References, read_table
from rail_validator.web import Workspace


def write_csv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def application(number=1, **changes):
    row = dict(zip(FIELDS, (
        f'Z{number}', 'train', '2025-01-01T12:00:00', 'email', 'Отправитель', '0000000000',
        '488759', 'Станция', '488759', 'Станция', '1', 'Уголь', 'Полувагон', '1', '50',
        '2025-01-02', 'Получатель', '1111111117', 'A',
    )))
    row.update(changes)
    return row


class WebConfidenceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.workspace = Workspace(self.root)
        self.source = self.workspace.output / 'demo-g3-holdout'
        self.source.mkdir()
        metrics = self.root / 'metrics'
        metrics.mkdir()
        (metrics / 'confidence.json').write_text('{}', encoding='utf-8')
        self.profile_path = metrics / 'field_confidence.json'
        write_csv(self.workspace.data / 'stations.csv', ['station_code', 'station_name', 'road'], [
            {'station_code': '488759', 'station_name': 'Станция', 'road': 'Дорога'},
        ])
        write_csv(self.workspace.data / 'cargo.csv', ['cargo_code', 'cargo_name', 'wagon_type'], [
            {'cargo_code': '1', 'cargo_name': 'Уголь', 'wagon_type': 'Полувагон'},
        ])
        write_csv(self.workspace.data / 'clients.csv', ['inn', 'client_name', 'role', 'station_codes', 'contract_number'], [
            {'inn': '0000000000', 'client_name': 'Отправитель', 'role': 'оба', 'station_codes': '488759', 'contract_number': 'A'},
            {'inn': '1111111117', 'client_name': 'Получатель', 'role': 'оба', 'station_codes': '488759', 'contract_number': 'B'},
        ])
        write_csv(self.workspace.data / 'wagon_types.csv', ['wagon_type', 'capacity_t'], [
            {'wagon_type': 'Полувагон', 'capacity_t': '70'},
        ])
        references = References(self.workspace.data)
        builder = FieldConfidenceBuilder(references)
        for number in range(90):
            weight = '100' if number < 30 else '50000' if number < 60 else '50'
            row = application(number, weight_t=weight)
            labels = [{'app_id': row['app_id'], 'field': 'weight_t', 'correct_value': '50'}] if number < 60 else []
            builder.observe(row, labels)
        save_profile(builder.build(holdout_ids={'Z999'}), self.profile_path)
        self.set_pending('100')

    def set_pending(self, weight, candidate=''):
        row = application(999, weight_t=weight)
        issue = {
            'app_id': row['app_id'], 'field': 'weight_t', 'original': weight,
            'candidate': candidate, 'reason': 'Масса превышает грузоподъёмность',
            'rule': 'kg_to_t', 'confidence': '0.995', 'action': 'review',
        }
        write_csv(self.source / 'pending.csv', FIELDS, [row])
        write_csv(self.source / 'ready.csv', FIELDS, [])
        write_csv(self.source / 'queue.csv', AUDIT_FIELDS, [issue])
        write_csv(self.source / 'audit.csv', AUDIT_FIELDS, [issue])
        write_csv(self.source / 'operator_decisions.csv', REVIEW_FIELDS, [
            {**issue, 'operator_action': '', 'operator_value': ''},
        ])

    def fields(self):
        ticket = self.workspace.ticket(self.source.name, 'Z999')
        self.assertEqual(len(ticket['fields']), len(FIELDS))
        return {item['name']: item for item in ticket['fields']}

    def apply_decisions(self, with_references=True):
        output = self.workspace.output / 'resolved-test'
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            resolve(self.source, self.source / 'operator_decisions.csv', output,
                    self.workspace.data if with_references else None)
        return json.loads(captured.getvalue()), output

    def test_ticket_scores_current_value_without_training_labels_or_candidate(self):
        # Имитируем эксплуатацию: доступны только справочники и агрегированный
        # профиль; исходного applications_raw.csv и разметки здесь вообще нет.
        self.assertFalse((self.workspace.data / 'labels_train.csv').exists())
        self.assertFalse((self.workspace.data / 'applications_raw.csv').exists())
        fields = self.fields()
        self.assertLess(fields['weight_t']['assessment']['probability'], 0.05)
        self.assertEqual(fields['weight_t']['assessment']['sample_size'], 30)
        self.assertIsNone(fields['weight_t']['candidate_confidence'])
        self.assertEqual(fields['weight_t']['candidate'], '')
        self.assertGreater(fields['cargo_name']['assessment']['probability'], 0.95)

    def test_saved_manual_edit_replaces_value_and_recalculates_assessment(self):
        before = self.fields()['weight_t']
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'weight_t', '50')
        after = self.fields()['weight_t']
        self.assertEqual(after['original'], '100')
        self.assertEqual(after['value'], '50')
        self.assertEqual(after['decision'], 'edit')
        self.assertTrue(after['saved'])
        self.assertGreater(after['assessment']['probability'], 0.95)
        self.assertLess(before['assessment']['probability'], 0.05)

    def test_accept_uses_candidate_for_current_row_but_keeps_original_proposal_confidence(self):
        self.set_pending('50000', candidate='50')
        before = self.fields()['weight_t']
        self.assertAlmostEqual(before['candidate_confidence'], 0.995)
        self.assertLess(before['assessment']['probability'], 0.05)
        self.workspace.save_decision(self.source.name, 'Z999', 'weight_t', 'accept', '')
        after = self.fields()['weight_t']
        self.assertEqual(after['original'], '50000')
        self.assertEqual(after['value'], '50')
        self.assertEqual(after['decision'], 'accept')
        self.assertAlmostEqual(after['candidate_confidence'], 0.995)
        self.assertTrue(after['candidate_context_changed'])
        self.assertGreater(after['assessment']['probability'], 0.95)
        self.assertNotEqual(after['assessment']['probability'], after['candidate_confidence'])

    def test_nonflagged_related_field_edit_rechecks_mass_in_full_effective_row(self):
        before = self.fields()
        self.assertLess(before['weight_t']['assessment']['probability'], 0.05)
        # Два вагона меняют проверку грузоподъёмности, хотя замечание стояло
        # только у массы, а само число вагонов не входило в queue.csv.
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'wagons_count', '2')
        after = self.fields()
        self.assertEqual(after['wagons_count']['value'], '2')
        self.assertEqual(after['weight_t']['value'], '100')
        self.assertGreater(after['weight_t']['assessment']['probability'], 0.95)
        self.assertTrue(after['weight_t']['candidate_context_changed'])
        self.assertTrue(before['weight_t']['current_check']['has_issue'])
        self.assertFalse(after['weight_t']['current_check']['has_issue'])
        self.assertIn('Масса превышает', after['weight_t']['issue']['reason'])

    def test_queue_shows_saved_values_and_searches_human_field_names(self):
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'weight_t', '50')
        queue = self.workspace.queue(self.source.name, 'Масса')
        self.assertEqual(queue['rows'][0]['current_value'], '50')
        self.assertEqual(queue['rows'][0]['original'], '100')
        self.assertEqual(queue['unresolved_fields'], 0)
        self.assertEqual(queue['total_applications'], 1)

    def test_historical_overload_is_resolved_consistently_in_card_queue_and_export(self):
        self.set_pending('50')
        original_queue = (self.source / 'queue.csv').read_bytes()
        field = self.fields()['weight_t']
        self.assertEqual(field['review_status'], 'resolved')
        self.assertFalse(field['requires_decision'])
        self.assertIn('Масса превышает', field['issue']['reason'])
        self.assertFalse(field['current_check']['has_issue'])
        queue = self.workspace.queue(self.source.name)
        self.assertEqual(queue['rows'][0]['review_status'], 'resolved')
        self.assertEqual(queue['unresolved_fields'], 0)
        self.assertEqual(self.workspace.queue(self.source.name, status='open')['total'], 0)
        closed = self.workspace.queue(self.source.name, status='closed')
        self.assertEqual(closed['total_applications'], 1)
        self.assertEqual(closed['application_counts'], {'all': 1, 'open': 0, 'closed': 1, 'rejected': 0})
        summary, output = self.apply_decisions()
        self.assertEqual(summary, {'approved': 1, 'pending': 0, 'rejected': 0,
                                   'rechecked_applications': 1, 'auto_resolved_fields': 1})
        self.assertEqual(read_table(output / 'approved.csv')[0]['weight_t'], '50')
        self.assertEqual(read_table(output / 'operator_audit.csv'), [
            {'app_id': 'Z999', 'field': 'weight_t', 'action': 'recheck', 'value': '50'},
        ])
        self.assertEqual((self.source / 'queue.csv').read_bytes(), original_queue)

    def test_current_overload_remains_active_and_pending(self):
        field = self.fields()['weight_t']
        self.assertEqual(field['review_status'], 'active')
        self.assertTrue(field['requires_decision'])
        summary, output = self.apply_decisions()
        self.assertEqual(summary['pending'], 1)
        self.assertEqual(summary['auto_resolved_fields'], 0)
        self.assertEqual(read_table(output / 'operator_audit.csv'), [])

    def test_related_edit_resolves_overload_and_export_applies_both_changes(self):
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'wagons_count', '2')
        field = self.fields()['weight_t']
        self.assertEqual(field['review_status'], 'resolved')
        self.assertEqual(self.workspace.queue(self.source.name)['unresolved_fields'], 0)
        summary, output = self.apply_decisions()
        self.assertEqual(summary['approved'], 1)
        self.assertEqual(summary['auto_resolved_fields'], 1)
        row = read_table(output / 'approved.csv')[0]
        self.assertEqual((row['wagons_count'], row['weight_t']), ('2', '100'))
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'wagons_count', '1')
        self.assertEqual(self.fields()['weight_t']['review_status'], 'active')
        self.assertEqual(self.workspace.queue(self.source.name)['unresolved_fields'], 1)

    def test_unknown_capacity_never_clears_overload_or_shows_high_confidence(self):
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'wagon_type', 'Неизвестный')
        field = self.fields()['weight_t']
        self.assertEqual(field['review_status'], 'unavailable')
        self.assertTrue(field['requires_decision'])
        self.assertIsNone(field['assessment']['probability'])
        summary, _ = self.apply_decisions()
        self.assertEqual(summary['pending'], 1)
        self.assertEqual(summary['auto_resolved_fields'], 0)

    def test_integral_decimal_count_uses_same_profile_and_recheck(self):
        # Теперь оба этапа принимают целочисленное десятичное представление.
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'wagons_count', '1.0')
        field = self.fields()['weight_t']
        self.assertEqual(field['review_status'], 'active')
        self.assertTrue(field['current_check']['has_issue'])
        self.assertLess(field['assessment']['probability'], .05)

    def test_explicit_decision_cannot_approve_known_overload(self):
        for action, value in (('clear', ''), ('edit', '85'), ('accept', '')):
            with self.subTest(action=action):
                self.set_pending('100', candidate='90')
                self.workspace.save_decision(self.source.name, 'Z999', 'weight_t', action, value)
                field = self.fields()['weight_t']
                self.assertEqual(field['review_status'], 'active')
                self.assertTrue(field['current_check']['has_issue'])
                self.assertTrue(field['requires_decision'])
                self.assertEqual(self.workspace.queue(self.source.name, status='open')['total'], 1)
                summary, output = self.apply_decisions()
                self.assertEqual(summary['approved'], 0)
                self.assertEqual(summary['pending'], 1)
                self.assertEqual(read_table(output / 'approved.csv'), [])

    def test_explicit_rejection_wins_over_successful_recheck(self):
        self.set_pending('50')
        self.workspace.save_decision(self.source.name, 'Z999', 'weight_t', 'drop', '')
        field = self.fields()['weight_t']
        self.assertEqual(field['review_status'], 'rejected')
        self.assertEqual(self.workspace.queue(self.source.name, status='closed')['total'], 0)
        self.assertEqual(self.workspace.queue(self.source.name, status='rejected')['total'], 1)
        summary, output = self.apply_decisions()
        self.assertEqual(summary, {'approved': 0, 'pending': 0, 'rejected': 1,
                                   'rechecked_applications': 0, 'auto_resolved_fields': 0})
        self.assertEqual(read_table(output / 'operator_audit.csv')[0]['action'], 'drop')

    def test_resolve_without_references_preserves_manual_workflow(self):
        # Дата проверяется без справочников, но старый вызов resolve с тремя
        # аргументами не должен сам менять порядок принятия решений.
        self.set_pending('50')
        issue = {'app_id': 'Z999', 'field': 'planned_date', 'original': '2025-01-02',
                 'candidate': '', 'reason': 'Плановая дата раньше даты создания',
                 'rule': 'date', 'confidence': '0', 'action': 'review'}
        write_csv(self.source / 'queue.csv', AUDIT_FIELDS, [issue])
        write_csv(self.source / 'operator_decisions.csv', REVIEW_FIELDS, [
            {**issue, 'operator_action': '', 'operator_value': ''},
        ])
        summary, _ = self.apply_decisions(with_references=False)
        self.assertEqual(summary['pending'], 1)
        self.assertEqual(summary['rechecked_applications'], 0)
        self.assertEqual(summary['auto_resolved_fields'], 0)

    def test_duplicate_warning_requires_batch_context(self):
        self.set_pending('50')
        issue = {'app_id': 'Z999', 'field': 'app_id', 'original': 'Z999',
                 'candidate': '', 'reason': 'Повторный номер заявки',
                 'rule': 'duplicate', 'confidence': '0', 'action': 'review'}
        write_csv(self.source / 'queue.csv', AUDIT_FIELDS, [issue])
        write_csv(self.source / 'operator_decisions.csv', REVIEW_FIELDS, [
            {**issue, 'operator_action': '', 'operator_value': ''},
        ])
        self.assertEqual(self.fields()['app_id']['review_status'], 'unavailable')
        summary, _ = self.apply_decisions()
        self.assertEqual(summary['pending'], 1)
        self.assertEqual(summary['auto_resolved_fields'], 0)

    def test_web_resolve_command_passes_reference_directory(self):
        with patch('rail_validator.web.threading.Thread') as thread:
            self.workspace.new_job('resolve', {'source': self.source.name})
        argv = thread.call_args.kwargs['args'][1]
        self.assertEqual(argv[-2:], ['--references', str(self.workspace.data)])

    def test_partial_decision_does_not_hide_entire_application(self):
        row = application(999, weight_t='100', planned_date='2024-12-01')
        write_csv(self.source / 'pending.csv', FIELDS, [row])
        issues = read_table(self.source / 'queue.csv') + [{
            'app_id': 'Z999', 'field': 'planned_date', 'original': row['planned_date'],
            'candidate': '', 'reason': 'Плановая дата раньше даты создания',
            'rule': 'date', 'confidence': '0', 'action': 'review',
        }]
        write_csv(self.source / 'queue.csv', AUDIT_FIELDS, issues)
        write_csv(self.source / 'operator_decisions.csv', REVIEW_FIELDS, [
            {**issue, 'operator_action': '', 'operator_value': ''} for issue in issues
        ])
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'weight_t', '50')
        pending = self.workspace.queue(self.source.name, status='open')
        self.assertEqual((pending['total'], pending['total_applications'], pending['unresolved_fields']), (2, 1, 1))
        self.assertEqual({r['field'] for r in pending['rows']}, {'weight_t', 'planned_date'})
        self.assertEqual(self.workspace.queue(self.source.name, status='closed')['total'], 0)
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'planned_date', '2025-01-03')
        self.assertEqual(self.workspace.queue(self.source.name, status='open')['total'], 0)
        closed = self.workspace.queue(self.source.name, status='closed')
        self.assertEqual((closed['total'], closed['application_counts']['closed']), (2, 1))

    def test_new_unresolved_field_keeps_card_visible_like_ticket_summary(self):
        self.set_pending('50')
        write_csv(self.source / 'pending.csv', FIELDS, [application(999, contract_number='WRONG')])
        ticket = self.workspace.ticket(self.source.name, 'Z999')
        queue = self.workspace.queue(self.source.name, status='open')
        self.assertEqual(ticket['application_status'], 'open')
        self.assertEqual(queue['total_applications'], 1)
        self.assertEqual(queue['unresolved_fields'], ticket['unresolved_fields'])
        self.assertEqual(queue['rows'][0]['review_status'], 'resolved')
        # Исторический перегруз снят, но новое нарушение договора должно
        # удерживать заявку и в выгрузке, а не только в интерфейсе.
        summary, output = self.apply_decisions()
        self.assertEqual(summary, {'approved': 0, 'pending': 1, 'rejected': 0,
                                   'rechecked_applications': 1, 'auto_resolved_fields': 0})
        self.assertEqual(read_table(output / 'approved.csv'), [])
        self.assertEqual(read_table(output / 'pending.csv')[0]['contract_number'], 'WRONG')
        self.assertEqual(read_table(output / 'operator_audit.csv'), [])
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'contract_number', 'A')
        self.assertEqual(self.workspace.queue(self.source.name, status='open')['total'], 0)
        self.assertEqual(self.workspace.ticket(self.source.name, 'Z999')['application_status'], 'closed')
        summary, output = self.apply_decisions()
        self.assertEqual(summary, {'approved': 1, 'pending': 0, 'rejected': 0,
                                   'rechecked_applications': 1, 'auto_resolved_fields': 1})
        self.assertEqual(read_table(output / 'approved.csv')[0]['contract_number'], 'A')
        self.assertEqual(read_table(output / 'pending.csv'), [])
        self.assertCountEqual(read_table(output / 'operator_audit.csv'), [
            {'app_id': 'Z999', 'field': 'contract_number', 'action': 'edit', 'value': 'A'},
            {'app_id': 'Z999', 'field': 'weight_t', 'action': 'recheck', 'value': '50'},
        ])

    def test_related_manual_edit_new_date_violation_keeps_export_pending(self):
        self.set_pending('50')
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'created_at',
                                         '2025-01-03T12:00:00')
        ticket = self.workspace.ticket(self.source.name, 'Z999')
        fields = {field['name']: field for field in ticket['fields']}
        self.assertEqual(fields['weight_t']['review_status'], 'resolved')
        self.assertIsNone(fields['planned_date']['issue'])
        self.assertEqual(fields['planned_date']['review_status'], 'active')
        self.assertEqual(ticket['application_status'], 'open')
        self.assertEqual(ticket['unresolved_fields'], 1)
        summary, output = self.apply_decisions()
        self.assertEqual((summary['approved'], summary['pending'], summary['auto_resolved_fields']), (0, 1, 0))
        self.assertEqual(read_table(output / 'operator_audit.csv'), [])
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'planned_date', '2025-01-04')
        self.assertEqual(self.workspace.ticket(self.source.name, 'Z999')['application_status'], 'closed')
        summary, output = self.apply_decisions()
        self.assertEqual((summary['approved'], summary['pending'], summary['auto_resolved_fields']), (1, 0, 1))
        approved = read_table(output / 'approved.csv')[0]
        self.assertEqual((approved['created_at'], approved['planned_date']),
                         ('2025-01-03T12:00:00', '2025-01-04'))

    def test_explicit_extra_field_override_matches_ui_and_export(self):
        self.set_pending('50')
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'contract_number', 'MANUAL')
        fields = self.fields()
        self.assertEqual(fields['contract_number']['review_status'], 'active')
        self.assertFalse(fields['contract_number']['requires_decision'])
        self.assertEqual(self.workspace.ticket(self.source.name, 'Z999')['application_status'], 'closed')
        summary, output = self.apply_decisions()
        self.assertEqual((summary['approved'], summary['pending']), (1, 0))
        self.assertEqual(read_table(output / 'approved.csv')[0]['contract_number'], 'MANUAL')
        self.assertIn({'app_id': 'Z999', 'field': 'contract_number', 'action': 'edit',
                       'value': 'MANUAL'}, read_table(output / 'operator_audit.csv'))

    def test_legacy_resolve_does_not_add_nonqueued_field_gate(self):
        self.set_pending('50')
        write_csv(self.source / 'pending.csv', FIELDS, [application(999, contract_number='WRONG')])
        self.workspace.save_decision(self.source.name, 'Z999', 'weight_t', 'clear', '')
        self.assertEqual(self.workspace.ticket(self.source.name, 'Z999')['application_status'], 'open')
        summary, output = self.apply_decisions(with_references=False)
        self.assertEqual(summary, {'approved': 1, 'pending': 0, 'rejected': 0,
                                   'rechecked_applications': 0, 'auto_resolved_fields': 0})
        self.assertEqual(read_table(output / 'approved.csv')[0]['contract_number'], 'WRONG')
        self.assertEqual(read_table(output / 'operator_audit.csv'), [
            {'app_id': 'Z999', 'field': 'weight_t', 'action': 'clear', 'value': '50'},
        ])

    def test_removing_confirmation_returns_card_to_open_filter(self):
        self.workspace.save_decision(self.source.name, 'Z999', 'weight_t', 'edit', '70')
        self.assertEqual(self.workspace.queue(self.source.name, status='closed')['total'], 1)
        self.workspace.save_decision(self.source.name, 'Z999', 'weight_t', '', '')
        self.assertEqual(self.workspace.queue(self.source.name, status='closed')['total'], 0)
        self.assertEqual(self.workspace.queue(self.source.name, status='open')['total'], 1)

    def test_reprocessing_discards_old_additional_ticket_edits(self):
        self.workspace.save_ticket_field(self.source.name, 'Z999', 'wagons_count', '2')
        write_csv(self.workspace.data/'applications_raw.csv', FIELDS, [application(999, weight_t='100')])
        with contextlib.redirect_stdout(io.StringIO()):
            run_processing(self.workspace.data, self.source, self.root/'metrics'/'confidence.json', 'g3', 'train')
        with (self.source/'ticket_edits.csv').open(encoding='utf-8-sig') as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])
        self.assertEqual(self.fields()['wagons_count']['value'], '1')

    def test_downloads_mark_export_stale_after_new_decisions(self):
        result = self.workspace.output/('resolved-'+self.source.name)
        result.mkdir()
        approved = result/'approved.csv'
        write_csv(approved, FIELDS, [application(999)])
        newest = max(p.stat().st_mtime_ns for p in self.source.glob('*.csv'))
        os.utime(approved, ns=(newest+1_000_000, newest+1_000_000))
        self.assertFalse(self.workspace.downloads()['groups'][result.name]['stale'])
        self.workspace.save_decision(self.source.name, 'Z999', 'weight_t', 'edit', '50')
        decisions = self.source/'operator_decisions.csv'
        os.utime(decisions, ns=(newest+2_000_000, newest+2_000_000))
        exports = self.workspace.downloads()
        self.assertTrue(exports['groups'][result.name]['stale'])
        self.assertIn('Применить решения', exports['groups'][result.name]['stale_reason'])

    def test_reference_change_invalidates_cached_profile_and_assessments(self):
        self.assertIsNotNone(self.fields()['weight_t']['assessment']['probability'])
        write_csv(self.workspace.data / 'wagon_types.csv', ['wagon_type', 'capacity_t'], [
            {'wagon_type': 'Полувагон', 'capacity_t': '120.0'},
        ])
        after = self.fields()
        self.assertIsNone(after['weight_t']['assessment']['probability'])
        self.assertIn('справочник', after['weight_t']['assessment']['explanation'].lower())
        self.assertFalse(self.workspace.capabilities()['field_confidence'])

    def test_missing_profile_preserves_technical_field_status(self):
        self.profile_path.unlink()
        fields = self.fields()
        for field in ('app_id', 'split', 'created_at', 'channel'):
            self.assertEqual(fields[field]['assessment']['status'], 'technical')
            self.assertIsNone(fields[field]['assessment']['probability'])
        self.assertEqual(fields['weight_t']['assessment']['status'], 'unavailable')
        self.assertIsNone(fields['weight_t']['assessment']['probability'])

    def test_new_job_and_completed_process_have_human_readable_report(self):
        with patch('rail_validator.web.threading.Thread'):
            job = self.workspace.new_job('process', {'method': 'g3', 'split': 'holdout'})
        self.assertEqual(job['report']['title'], 'Обработка заявок')
        self.assertEqual(job['report']['status'], 'running')
        self.assertIn('выполняется', job['report']['summary'])
        payload = {'processed': 10, 'ready': 9, 'pending': 1, 'auto_fields': 3, 'review_fields': 2}
        process = subprocess.CompletedProcess(['unused'], 0, json.dumps(payload), '')
        with patch('rail_validator.web.subprocess.run', return_value=process):
            self.workspace._run(job['id'], ['unused'])
        completed = self.workspace.status()
        self.assertEqual(completed['status'], 'completed')
        self.assertIn('Обработка завершена', completed['report']['summary'])
        metrics = {item['label']: item['value'] for item in completed['report']['metrics']}
        self.assertEqual(metrics['Обработано заявок'], '10')
        self.assertEqual(metrics['Нужна ручная проверка'], '1')
        self.assertEqual(json.loads(completed['output']), payload)


if __name__ == '__main__':
    unittest.main()
