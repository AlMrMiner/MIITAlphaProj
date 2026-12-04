import unittest

from rail_validator.data import FIELDS
from rail_validator.recheck import recheck_fields, resolve_review


class RecheckReferences:
    def __init__(self):
        self.stations = {'488759': {'station_code': '488759', 'station_name': 'Станция', 'road': 'Дорога'}}
        self.cargo = {'1': {'cargo_code': '1', 'cargo_name': 'Песок', 'wagon_type': 'полувагон'}}
        self.clients = {
            '0000000000': {'client_name': 'Отправитель', 'role': 'оба', 'station_codes': '488759', 'contract_number': 'A'},
            '1111111117': {'client_name': 'Получатель', 'role': 'оба', 'station_codes': '488759', 'contract_number': 'B'},
        }
        self.wagons = {'цистерна': 66.0, 'полувагон': 69.5}

    def exact(self, kind, name):
        records, key = {
            'station': (self.stations, 'station_name'),
            'cargo': (self.cargo, 'cargo_name'),
            'client': (self.clients, 'client_name'),
        }[kind]
        return next((code for code, record in records.items() if record[key] == name), None)

    def fuzzy(self, kind, name):
        return None


def application(**changes):
    row = dict(zip(FIELDS, (
        'Z0029604', 'train', '2025-01-01T12:00:00', 'email', 'Отправитель', '0000000000',
        '488759', 'Станция', '488759', 'Станция', '1', 'Песок', 'полувагон', '16', '1079.7',
        '2025-01-02', 'Получатель', '1111111117', 'A',
    )))
    row.update(changes)
    return row


class RecheckTests(unittest.TestCase):
    def setUp(self):
        self.refs = RecheckReferences()
        self.weight_issue = {'field': 'weight_t', 'rule': 'kg_to_t',
                             'reason': 'Масса превышает грузоподъёмность'}

    def test_corrected_wagon_removes_historical_overload_without_changing_mass(self):
        old = recheck_fields(application(wagon_type='цистерна'), self.refs)
        self.assertTrue(old['weight_t']['has_issue'])
        current = recheck_fields(application(), self.refs, {'weight_t': self.weight_issue})
        self.assertTrue(current['weight_t']['available'])
        self.assertFalse(current['weight_t']['has_issue'])
        self.assertIn('1112', current['weight_t']['message'])
        status = resolve_review(self.weight_issue, current['weight_t'])
        self.assertEqual(status['review_status'], 'resolved')
        self.assertTrue(status['recheck_resolved'])
        self.assertFalse(status['requires_decision'])
        self.assertEqual(set(current), set(FIELDS))

    def test_current_overload_remains_active(self):
        check = recheck_fields(application(weight_t='1200'), self.refs)['weight_t']
        self.assertTrue(check['available'])
        self.assertTrue(check['has_issue'])
        status = resolve_review(self.weight_issue, check)
        self.assertEqual(status['review_status'], 'active')
        self.assertTrue(status['requires_decision'])
        self.assertFalse(status['recheck_resolved'])

    def test_incompatible_wagon_cannot_remove_historical_overload_by_higher_capacity(self):
        self.refs.cargo['1']['wagon_type'] = 'цистерна'
        checks = recheck_fields(application(), self.refs, {'weight_t': self.weight_issue})
        self.assertTrue(checks['wagon_type']['has_issue'])
        self.assertFalse(checks['weight_t']['available'])
        review = resolve_review(self.weight_issue, checks['weight_t'])
        self.assertEqual(review['review_status'], 'unavailable')
        self.assertTrue(review['requires_decision'])
        self.assertFalse(review['recheck_resolved'])

    def test_unconfirmed_cargo_wagon_match_keeps_mass_review_unresolved(self):
        checks = recheck_fields(application(cargo_code='unknown', cargo_name='Неизвестный груз'), self.refs)
        self.assertFalse(checks['wagon_type']['available'])
        self.assertFalse(checks['weight_t']['available'])
        self.assertFalse(resolve_review(self.weight_issue, checks['weight_t'])['recheck_resolved'])

    def test_known_overload_stays_active_even_with_incompatible_wagon(self):
        self.refs.cargo['1']['wagon_type'] = 'цистерна'
        checks = recheck_fields(application(weight_t='1200'), self.refs)
        self.assertTrue(checks['wagon_type']['has_issue'])
        self.assertTrue(checks['weight_t']['available'])
        self.assertTrue(checks['weight_t']['has_issue'])
        self.assertEqual(resolve_review(self.weight_issue, checks['weight_t'])['review_status'], 'active')

    def test_invalid_related_count_cannot_silently_clear_overload(self):
        for count in ('0', '-1', '1.5', 'NaN', 'abc', ''):
            with self.subTest(count=count):
                checks = recheck_fields(application(wagons_count=count), self.refs)
                self.assertTrue(checks['wagons_count']['has_issue'])
                self.assertFalse(checks['weight_t']['available'])
                status = resolve_review(self.weight_issue, checks['weight_t'])
                self.assertEqual(status['review_status'], 'unavailable')
                self.assertTrue(status['requires_decision'])
                self.assertFalse(status['recheck_resolved'])

    def test_unknown_wagon_and_unavailable_references_cannot_clear_overload(self):
        for row, refs in ((application(wagon_type='неизвестный'), self.refs), (application(), None)):
            check = recheck_fields(row, refs)['weight_t']
            self.assertFalse(check['available'])
            self.assertFalse(resolve_review(self.weight_issue, check)['recheck_resolved'])

    def test_nonpositive_or_nonfinite_reference_capacity_is_unavailable(self):
        for capacity in (0, -1, float('nan'), float('inf')):
            with self.subTest(capacity=capacity):
                self.refs.wagons['полувагон'] = capacity
                check = recheck_fields(application(), self.refs)['weight_t']
                self.assertFalse(check['available'])
                self.assertEqual(resolve_review(self.weight_issue, check)['review_status'], 'unavailable')

    def test_invalid_mass_is_a_known_failure_even_without_related_context(self):
        for value in ('0', '-1', 'NaN', 'Infinity', ''):
            with self.subTest(value=value):
                check = recheck_fields(application(weight_t=value, wagons_count='?'), None)['weight_t']
                self.assertTrue(check['available'])
                self.assertTrue(check['has_issue'])
                status = resolve_review(self.weight_issue, check, 'edit')
                self.assertEqual(status['review_status'], 'active')
                self.assertFalse(status['requires_decision'])
                self.assertFalse(status['recheck_resolved'])

    def test_integral_decimal_count_does_not_skip_real_capacity_check(self):
        # Первый обработчик использует int('2.0') и не может проверить массу.
        # Повторная проверка не должна принять отсутствие его сигнала за успех.
        check = recheck_fields(application(wagons_count='2.0', weight_t='150'), self.refs)['weight_t']
        self.assertTrue(check['available'])
        self.assertTrue(check['has_issue'])
        self.assertIn('139', check['message'])

    def test_duplicate_requires_batch_context_and_never_resolves_from_one_row(self):
        issue = {'field': 'app_id', 'rule': 'duplicate', 'reason': 'Вероятный дубликат Z1'}
        check = recheck_fields(application(), self.refs, {'app_id': issue})['app_id']
        self.assertFalse(check['available'])
        status = resolve_review(issue, check)
        self.assertEqual(status['review_status'], 'unavailable')
        self.assertTrue(status['requires_decision'])
        self.assertFalse(status['recheck_resolved'])

    def test_invalid_creation_date_does_not_clear_old_planned_date_issue(self):
        issue = {'field': 'planned_date', 'reason': 'Плановая дата раньше даты создания'}
        check = recheck_fields(application(created_at='не дата'), self.refs)['planned_date']
        self.assertFalse(check['available'])
        self.assertEqual(resolve_review(issue, check)['review_status'], 'unavailable')
        check = recheck_fields(application(created_at='2025-01-03'), self.refs)['planned_date']
        self.assertTrue(check['has_issue'])
        self.assertEqual(resolve_review(issue, check)['review_status'], 'active')

    def test_valid_date_can_be_rechecked_without_reference_files(self):
        issue = {'field': 'planned_date', 'reason': 'Плановая дата раньше даты создания'}
        check = recheck_fields(application(), None)['planned_date']
        self.assertTrue(check['available'])
        self.assertFalse(check['has_issue'])
        self.assertTrue(resolve_review(issue, check)['recheck_resolved'])

    def test_saved_decision_does_not_hide_existing_failure_or_uncertainty(self):
        bad = recheck_fields(application(weight_t='1200'), self.refs)['weight_t']
        unknown = recheck_fields(application(wagons_count='?'), self.refs)['weight_t']
        valid = recheck_fields(application(), self.refs)['weight_t']
        for decision in ('clear', 'edit', 'accept'):
            with self.subTest(decision=decision):
                self.assertEqual(resolve_review(self.weight_issue, bad, decision)['review_status'], 'active')
                self.assertEqual(resolve_review(self.weight_issue, unknown, decision)['review_status'], 'unavailable')
                confirmed = resolve_review(self.weight_issue, valid, decision)
                self.assertEqual(confirmed['review_status'], 'confirmed')
                self.assertFalse(confirmed['recheck_resolved'])
        self.assertEqual(resolve_review(self.weight_issue, bad, 'drop')['review_status'], 'rejected')
        self.assertEqual(resolve_review(self.weight_issue, valid, 'drop')['review_status'], 'rejected')

    def test_unknown_client_prevents_silent_clear_of_route_context_issue(self):
        issue = {'field': 'departure_station_code', 'rule': 'station_code_context',
                 'reason': 'Станция нетипична для клиента'}
        check = recheck_fields(application(client_name='Неизвестный', client_inn='2222222224'), self.refs,
                               {'departure_station_code': issue})['departure_station_code']
        self.assertFalse(check['available'])
        self.assertFalse(resolve_review(issue, check)['recheck_resolved'])

    def test_no_historical_or_current_issue_does_not_create_resolution(self):
        check = recheck_fields(application(), self.refs)['weight_t']
        status = resolve_review(None, check)
        self.assertEqual(status['review_status'], 'none')
        self.assertFalse(status['requires_decision'])
        self.assertFalse(status['recheck_resolved'])


if __name__ == '__main__':
    unittest.main()
