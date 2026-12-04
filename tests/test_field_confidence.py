import copy
import tempfile
import unittest
from pathlib import Path

from rail_validator.data import FIELDS
from rail_validator.engine import Engine
from rail_validator.field_confidence import (
    FieldConfidenceBuilder, load_profile, reference_digest, save_profile, score_fields,
)


class SmallReferences:
    """Минимальные согласованные справочники для проверки поведения профиля."""

    def __init__(self):
        self.stations = {'488759': {'station_code': '488759', 'station_name': 'Станция', 'road': 'Дорога'}}
        self.cargo = {'1': {'cargo_code': '1', 'cargo_name': 'Уголь', 'wagon_type': 'Полувагон'}}
        self.clients = {
            '0000000000': {'client_name': 'Отправитель', 'role': 'оба', 'station_codes': '488759', 'contract_number': 'A'},
            '1111111117': {'client_name': 'Получатель', 'role': 'оба', 'station_codes': '488759', 'contract_number': 'B'},
        }
        self.wagons = {'Полувагон': 70.0}

    def exact(self, kind, name):
        records, key = {
            'station': (self.stations, 'station_name'),
            'cargo': (self.cargo, 'cargo_name'),
            'client': (self.clients, 'client_name'),
        }[kind]
        return next((code for code, value in records.items() if value[key] == name), None)

    def fuzzy(self, kind, name):
        return None


def application(number=1, **changes):
    row = dict(zip(FIELDS, (
        f'Z{number}', 'train', '2025-01-01T12:00:00', 'email', 'Отправитель', '0000000000',
        '488759', 'Станция', '488759', 'Станция', '1', 'Уголь', 'Полувагон', '1', '50',
        '2025-01-02', 'Получатель', '1111111117', 'A',
    )))
    row.update(changes)
    return row


class FieldConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.refs = SmallReferences()

    def test_current_value_is_distinct_from_candidate_confidence_and_updates_after_edit(self):
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(60):
            row = application(number, weight_t='100') if number < 30 else application(number)
            labels = [{'app_id': row['app_id'], 'field': 'weight_t', 'correct_value': '50'}] if number < 30 else []
            builder.observe(row, labels)
        profile = builder.build(holdout_ids={'H1'})
        bad = score_fields(application(99, weight_t='100'), self.refs, profile)
        corrected = score_fields(application(99, weight_t='50'), self.refs, profile)
        self.assertLess(bad['weight_t']['probability'], 0.05)
        self.assertGreater(corrected['weight_t']['probability'], 0.95)
        self.assertLess(corrected['weight_t']['probability'], 1)
        self.assertEqual(bad['weight_t']['sample_size'], 30)
        self.assertEqual(list(bad), list(FIELDS))
        # У перегруза нет исправления, но есть отдельная оценка текущей массы.
        finding = Engine(self.refs, True).analyze(application(99, weight_t='100'))['weight_t']
        self.assertIsNone(finding.candidate)
        self.assertIsNone(Engine(self.refs, True).decisions({'weight_t': finding})['weight_t']['confidence'])

    def test_duplicate_labels_count_one_field_and_no_truth_ids_are_saved(self):
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(25):
            row = application(number, weight_t='100')
            label = {'app_id': row['app_id'], 'field': 'weight_t', 'correct_value': '50'}
            builder.observe(row, [label, dict(label)])
        profile = builder.build()
        score = score_fields(application(99, weight_t='100'), self.refs, profile)['weight_t']
        self.assertEqual(score['support'], 25)
        self.assertEqual(score['correct'], 0)
        self.assertEqual(profile['fit_applications'], 25)
        self.assertNotIn('fit_ids', profile)
        self.assertNotIn('correct_value', str(profile))

    def test_holdout_overlap_and_test_rows_are_rejected(self):
        builder = FieldConfidenceBuilder(self.refs)
        builder.observe(application(1), [])
        with self.assertRaisesRegex(ValueError, 'Holdout'):
            builder.build(holdout_ids={'Z1'})
        with self.assertRaisesRegex(ValueError, 'train'):
            builder.observe(application(2, split='test'), [])

    def test_missing_profile_and_technical_fields_never_invent_probability(self):
        missing = score_fields(application(), self.refs, None)
        self.assertEqual(set(missing), set(FIELDS))
        self.assertTrue(all(item['probability'] is None for item in missing.values()))
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(25):
            builder.observe(application(number), [])
        scores = score_fields(application(), self.refs, builder.build())
        for field in ('app_id', 'split', 'created_at', 'channel'):
            self.assertIsNone(scores[field]['probability'])
            self.assertEqual(scores[field]['status'], 'technical')

    def test_unseen_signal_and_insufficient_support_do_not_use_high_global_prior(self):
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(50):
            builder.observe(application(number), [])
        builder.observe(application(51, weight_t='100'), [
            {'field': 'weight_t', 'correct_value': '50'},
        ])
        profile = builder.build()
        unsupported = score_fields(application(99, weight_t='bad'), self.refs, profile)['weight_t']
        rare = score_fields(application(99, weight_t='100'), self.refs, profile)['weight_t']
        self.assertIsNone(unsupported['probability'])
        self.assertIsNone(rare['probability'])
        self.assertEqual(rare['sample_size'], 1)

    def test_unknown_channel_falls_back_only_to_same_signal(self):
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(25):
            builder.observe(application(number), [])
        score = score_fields(application(99, channel='API'), self.refs, builder.build())['weight_t']
        self.assertEqual(score['sample_size'], 25)
        self.assertIsNone(score['group']['channel'])
        self.assertGreater(score['probability'], 0.95)

    def test_invalid_channel_support_uses_valid_same_signal_aggregate(self):
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(25):
            builder.observe(application(number), [])
        profile = builder.build()
        profile['fields']['weight_t']['groups']['no_finding']['channels']['email']['total'] = 'invalid'
        score = score_fields(application(), self.refs, profile)['weight_t']
        self.assertEqual(score['sample_size'], 25)
        self.assertIsNone(score['group']['channel'])
        self.assertGreater(score['probability'], 0.95)

    def test_reference_version_mismatch_blocks_stale_probability(self):
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(25):
            builder.observe(application(number), [])
        profile = builder.build()
        changed = copy.deepcopy(self.refs)
        changed.wagons['Полувагон'] = 120.0
        self.assertNotEqual(reference_digest(self.refs), reference_digest(changed))
        result = score_fields(application(), changed, profile)
        self.assertIsNone(result['weight_t']['probability'])
        self.assertIn('Справочники изменились', result['weight_t']['explanation'])

    def test_profile_roundtrip_preserves_probabilities(self):
        builder = FieldConfidenceBuilder(self.refs)
        for number in range(25):
            builder.observe(application(number), [])
        profile = builder.build()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'field_confidence.json'
            save_profile(profile, path)
            loaded = load_profile(path)
        self.assertEqual(score_fields(application(), self.refs, profile),
                         score_fields(application(), self.refs, loaded))


if __name__ == '__main__':
    unittest.main()
