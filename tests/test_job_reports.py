import json
import unittest
from pathlib import Path

from rail_validator.job_reports import build_job_report


class JobReportTests(unittest.TestCase):
    def test_inspect_reports_counts_and_empty_values(self):
        report = build_job_report('inspect', 'completed', json.dumps({
            'rows': 150347, 'splits': {'train': 90194, 'test': 60153},
            'channels': {'API': 14848}, 'blank_fields': {}, 'repeated_ids': 0,
        }))
        metrics = {item['label']: item['value'] for item in report['metrics']}
        self.assertEqual(metrics['Заявок в файле'], '150 347')
        self.assertEqual(metrics['Пустых значений'], '0')
        self.assertEqual(len(report['tables']), 2)
        self.assertIn('не подтверждает', report['notes'][0])

    def test_evaluation_uses_real_metrics_and_separates_units(self):
        metrics = Path(__file__).resolve().parents[1] / 'metrics' / 'ml_comparison.json'
        stdout = 'Загружаем данные…\n{"progress": 0.5}\n' + metrics.read_text(encoding='utf-8') + '\nГотово.'
        report = build_job_report('evaluate-ml', 'completed', stdout)
        rows = {row['metric']: row for row in report['tables'][0]['rows']}
        self.assertEqual(rows['Точность автоисправлений']['g3'], '99,14 %')
        self.assertEqual(rows['Заявок в ручной очереди']['ml'], '466')
        self.assertEqual(rows['Автоматически изменённых полей']['g3'], '3 482')
        self.assertIn('строкам разметки', report['tables'][1]['title'])
        outcomes = {row['metric']: row for row in report['tables'][1]['rows']}
        self.assertEqual(outcomes['Исправлено верно']['g3'], '3 477')
        self.assertTrue(any('до ручной обработки' in note for note in report['notes']))

    def test_missing_metrics_are_not_reported_as_zero(self):
        report = build_job_report('evaluate', 'completed', json.dumps({
            'methods': {'baseline': {'precision': 0.9}, 'g3': {'precision': 0.99, 'recall': 0.95}},
        }))
        rows = {row['metric']: row for row in report['tables'][0]['rows']}
        self.assertEqual(rows['Полнота обнаружения ошибок']['baseline'], '—')
        self.assertNotIn('Автоматически изменённых полей', rows)
        self.assertEqual(report['metrics'], [])

    def test_no_auto_corrections_has_no_precision_percentage(self):
        report = build_job_report('evaluate', 'completed', json.dumps({
            'methods': {'baseline': {'auto_fields': 0, 'auto_precision': 0}},
        }))
        row = next(row for row in report['tables'][0]['rows'] if row['metric'] == 'Точность автоисправлений')
        self.assertEqual(row['baseline'], 'Нет автоисправлений')

    def test_last_complete_summary_wins_among_equal_candidates(self):
        first = {'processed': 3, 'pending': 1, 'ready': 2}
        last = {'processed': 5, 'pending': 2, 'ready': 3}
        report = build_job_report('process', 'completed', json.dumps(first) + '\n' + json.dumps(last))
        self.assertEqual(report['metrics'][0]['value'], '5')

    def test_failed_job_does_not_display_partial_success_counts(self):
        report = build_job_report('process', 'failed', '{"processed": 18039}',
                                 'Traceback (most recent call last):\nFileNotFoundError: [Errno 2] No such file or directory: \'D:\\RailwayProject\\data\\cargo.csv\'')
        self.assertEqual(report['metrics'], [])
        self.assertIn('cargo.csv', report['error'])
        self.assertNotIn('Traceback', report['error'])

    def test_dependency_error_is_actionable(self):
        report = build_job_report('train-ml', 'failed', stderr="ModuleNotFoundError: No module named 'sklearn'")
        self.assertIn('requirements-ml.txt', report['error'])

    def test_missing_or_malformed_output_is_explicit(self):
        for stdout in ('', 'not JSON', '{"processed":', '{"other": 100}', '{"methods": {broken'):
            with self.subTest(stdout=stdout):
                report = build_job_report('process', 'completed', stdout)
                self.assertEqual(report['metrics'], [])
                self.assertIn('не удалось', report['summary'])

    def test_training_threshold_is_not_called_accuracy(self):
        report = build_job_report('train-ml', 'completed', json.dumps({
            'training_candidates': 11549, 'calibration_candidates': 2762,
            'probability_threshold': 0.115641, 'calibration_lower_precision_bound': 0.991963,
            'holdout_used_for_training': False,
            'field_confidence': {'fit_applications': 72155, 'supported_fields': ['weight_t', 'planned_date']},
        }))
        metrics = {item['label']: item for item in report['metrics']}
        threshold = metrics['Порог оценки кандидата']
        self.assertEqual(threshold['value'], '11,56 %')
        self.assertIn('не требуемая точность', threshold['detail'])
        self.assertEqual(metrics['Полей с оценкой достоверности']['value'], '2')
        self.assertTrue(any('исходного поля' in note for note in report['notes']))
        self.assertTrue(any('не использовалась' in note for note in report['notes']))

    def test_disabled_auto_threshold_is_not_displayed_above_100_percent(self):
        report = build_job_report('train-ml', 'completed', '{"training_candidates": 10, "probability_threshold": 1.01}')
        self.assertTrue(any('все кандидаты оператору' in note for note in report['notes']))
        self.assertFalse(any('101' in metric['value'] for metric in report['metrics']))

    def test_resolution_counts_include_previously_ready_applications(self):
        report = build_job_report('resolve', 'completed', '{"approved": 17000, "pending": 3, "rejected": 2}')
        self.assertEqual(report['metrics'][0]['value'], '17 000')
        self.assertIn('ещё до ручной проверки', report['metrics'][0]['detail'])
        self.assertTrue(any('все замечания' in note for note in report['notes']))

    def test_running_job_has_no_early_metrics(self):
        report = build_job_report('process', 'running', '{"processed": 150347}')
        self.assertEqual(report['metrics'], [])
        self.assertIn('выполняется', report['summary'])

    def test_unknown_command_and_invalid_values_are_safe(self):
        report = build_job_report('custom', 'completed', '{"result": 12}')
        self.assertIn('завершилась', report['summary'])
        invalid = build_job_report('process', 'completed', '{"processed": true, "ready": -1, "pending": null}')
        self.assertTrue(all(metric['value'] == '—' for metric in invalid['metrics']))


if __name__ == '__main__':
    unittest.main()
