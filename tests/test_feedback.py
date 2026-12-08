import json
import tempfile
import unittest
from pathlib import Path
from rail_validator.web import Workspace
from rail_validator.data import FIELDS
from rail_validator.evaluate import write_csv
from rail_validator.process import AUDIT_FIELDS, REVIEW_FIELDS
from rail_validator.capacity import CAPACITY_POLICY
from test_recheck import application


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.ws = Workspace(directory.name)
        self.source = self.ws.output/'demo-ml-holdout'
        self.source.mkdir()
        self.row = application(app_id='Z001')
        self.audit = {'app_id':'Z001','field':'cargo_name','original':'Азотка','candidate':'Песок',
                      'reason':'Название не совпадает со справочником','rule':'cargo_name_by_code','confidence':.99,'action':'auto'}
        write_csv(self.source/'ready.csv', [self.row], FIELDS)
        write_csv(self.source/'pending.csv', [], FIELDS)
        write_csv(self.source/'audit.csv', [self.audit], AUDIT_FIELDS)
        write_csv(self.source/'queue.csv', [], AUDIT_FIELDS)
        write_csv(self.source/'operator_decisions.csv', [], REVIEW_FIELDS)
        self.summary = {'run_id':'first','capacity_policy':CAPACITY_POLICY,'method':'ml','split':'holdout'}
        (self.source/'summary.json').write_text(json.dumps(self.summary), encoding='utf-8')
        self.snapshot = self.ws.feedback_application(self.source.name, 'Z001')
        self.payload = {'source':self.source.name,'app_id':'Z001','snapshot':self.snapshot['snapshot'],
                        'field':'cargo_name','kind':'wrong_auto','employee':'Тест','reason':'Груз определён неверно',
                        'evidence':'Документ № 1','expected':'Удобрения азотные'}

    def test_ready_application_feedback_persists_separately_and_has_evidence(self):
        original = (self.source/'ready.csv').read_bytes()
        result = self.ws.record_feedback(self.payload)
        self.assertEqual(result['status'], 'pending_review')
        self.assertEqual((self.source/'ready.csv').read_bytes(), original)
        self.assertIn('feedback/feedback.json', self.ws.downloads()['files'])
        record = json.loads((self.ws.output/'feedback'/'feedback.json').read_text(encoding='utf-8'))[0]
        self.assertEqual(record['application']['audit']['cargo_name']['original'],'Азотка')
        self.assertEqual(record['proposed_correct_value'],'Удобрения азотные')
        self.assertEqual(record['application']['run_id'],'first')

    def test_changed_run_cannot_save_stale_feedback(self):
        (self.source/'summary.json').write_text(json.dumps({**self.summary, 'run_id':'second'}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'изменилась'):
            self.ws.record_feedback(self.payload)

    def test_requires_evidence_and_known_source(self):
        with self.assertRaises(ValueError):
            self.ws.record_feedback({**self.payload,'evidence':''})
        with self.assertRaises(ValueError):
            self.ws.record_feedback({**self.payload,'source':'../invalid'})

    def test_pending_snapshot_contains_manual_decision(self):
        write_csv(self.source/'ready.csv', [], FIELDS)
        write_csv(self.source/'pending.csv', [self.row], FIELDS)
        finding = {**self.audit, 'action':'review'}
        write_csv(self.source/'queue.csv', [finding], AUDIT_FIELDS)
        write_csv(self.source/'operator_decisions.csv', [{**finding,'operator_action':'edit','operator_value':'Удобрения'}], REVIEW_FIELDS)
        snapshot = self.ws.feedback_application(self.source.name,'Z001')
        self.assertEqual(snapshot['initial_status'],'pending')
        self.assertEqual(snapshot['current']['cargo_name'],'Удобрения')
        self.assertEqual(snapshot['first_pass']['cargo_name'],'Песок')
