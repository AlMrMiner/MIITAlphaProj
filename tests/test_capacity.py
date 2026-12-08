import json
import tempfile
import unittest
from pathlib import Path
from rail_validator.capacity import check_capacity, post_auto_capacity_issue, load_rule_confidence, CAPACITY_POLICY
from rail_validator.engine import Engine
from rail_validator.recheck import recheck_fields, review_application
from rail_validator.field_confidence import FieldConfidenceBuilder, score_fields
from test_recheck import RecheckReferences, application


class CapacityPolicyTests(unittest.TestCase):
    def setUp(self):
        self.refs = RecheckReferences()
        self.refs.wagons['полувагон'] = 100.0

    def test_inclusive_limit_consistent_in_baseline_g3_and_recheck(self):
        for weight, violation in [('1000', False), ('1014.9999', False), ('1015', False), ('1015,00', False), ('1015.0001', True)]:
            row = application(weight_t=weight, wagons_count='10.0')
            with self.subTest(weight=weight):
                self.assertEqual(check_capacity(weight, '10', '100').overloaded, violation)
                for advanced in (False, True):
                    self.assertEqual('weight_t' in Engine(self.refs, advanced).analyze(row), violation)
                check = recheck_fields(row, self.refs)['weight_t']
                self.assertEqual(check['has_issue'], violation)
                self.assertIn('1015', check['message'])
                self.assertIn('1,5%', check['message'])

    def test_kg_to_t_uses_tolerance_and_does_not_invent_weight(self):
        for weight, expected in [('1015000','1015.0'), ('1015001',None), ('1016',None), ('100000',None)]:
            row = application(weight_t=weight, wagons_count='10')
            finding = Engine(self.refs, True).analyze(row)['weight_t']
            self.assertEqual(finding.candidate, expected)

    def test_post_auto_gate_catches_lower_capacity(self):
        raw = application(wagon_type='полувагон', wagons_count='1', weight_t='90')
        self.refs.cargo['1']['wagon_type'] = 'цистерна'
        self.assertIsNone(post_auto_capacity_issue(raw, self.refs))
        current = dict(raw, wagon_type='цистерна')
        issue = post_auto_capacity_issue(current, self.refs)
        self.assertIsNotNone(issue)
        self.assertEqual(issue['rule'], 'capacity_after_correction')
        self.assertIsNone(issue['candidate'])
        review = review_application({'weight_t': issue}, recheck_fields(current, self.refs),
                                    {'weight_t': {'operator_action': 'clear'}}, {})
        self.assertEqual(review['status'], 'open')

    def test_old_rule_calibration_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'confidence.json'
            path.write_text(json.dumps({'kg_to_t': .99}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'устарела'):
                load_rule_confidence(path)
            path.write_text(json.dumps({'kg_to_t': .99, '__capacity_policy__': CAPACITY_POLICY}), encoding='utf-8')
            self.assertEqual(load_rule_confidence(path), {'kg_to_t': .99})

    def test_old_profile_does_not_reuse_estimates(self):
        builder = FieldConfidenceBuilder(self.refs)
        for n in range(25):
            builder.observe(application(app_id=f'X{n}', weight_t='1015', wagons_count='10'), [])
        profile = builder.build()
        profile['version'] = 1
        self.assertIsNone(score_fields(application(weight_t='1015', wagons_count='10'), self.refs, profile)['weight_t']['probability'])

    def test_batch_and_export_hold_post_auto_overload_until_corrected(self):
        import contextlib
        import io
        from rail_validator.data import FIELDS
        from rail_validator.evaluate import write_csv
        from rail_validator.process import run_processing, resolve
        from rail_validator.reference import read_table
        from rail_validator.web import Workspace
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ws = Workspace(root)
            write_csv(ws.data/'stations.csv', [{'station_code':'488759','station_name':'Станция','road':'Дорога'}], ['station_code','station_name','road'])
            write_csv(ws.data/'clients.csv', [{'inn':'0000000000','client_name':'Отправитель','role':'оба','station_codes':'488759','contract_number':'A'}, {'inn':'1111111117','client_name':'Получатель','role':'оба','station_codes':'488759','contract_number':'B'}], ['inn','client_name','role','station_codes','contract_number'])
            write_csv(ws.data/'cargo.csv', [{'cargo_code':'1','cargo_name':'Песок','wagon_type':'цистерна'}], ['cargo_code','cargo_name','wagon_type'])
            write_csv(ws.data/'wagon_types.csv', [{'wagon_type':'полувагон','capacity_t':'70'},{'wagon_type':'цистерна','capacity_t':'66'}], ['wagon_type','capacity_t'])
            row = application(wagons_count='1', weight_t='69')
            write_csv(ws.data/'applications_raw.csv', [row], FIELDS)
            conf = root/'confidence.json'
            conf.write_text(json.dumps({'wagon_by_cargo': .99, '__capacity_policy__': CAPACITY_POLICY}))
            source = ws.output/'demo-g3-train'
            with contextlib.redirect_stdout(io.StringIO()):
                run_processing(ws.data, source, conf, 'g3', 'train')
            self.assertEqual(read_table(source/'ready.csv'), [])
            self.assertEqual(read_table(source/'pending.csv')[0]['wagon_type'], 'цистерна')
            self.assertEqual(read_table(source/'queue.csv')[0]['rule'], 'capacity_after_correction')
            ws.save_decision(source.name, row['app_id'], 'weight_t', 'clear', '')
            out = ws.output/'resolved-demo-g3-train'
            with contextlib.redirect_stdout(io.StringIO()):
                resolve(source, source/'operator_decisions.csv', out, ws.data)
            self.assertEqual(read_table(out/'approved.csv'), [])
            ws.save_ticket_field(source.name, row['app_id'], 'weight_t', '66.99')
            with contextlib.redirect_stdout(io.StringIO()):
                resolve(source, source/'operator_decisions.csv', out, ws.data)
            self.assertEqual(read_table(out/'approved.csv')[0]['weight_t'], '66.99')
            self.assertEqual(read_table(out/'pending.csv'), [])
