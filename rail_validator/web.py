"""Локальная панель управления пакетной обработкой и очередью оператора."""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import threading
import uuid
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .validation import parse_date
from .data import FIELDS
from .process import REVIEW_FIELDS, TICKET_EDIT_FIELDS
from .reference import read_table
from .reference import References
from .field_confidence import load_profile, reference_digest, score_fields
from .job_reports import build_job_report
from .web_ui import HTML
from .recheck import recheck_fields, review_application
from .capacity import CAPACITY_POLICY, load_rule_confidence
from .feedback import application_snapshot, save_feedback

DATA_FILES = ('applications_raw.csv', 'labels_train.csv', 'stations.csv', 'cargo.csv', 'clients.csv', 'wagon_types.csv')
JOBS = ('inspect', 'evaluate', 'train-ml', 'evaluate-ml', 'process', 'resolve')
MAX_UPLOAD = 100 * 1024 * 1024
REFERENCE_FILES = ('stations.csv', 'cargo.csv', 'clients.csv', 'wagon_types.csv')
FIELD_LABELS = dict(zip(FIELDS, (
    'Номер заявки', 'Выборка', 'Дата создания', 'Канал поступления',
    'Грузоотправитель', 'ИНН отправителя', 'Код станции отправления',
    'Станция отправления', 'Код станции назначения', 'Станция назначения',
    'Код груза', 'Наименование груза', 'Тип вагона', 'Количество вагонов',
    'Масса, т', 'Плановая дата', 'Грузополучатель', 'ИНН получателя', 'Номер договора',
)))
DECISION_LABELS = {'': 'Ожидает решения', 'accept': 'Принять предложение',
                   'edit': 'Изменено вручную', 'clear': 'Оставить исходное',
                   'drop': 'Отклонить заявку'}


def probability(value):
    """Не передавать NaN и произвольные строки в браузер как вероятности."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and 0 <= result <= 1 else None


def saved_values(row, issues, decisions, edits):
    """Одна текущая строка для карточки и списка очереди."""
    effective = dict(row)
    for field, decision in decisions.items():
        action = decision.get('operator_action', '')
        if action == 'edit':
            effective[field] = decision.get('operator_value', '')
        elif action == 'accept' and issues.get(field, {}).get('candidate'):
            effective[field] = issues[field]['candidate']
    effective.update(edits)
    return effective


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.data = self.root / 'data'
        self.output = self.root / 'output'
        self.data.mkdir(exist_ok=True)
        self.output.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.job = None
        self.generation = 0
        self._references = None
        self._reference_stamp = None
        self._reference_digest = None
        self._profiles = {}

    def _get_references(self):
        paths = [self.data/name for name in REFERENCE_FILES]
        if not all(p.is_file() for p in paths):
            return None
        stamp = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
        with self.lock:
            if stamp != self._reference_stamp:
                self._references = References(self.data)
                self._reference_digest = reference_digest(self._references)
                self._reference_stamp = stamp
            return self._references

    def _get_profile(self, source=None):
        """Загружать только агрегаты; разметка при открытии карточки не читается."""
        refs = self._get_references()
        if refs is None:
            return None, 'Для оценки достоверности загрузите все четыре справочника.'
        snapshots = [source/'field_confidence.json'] if source is not None else []
        generated = [self.output/name/'field_confidence.json' for name in ('eval', 'eval-ml', 'ml')]
        generated = sorted((p for p in generated if p.is_file()),
                           key=lambda p: p.stat().st_mtime_ns, reverse=True)
        paths = snapshots + generated + [self.root/'metrics'/'field_confidence.json']
        invalid = False
        for path in paths:
            if not path.is_file():
                continue
            try:
                stamp = (path.stat().st_mtime_ns, path.stat().st_size)
                cached = self._profiles.get(path)
                if not cached or cached[0] != stamp:
                    cached = (stamp, load_profile(path))
                    self._profiles[path] = cached
                profile = cached[1]
                if profile.get('reference_digest') != self._reference_digest:
                    invalid = True
                    continue
                return profile, 'Оценки рассчитаны по размеченной обучающей части; holdout исключён.'
            except (OSError, ValueError, KeyError, TypeError):
                invalid = True
        if invalid:
            return None, 'Профиль оценок устарел, не соответствует справочникам или повреждён. Выполните «Оценить baseline и Г3».'
        return None, 'Выполните «Оценить baseline и Г3» или «Обучить ML», чтобы рассчитать достоверность полей.'

    def _confidence_path(self):
        for path in (self.output/'eval'/'confidence.json', self.output/'eval-ml'/'confidence.json',
                     self.root/'metrics'/'confidence.json'):
            if path.is_file():
                try:
                    load_rule_confidence(path)
                    return path
                except (OSError, ValueError, TypeError):
                    continue
        return None

    def _model_current(self):
        directory = self.output/'ml'
        try:
            training = json.loads((directory/'training.json').read_text(encoding='utf-8'))
            return (directory/'model.joblib').is_file() and training.get('capacity_policy') == CAPACITY_POLICY
        except (OSError, ValueError, AttributeError):
            return False

    def capabilities(self):
        try:
            profile, message = self._get_profile()
        except (OSError, ValueError, KeyError, TypeError):
            profile, message = None, 'Проверьте структуру загруженных справочников.'
        return {
            'model': self._model_current(),
            'rule_confidence': self._confidence_path() is not None,
            'field_confidence': profile is not None,
            'field_confidence_status': message,
            'missing_data': [name for name in DATA_FILES if not (self.data/name).is_file()],
            'labels': (self.data/'labels_train.csv').is_file(),
        }

    def new_job(self, command, options):
        if command not in JOBS:
            raise ValueError('Неизвестная команда')
        method = options.get('method', 'g3')
        split = options.get('split', 'holdout')
        if method not in ('baseline', 'g3', 'ml') or split not in ('holdout', 'train', 'test', 'all'):
            raise ValueError('Недопустимый метод или выборка')
        argv = [sys.executable, '-m', 'rail_validator', command]
        if command == 'inspect':
            argv += [str(self.data/'applications_raw.csv')]
        elif command in ('evaluate', 'train-ml', 'evaluate-ml'):
            dirs = {'evaluate': 'eval', 'train-ml': 'ml', 'evaluate-ml': 'eval-ml'}
            argv += [str(self.data), '--output', str(self.output/dirs[command])]
            if command == 'evaluate-ml':
                argv += ['--model', str(self.output/'ml'/'model.joblib')]
        elif command == 'process':
            argv += [str(self.data), '--method', method, '--split', split,
                     '--output', str(self.output/f'demo-{method}-{split}')]
            if method == 'g3':
                confidence = self._confidence_path()
                if confidence is None:
                    raise ValueError('Сначала выполните оценку Г3 для текущей проверки грузоподъёмности')
                argv += ['--confidence', str(confidence)]
            elif method == 'ml':
                model = self.output/'ml'/'model.joblib'
                if not self._model_current():
                    raise ValueError('Сначала обучите ML-модель для текущей проверки грузоподъёмности')
                argv += ['--model', str(model)]
        elif command == 'resolve':
            source = self.resolve_source(options.get('source', ''))
            decisions = source/'operator_decisions.csv'
            if not decisions.is_file():
                raise ValueError('Не найдены решения оператора')
            argv += [str(source), '--decisions', str(decisions),
                     '--output', str(self.output/('resolved-'+source.name))]
            if all((self.data/name).is_file() for name in REFERENCE_FILES):
                argv += ['--references', str(self.data)]
        with self.lock:
            if self.job and self.job['status'] == 'running':
                raise ValueError('Другая задача ещё выполняется')
            self.generation += 1
            number = self.generation
            self.job = {'id': number, 'command': command, 'status': 'running', 'output': '',
                        'started': datetime.now().isoformat(timespec='seconds'),
                        'context': {'method': method, 'split': split, 'source': options.get('source', '')},
                        'report': build_job_report(command, 'running', context=options)}
        threading.Thread(target=self._run, args=(number, argv), daemon=True).start()
        return self.job.copy()

    def _run(self, number, argv):
        try:
            process = subprocess.run(argv, cwd=Path(__file__).resolve().parent.parent, capture_output=True, text=True,
                                     encoding='utf-8', errors='replace', timeout=1200)
            output = (process.stdout + '\n' + process.stderr).strip()[-50000:]
            status = 'completed' if process.returncode == 0 else 'failed'
            stdout, stderr = process.stdout, process.stderr
        except Exception as exc:
            status, output = 'failed', f'{type(exc).__name__}: {exc}'
            stdout, stderr = '', output
        with self.lock:
            if self.job and self.job['id'] == number:
                report = build_job_report(self.job['command'], status, stdout, stderr,
                                          context=self.job.get('context'))
                self.job.update(status=status, output=output, report=report,
                                finished=datetime.now().isoformat(timespec='seconds'))

    def status(self):
        with self.lock:
            return dict(self.job) if self.job else None

    def sources(self):
        result = []
        for directory in sorted(self.output.iterdir()):
            if not (directory.name == 'demo' or directory.name.startswith('demo-')):
                continue
            if directory.is_dir() and (directory/'queue.csv').exists():
                result.append(directory.name)
        return result

    def resolve_source(self, name):
        if name not in self.sources():
            raise ValueError('Неизвестный набор результатов обработки')
        return self.output/name

    def _current_checks(self, row, historical):
        try:
            references = self._get_references()
        except (OSError, ValueError, KeyError, TypeError):
            references = None
        return recheck_fields(row, references, historical)

    def queue(self, name, query='', page=1, status='all'):
        if status not in ('all', 'open', 'closed', 'rejected'):
            raise ValueError('Неизвестный фильтр состояния заявок')
        p = self.resolve_source(name)
        rows = read_table(p/'queue.csv')
        edits = {(r['app_id'], r['field']): r for r in read_table(p/'operator_decisions.csv')}
        applications = {r['app_id']: r for r in read_table(p/'pending.csv')} if (p/'pending.csv').is_file() else {}
        additional = {}
        if (p/'ticket_edits.csv').is_file():
            for edit in read_table(p/'ticket_edits.csv'):
                additional.setdefault(edit['app_id'], {})[edit['field']] = edit['value']
        grouped = {}
        for issue in rows:
            grouped.setdefault(issue['app_id'], {})[issue['field']] = issue
        effective_rows, checks, reviews = {}, {}, {}
        for app_id, issues in grouped.items():
            decisions = {field: edits.get((app_id, field), {}) for field in issues}
            if app_id in applications:
                effective = saved_values(applications[app_id], issues, decisions, additional.get(app_id, {}))
                effective_rows[app_id] = effective
                checks[app_id] = self._current_checks(effective, issues)
            reviews[app_id] = review_application(issues, checks.get(app_id, {}), decisions,
                                                 additional.get(app_id, {}))
        counts = dict.fromkeys(('all', 'open', 'closed', 'rejected'), 0)
        counts['all'] = len(reviews)
        for review in reviews.values():
            counts[review['status']] += 1
        result = []
        for r in rows:
            application_review = reviews[r['app_id']]
            if status != 'all' and application_review['status'] != status:
                continue
            score = probability(r.get('confidence')) if r.get('candidate') else None
            r['confidence_display'] = '—' if score is None else f'{score*100:.1f}%'
            ed = edits.get((r['app_id'], r['field']), {})
            r['operator_action'] = ed.get('operator_action', '')
            r['operator_value'] = ed.get('operator_value', '')
            r['field_label'] = FIELD_LABELS.get(r['field'], r['field'])
            r['decision_label'] = DECISION_LABELS.get(r['operator_action'], r['operator_action'])
            fallback_value = (r['operator_value'] if r['operator_action'] == 'edit'
                                  else r['candidate'] if r['operator_action'] == 'accept'
                                  else r['original'])
            r['current_value'] = effective_rows.get(r['app_id'], {}).get(r['field'], fallback_value)
            r['current_display'] = (format_date_display(r['current_value'])
                                    if r['field'] in ('planned_date', 'created_at') else r['current_value'])
            check = checks.get(r['app_id'], {}).get(r['field'], {
                'available': False, 'has_issue': None, 'message': 'Текущая проверка недоступна.'})
            r.update(application_review['fields'][r['field']])
            r['current_reason'] = r['review_message']
            r['current_check'] = check
            r['application_status'] = application_review['status']
            r['application_rejected'] = application_review['rejected']
            if r['application_rejected']:
                r['requires_decision'] = False
            if query and query.casefold() not in ' '.join(str(v) for v in r.values()).casefold():
                continue
            if r['field'] in ('planned_date','created_at'):
                r['original_display'] = format_date_display(r['original'])
                r['candidate_display'] = format_date_display(r['candidate']) if r['candidate'] else ''
                r['operator_value_display'] = format_date_display(r['operator_value']) if r['operator_value'] else ''
            result.append(r)
        per_page = 50
        page = max(1, min(page, max(1, (len(result)+per_page-1)//per_page)))
        visible_ids = {r['app_id'] for r in result}
        return {'total': len(result), 'total_applications': len(visible_ids),
                'unresolved_fields': sum(reviews[app_id]['unresolved_fields'] for app_id in visible_ids),
                'status': status, 'application_counts': counts,
                'page': page, 'pages': max(1, (len(result)+per_page-1)//per_page),
                'rows': result[(page-1)*per_page:page*per_page]}

    def ticket(self, name, app_id):
        p = self.resolve_source(name)
        row = next((r for r in read_table(p/'pending.csv') if r['app_id'] == app_id), None)
        if row is None:
            raise ValueError('Заявка не найдена в очереди')
        queue = {r['field']: r for r in read_table(p/'queue.csv') if r['app_id'] == app_id}
        decisions = {r['field']: r for r in read_table(p/'operator_decisions.csv') if r['app_id'] == app_id}
        edits = {r['field']: r['value'] for r in read_table(p/'ticket_edits.csv') if r['app_id'] == app_id} if (p/'ticket_edits.csv').exists() else {}
        effective = saved_values(row, queue, decisions, edits)
        current_checks = self._current_checks(effective, queue)
        application_review = review_application(queue, current_checks, decisions, edits)
        try:
            profile, profile_message = self._get_profile(p)
            references = self._get_references()
            assessments = score_fields(effective, references, profile)
            if profile is None:
                for item in assessments.values():
                    if item.get('status') != 'technical':
                        item.update(reason=profile_message, explanation=profile_message)
        except (OSError, ValueError, KeyError, TypeError):
            assessments = {}
            profile_message = 'Не удалось оценить поля: проверьте справочники и повторите оценку методов.'
        audit_file = p/'audit.csv'
        audit = {r['field']: r for r in read_table(audit_file) if r['app_id'] == app_id} if audit_file.is_file() else {}
        fields = []
        for field in FIELDS:
            assessment = assessments.get(field, {'probability': None, 'status': 'unavailable',
                'label': 'Нет оценки', 'reason': profile_message, 'source': 'unavailable'})
            assessment = {**assessment, 'sample_size': assessment.get('sample_size', assessment.get('support')),
                          'explanation': assessment.get('explanation', assessment.get('reason', profile_message))}
            issue = queue.get(field)
            candidate = issue.get('candidate', '') if issue else ''
            action = decisions.get(field, {}).get('operator_action', '')
            current_check = current_checks[field]
            review = application_review['fields'][field]
            signature = (assessment.get('group') or {}).get('validation')
            disagrees = (signature is not None and current_check['available']
                         and (signature != 'no_finding') != current_check['has_issue'])
            if assessment.get('probability') is not None and (not current_check['available'] or disagrees):
                explanation = ('Для текущего результата проверки нет согласованной статистической оценки. '
                               + current_check['message'] if disagrees else current_check['message'])
                assessment = {**assessment, 'probability': None, 'status': 'unavailable',
                    'label': 'Нет оценки', 'sample_size': None, 'support': None,
                    'lower_bound': None, 'upper_bound': None, 'source': 'Текущая проверка',
                    'reason': explanation, 'explanation': explanation, 'group': None}
            fields.append({
                'name': field, 'label': FIELD_LABELS.get(field, field), 'original': row[field],
                'raw': audit.get(field, {}).get('original', row[field]),
                'display': format_date_display(row[field]) if field in ('planned_date','created_at') else row[field],
                'value': effective[field], 'issue': issue, 'decision': action,
                'decision_label': DECISION_LABELS.get(action, action) if issue else ('Изменено вручную' if field in edits else ''),
                'candidate': candidate,
                'candidate_confidence': probability(issue.get('confidence')) if candidate else None,
                'candidate_context_changed': effective != row,
                'assessment': assessment, 'editable': field not in ('app_id', 'split'),
                'current_check': current_check,
                'saved': bool(action or field in edits),
                'auto_corrected': audit.get(field, {}).get('action') == 'auto',
                **review,
            })
        return {'app_id': app_id, 'source': name, 'fields': fields,
                'assessment_message': profile_message,
                'unresolved_fields': application_review['unresolved_fields'],
                'application_status': application_review['status'],
                'rejected': application_review['rejected']}

    def save_ticket_field(self, name, app_id, field, value):
        if field not in FIELDS or field in ('app_id','split'):
            raise ValueError('Поле не подлежит редактированию')
        if not isinstance(value,str) or not value.strip():
            raise ValueError('Укажите непустое значение')
        p=self.resolve_source(name)
        with self.lock:
            if self.job and self.job['status']=='running':
                raise ValueError('Дождитесь завершения обработки')
            source=next((r for r in read_table(p/'pending.csv') if r['app_id']==app_id),None)
            if source is None:raise ValueError('Заявка не найдена в очереди')
            if field == 'planned_date':
                dt=parse_date(value)
                if dt is None:raise ValueError('Неверная плановая дата')
                value=dt.isoformat()
            if field == 'created_at':
                try: value=datetime.fromisoformat(value).isoformat(timespec='seconds')
                except ValueError:raise ValueError('Используйте дату и время в формате YYYY-MM-DDTHH:MM:SS')
            queue={(r['app_id'],r['field']) for r in read_table(p/'queue.csv')}
            if (app_id,field) in queue:
                return self._save_decision_locked(p,app_id,field,'edit',value)
            file=p/'ticket_edits.csv'
            records=read_table(file) if file.exists() else []
            records=[r for r in records if not (r['app_id']==app_id and r['field']==field)]
            if value != source[field]:records.append({'app_id':app_id,'field':field,'value':value})
            atomic_write_csv(file,TICKET_EDIT_FIELDS,records)
            return {'saved':True,'value':value}

    def _save_decision_locked(self,p,app_id,field,action,value):
        queue={(r['app_id'],r['field']):r for r in read_table(p/'queue.csv')}
        key=(app_id,field)
        if key not in queue:raise ValueError('Поле отсутствует в очереди')
        if field=='app_id' and action in ('accept','edit'):raise ValueError('ID нельзя менять')
        if action=='accept' and not queue[key]['candidate']:raise ValueError('Предложенное значение отсутствует')
        file=p/'operator_decisions.csv'
        records=read_table(file)
        found=False
        for row in records:
            if (row['app_id'],row['field'])==key:
                row['operator_action'],row['operator_value']=action,(value if action=='edit' else '')
                found=True
                break
        if not found:raise ValueError('Запись решения не найдена')
        atomic_write_csv(file,REVIEW_FIELDS,records)
        return {'saved':True}

    def save_decision(self,name,app_id,field,action,value):
        if action not in ('','accept','edit','clear','drop'):
            raise ValueError('Недопустимое решение')
        if action=='edit' and (not isinstance(value,str) or not value.strip()):
            raise ValueError('Для edit требуется значение')
        p=self.resolve_source(name)
        if action=='edit' and field=='planned_date':
            parsed=parse_date(value)
            if parsed is None:raise ValueError('Неверная плановая дата')
            value=parsed.isoformat()
        with self.lock:
            if self.job and self.job['status']=='running':raise ValueError('Дождитесь завершения обработки')
            return self._save_decision_locked(p,app_id,field,action,value)

    def feedback_application(self, name, app_id):
        with self.lock:
            if self.job and self.job['status'] == 'running':
                raise ValueError('Дождитесь завершения обработки')
            return application_snapshot(self.resolve_source(name), app_id)

    def record_feedback(self, data):
        with self.lock:
            snapshot = self.feedback_application(data.get('source', ''), data.get('app_id', ''))
            return save_feedback(self.output/'feedback'/'feedback.json', snapshot, data)

    def downloads(self):
        files = [p for p in sorted(self.output.rglob('*'))
                 if p.is_file() and p.suffix.lower() in ('.csv', '.json', '.html')]
        groups = {}
        for file in files:
            group = file.parent.relative_to(self.output).as_posix()
            if group in groups:
                continue
            info = {'stale': False, 'stale_reason': '', 'generated_at': None}
            if file.parent.name.startswith('resolved-'):
                source = self.output/file.parent.name.removeprefix('resolved-')
                approved = file.parent/'approved.csv'
                if approved.is_file():
                    generated = approved.stat().st_mtime_ns
                    info['generated_at'] = datetime.fromtimestamp(generated/1e9).isoformat(timespec='seconds')
                    inputs = [source/name for name in ('ready.csv', 'pending.csv', 'queue.csv',
                                                       'operator_decisions.csv', 'ticket_edits.csv')]
                    info['stale'] = any(p.is_file() and p.stat().st_mtime_ns > generated for p in inputs)
                    if info['stale']:
                        info['stale_reason'] = ('Набор или решения изменились после этой выгрузки. '
                                                'Нажмите «Применить решения», чтобы обновить итоговые файлы.')
            groups[group] = info
        return {'files': [p.relative_to(self.output).as_posix() for p in files], 'groups': groups}


def format_date_display(value):
    if not isinstance(value, str) or not value.strip():
        return '' if value is None else value
    dt=parse_date(value)
    if dt is not None:return dt.strftime('%d.%m.%Y')
    try:return datetime.fromisoformat(value).strftime('%d.%m.%Y %H:%M')
    except (ValueError,TypeError):return value


def atomic_write_csv(file,fields,rows):
    temp=file.with_name(file.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader();writer.writerows(rows)
        os.replace(temp,file)
    finally:temp.unlink(missing_ok=True)


def handler_for(ws):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, data, content_type='application/json; charset=utf-8'):
            body = data if isinstance(data,bytes) else (json.dumps(data,ensure_ascii=False).encode('utf-8') if isinstance(data,(dict,list)) else data.encode('utf-8'))
            self.send_response(code)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'")
            self.end_headers();self.wfile.write(body)

        def _json(self):
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= 16384: raise ValueError('Недопустимый размер запроса')
            return json.loads(self.rfile.read(size))

        def _trusted(self):
            origin=self.headers.get('Origin','')
            host=self.headers.get('Host','')
            valid={'127.0.0.1:8765','localhost:8765'}
            if host not in valid or (origin and origin not in {'http://'+v for v in valid}):
                raise ValueError('Операция разрешена только с локальной панели')

        def do_GET(self):
            u=urlsplit(self.path);params=parse_qs(u.query)
            try:
                if u.path == '/': return self._send(200,HTML,'text/html; charset=utf-8')
                if u.path == '/api/status':
                    return self._send(200,{'files':[f for f in DATA_FILES if (ws.data/f).is_file()],
                                           'sources':ws.sources(),'job':ws.status(),
                                           'capabilities':ws.capabilities()})
                if u.path == '/api/ticket':
                    return self._send(200,ws.ticket(params.get('source',[''])[0],params.get('app_id',[''])[0]))
                if u.path == '/api/feedback/application':
                    return self._send(200, ws.feedback_application(params.get('source',[''])[0], params.get('app_id',[''])[0]))
                if u.path == '/api/queue':
                    return self._send(200,ws.queue(params.get('source',[''])[0],params.get('q',[''])[0],
                                                   int(params.get('page',['1'])[0]),params.get('status',['all'])[0]))
                if u.path == '/api/downloads':
                    return self._send(200,ws.downloads())
                if u.path == '/api/download':
                    name=params.get('file',[''])[0]
                    target=(ws.output/name).resolve()
                    if not target.is_relative_to(ws.output.resolve()) or not target.is_file() or target.suffix.lower() not in ('.csv','.json','.html'):
                        raise ValueError('Недоступный файл')
                    body=target.read_bytes()
                    self.send_response(200);self.send_header('Content-Type','application/octet-stream')
                    self.send_header('Content-Disposition',f'attachment; filename="{target.name}"')
                    self.send_header('Content-Length',str(len(body)));self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
                    return
                return self._send(404,{'error':'Не найдено'})
            except (ValueError,FileNotFoundError) as exc:return self._send(400,{'error':str(exc)})

        def do_POST(self):
            u=urlsplit(self.path)
            try:
                self._trusted()
                if u.path=='/api/upload':
                    name=parse_qs(u.query).get('name',[''])[0]
                    if name not in DATA_FILES:raise ValueError('Неизвестное имя файла')
                    size=int(self.headers.get('Content-Length','0'))
                    if size <= 0 or size > MAX_UPLOAD:raise ValueError('Максимальный размер CSV — 100 МБ')
                    if ws.status() and ws.status()['status']=='running':raise ValueError('Дождитесь завершения команды')
                    temp=ws.data/(name+'.'+uuid.uuid4().hex+'.tmp')
                    try:
                        with temp.open('wb') as f:
                            remaining=size
                            while remaining:
                                block=self.rfile.read(min(1024*1024,remaining))
                                if not block:raise ValueError('Неполный файл')
                                f.write(block);remaining-=len(block)
                        with temp.open('rb') as check:
                            if not check.read(100).strip():raise ValueError('Пустой CSV')
                        os.replace(temp,ws.data/name)
                    finally:temp.unlink(missing_ok=True)
                    return self._send(200,{'uploaded':name,'bytes':size})
                data=self._json()
                if u.path=='/api/feedback':return self._send(200,ws.record_feedback(data))
                if u.path=='/api/jobs':return self._send(200,ws.new_job(data.get('command',''),data))
                if u.path=='/api/ticket/edit':
                    return self._send(200,ws.save_ticket_field(data.get('source',''),data.get('app_id',''),data.get('field',''),data.get('value','')))
                if u.path=='/api/decision':
                    return self._send(200,ws.save_decision(data.get('source',''),data.get('app_id',''),data.get('field',''),data.get('action',''),data.get('value','')))
                return self._send(404,{'error':'Не найдено'})
            except (ValueError,KeyError,TypeError,FileNotFoundError,json.JSONDecodeError) as exc:return self._send(400,{'error':str(exc)})

        def log_message(self, format, *args):
            pass

    return Handler


def serve(root, host='127.0.0.1', port=8765):
    if host not in ('127.0.0.1','localhost') or port != 8765:
        raise ValueError('Панель предназначена только для http://127.0.0.1:8765')
    ws=Workspace(root)
    server=ThreadingHTTPServer(('127.0.0.1',port),handler_for(ws))
    print(f'Rail Validator: http://127.0.0.1:{port}',flush=True)
    try:server.serve_forever()
    finally:server.server_close()
