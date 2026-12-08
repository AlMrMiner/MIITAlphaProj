"""Реестр несогласий с автоматическими и ручными решениями.

Запись — заявка на экспертную разметку, а не эталон обучения. Реестр
хранится отдельно от пакетных результатов, поэтому новый process его не удаляет.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
import uuid
from pathlib import Path

from .data import FIELDS, read_applications
from .reference import read_table

KINDS = {
    'wrong_auto': 'Неверное автоматическое исправление',
    'missed': 'Пропущенная ошибка',
    'false_alarm': 'Ложное замечание',
    'other': 'Другое несогласие',
}


def _rows(path, app_id):
    return [row for row in read_table(path) if row['app_id'] == app_id] if path.is_file() else []


def application_snapshot(source, app_id):
    """Найти заявку в любом результате первого прохода, включая готовые."""
    source = Path(source)
    if not isinstance(app_id, str) or not app_id.strip():
        raise ValueError('Укажите номер заявки')
    app_id = app_id.strip()
    matches = []
    for name in ('ready', 'pending'):
        path = source / (name + '.csv')
        if path.is_file():
            row = next((r for r in read_applications(path) if r['app_id'] == app_id.strip()), None)
            if row is not None:
                matches.append((name, row))
    if len(matches) != 1:
        raise ValueError('Заявка не найдена в наборе' if not matches else 'Номер заявки неоднозначен')
    initial_status, first_pass = matches[0]
    current = dict(first_pass)
    issues = {r['field']: r for r in _rows(source/'queue.csv', app_id)}
    audit = {r['field']: r for r in _rows(source/'audit.csv', app_id)}
    decisions = {r['field']: r for r in _rows(source/'operator_decisions.csv', app_id)}
    edits = {r['field']: r['value'] for r in _rows(source/'ticket_edits.csv', app_id)}
    for field, decision in decisions.items():
        if field not in FIELDS:
            continue
        if decision.get('operator_action') == 'edit':
            current[field] = decision['operator_value']
        elif decision.get('operator_action') == 'accept' and issues.get(field, {}).get('candidate'):
            current[field] = issues[field]['candidate']
    current.update({field: value for field, value in edits.items() if field in FIELDS})
    summary_path = source/'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.is_file() else {}
    result = {
        'source': source.name, 'app_id': app_id, 'initial_status': initial_status,
        'run_id': summary.get('run_id'), 'capacity_policy': summary.get('capacity_policy', 'legacy'),
        'method': summary.get('method', 'unknown'), 'split': summary.get('split', 'unknown'),
        'first_pass': first_pass, 'current': current, 'audit': audit, 'queue': issues,
        'operator_decisions': decisions, 'additional_edits': edits,
    }
    result['snapshot'] = hashlib.sha256(json.dumps(result, sort_keys=True, ensure_ascii=False,
                                                  separators=(',', ':')).encode('utf-8')).hexdigest()
    return result


def save_feedback(registry, snapshot, data):
    """Сохраняет сообщение; результат и модель не изменяет."""
    if data.get('snapshot') != snapshot['snapshot']:
        raise ValueError('Заявка изменилась. Найдите её снова перед сохранением.')
    field, kind = data.get('field'), data.get('kind')
    if field not in FIELDS or kind not in KINDS:
        raise ValueError('Выберите поле и вид несогласия')
    def text(key, maximum, required=True):
        value = data.get(key, '')
        if not isinstance(value, str) or len(value) > maximum or (required and not value.strip()):
            raise ValueError(f'Некорректное или пустое значение: {key}')
        return value.strip()
    employee = text('employee', 120)
    reason = text('reason', 3000)
    evidence = text('evidence', 1500)
    expected = text('expected', 500, False)
    record = {
        'feedback_id': uuid.uuid4().hex, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'pending_review', 'employee': employee, 'field': field,
        'kind': kind, 'reason': reason, 'evidence': evidence, 'proposed_correct_value': expected,
        'system_value': snapshot['first_pass'][field], 'current_value': snapshot['current'][field],
        'application': snapshot,
    }
    path = Path(registry)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else []
    if not isinstance(records, list):
        raise ValueError('Повреждён реестр обратной связи')
    records.append(record)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return {'saved': True, 'feedback_id': record['feedback_id'], 'status': record['status'],
            'total': len(records)}
