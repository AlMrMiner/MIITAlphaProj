"""Оценка достоверности текущего значения поля по размеченным fit-заявкам.

Этот профиль отделён от уверенности в предложенном исправлении. Он хранит
частоты верных значений при одинаковых сигналах проверки Г3, а не эталонные
значения отдельных заявок. Отсутствие ошибки в labels_train считается
подтверждением правильного значения: профиль применим при полной разметке
ошибок обучающей выборки.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections import defaultdict
from pathlib import Path

from .data import FIELDS, read_applications
from .engine import Engine, equivalent
from .reference import References, read_table
from .split import SEED

PROFILE_VERSION = 2
MIN_SUPPORT = 20
TECHNICAL_FIELDS = ('app_id', 'split', 'created_at', 'channel')
BUSINESS_FIELDS = tuple(field for field in FIELDS if field not in TECHNICAL_FIELDS)
ALGORITHM = 'smoothed_empirical_field_validity'


def reference_digest(refs):
    """Версия справочников по содержимому, независимая от пути и порядка CSV."""
    content = {name: getattr(refs, name) for name in ('stations', 'cargo', 'clients', 'wagons')}
    raw = json.dumps(content, ensure_ascii=False, sort_keys=True,
                     separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _signature(finding):
    if finding is None:
        return 'no_finding'
    # Значения полей, ID и предложенные исправления в ключ не попадают.
    # Наличие кандидата учитывается: перегруз без кандидата отличается от кг→т.
    return json.dumps([finding.rule, finding.reason, finding.candidate is not None],
                      ensure_ascii=False, separators=(',', ':'))


def _increment(counter, correct):
    counter['correct'] += int(correct)
    counter['total'] += 1


def _counts():
    return {'correct': 0, 'total': 0}


def _normal_row(row):
    return {field: '' if row.get(field) is None else str(row[field]) for field in FIELDS}


class FieldConfidenceBuilder:
    """Сбор статистики; observe вызывается только для train вне holdout.

    Готовые findings из прохода Г3 позволяют не выполнять проверки повторно.
    build(holdout_ids=...) дополнительно проверяет отсутствие пересечения.
    """

    def __init__(self, refs):
        self.refs = refs
        self.engine = Engine(refs, advanced=True)
        self._ids = set()
        self.fields = {field: {**_counts(), 'groups': {}} for field in BUSINESS_FIELDS}

    def observe(self, row, labels_for_row, findings=None):
        row = _normal_row(row)
        if row['split'] != 'train':
            raise ValueError('Профиль достоверности обучается только на train вне holdout')
        if not row['app_id'] or row['app_id'] in self._ids:
            raise ValueError('В обучающей части профиля требуется уникальный непустой app_id')
        self._ids.add(row['app_id'])
        if findings is None:
            findings = self.engine.analyze(row)
        truth = defaultdict(list)
        for label in labels_for_row:
            if label.get('app_id', row['app_id']) != row['app_id']:
                raise ValueError('Разметка относится к другой заявке')
            truth[label['field']].append(label['correct_value'])
        for field, stats in self.fields.items():
            # Повторные метки одного поля не увеличивают размер выборки.
            correct = not truth[field] or all(
                equivalent(field, row[field], target) for target in truth[field])
            _increment(stats, correct)
            signature = _signature(findings.get(field))
            group = stats['groups'].setdefault(signature, {**_counts(), 'channels': {}})
            _increment(group, correct)
            _increment(group['channels'].setdefault(row['channel'], _counts()), correct)

    def build(self, holdout_ids=None):
        if not self._ids:
            raise ValueError('Нет fit-заявок для профиля достоверности полей')
        holdout_ids = set(holdout_ids or ())
        if self._ids & holdout_ids:
            raise ValueError('Holdout попал в обучение профиля достоверности полей')
        supported = [field for field, stats in self.fields.items()
                     if any(group['total'] >= MIN_SUPPORT for group in stats['groups'].values())]
        return {
            'version': PROFILE_VERSION,
            'algorithm': ALGORITHM,
            'seed': SEED,
            'min_support': MIN_SUPPORT,
            'fit_applications': len(self._ids),
            'supported_fields': supported,
            'technical_fields': list(TECHNICAL_FIELDS),
            'reference_digest': reference_digest(self.refs),
            'fit_ids_digest': hashlib.sha256('\n'.join(sorted(self._ids)).encode('utf-8')).hexdigest(),
            'training_scope': 'train excluding grouped holdout',
            'holdout_used_for_training': False,
            'holdout_applications': len(holdout_ids),
            'label_assumption': 'Complete error annotations; an unlabelled business field is correct.',
            'fields': self.fields,
        }


def save_profile(profile, path):
    """Атомарная запись: открытая карточка не прочитает частичный JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(profile, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_profile(path):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(profile, dict) or profile.get('version') != PROFILE_VERSION or profile.get('algorithm') != ALGORITHM:
        raise ValueError('Неизвестная версия профиля достоверности полей')
    if not isinstance(profile.get('fields'), dict):
        raise ValueError('Повреждён профиль достоверности полей')
    return profile


def _interval(correct, total):
    z = 1.96
    p = correct / total
    divisor = 1 + z * z / total
    middle = (p + z * z / (2 * total)) / divisor
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / divisor
    return max(0.0, middle - spread), min(1.0, middle + spread)


def unavailable(reason, *, technical=False, support=0):
    """Единый контракт для поля, у которого нет подтверждённой оценки."""
    return {
        'probability': None, 'support': support, 'sample_size': support,
        'correct': None, 'lower_bound': None, 'upper_bound': None,
        'status': 'technical' if technical else 'unavailable',
        'label': 'Служебное поле' if technical else 'Нет оценки',
        'reason': reason, 'explanation': reason,
        'source': None, 'group': None,
    }


def score_fields(row, refs, profile):
    """Оценивает текущую полную строку без доступа к labels_train.csv.

    Для сохранённых изменений надо передать строку со всеми применёнными
    решениями оператора. Уверенность старого кандидата здесь не используется.
    Невиданный или слишком редкий сигнал проверки даёт «нет оценки», а не
    высокую среднюю вероятность по всему полю.
    """
    result = {
        field: unavailable('Для служебного поля нет обученной вероятностной оценки. '
                           'Проверки формата и уникальности выполняются отдельно.', technical=True)
        for field in TECHNICAL_FIELDS
    }
    reason = None
    if profile is None:
        reason = 'Профиль достоверности ещё не рассчитан. Выполните оценку методов или обучение ML.'
    elif not isinstance(profile, dict) or profile.get('version') != PROFILE_VERSION or profile.get('algorithm') != ALGORITHM:
        reason = 'Версия профиля достоверности не поддерживается. Пересчитайте профиль.'
    elif refs is None:
        reason = 'Нет справочников для проверки текущих значений.'
    elif profile.get('reference_digest') != reference_digest(refs):
        reason = 'Справочники изменились после обучения. Пересчитайте профиль достоверности.'
    if reason:
        result.update({field: unavailable(reason) for field in BUSINESS_FIELDS})
        return {field: result[field] for field in FIELDS}

    row = _normal_row(row)
    findings = Engine(refs, advanced=True).analyze(row)
    for field in BUSINESS_FIELDS:
        signature = _signature(findings.get(field))
        group = profile.get('fields', {}).get(field, {}).get('groups', {}).get(signature)
        if not isinstance(group, dict):
            result[field] = unavailable('Такое сочетание сигналов проверки не встречалось при обучении. '
                                        'Числовая оценка для этого значения недоступна.')
            continue
        channel_group = group.get('channels', {}).get(row['channel'])
        channel_total = channel_group.get('total') if isinstance(channel_group, dict) else None
        use_channel = type(channel_total) is int and channel_total >= MIN_SUPPORT
        chosen = channel_group if use_channel else group
        total, correct = chosen.get('total', 0), chosen.get('correct', 0)
        if not isinstance(total, int) or not isinstance(correct, int) or not 0 <= correct <= total:
            result[field] = unavailable('Статистика профиля повреждена. Пересчитайте профиль достоверности.')
            continue
        if total < MIN_SUPPORT:
            result[field] = unavailable(f'Недостаточно похожих размеченных примеров: {total}; требуется не менее {MIN_SUPPORT}.',
                                        support=total)
            continue
        # Оценка Бернулли с априорным распределением Джеффриса. Даже ноль
        # наблюдавшихся ошибок не превращается в обещание достоверности 100%.
        probability = (correct + 0.5) / (total + 1)
        lower, upper = _interval(correct, total)
        detail = ' и тем же каналом поступления' if use_channel else ' по всем каналам поступления'
        explanation = (f'Из {total} fit-примеров с такими же сигналами проверки{detail} '
                       f'верными были {correct}. Частота сглажена; это оценка по группе похожих '
                       'примеров, а не подтверждение фактической правильности значения.')
        result[field] = {
            'probability': probability, 'support': total, 'sample_size': total, 'correct': correct,
            'lower_bound': lower, 'upper_bound': upper,
            'status': 'limited' if total < 100 else 'estimated',
            'label': 'Мало похожих примеров' if total < 100 else 'Оценка по данным',
            'reason': explanation, 'explanation': explanation,
            'source': 'Разметка fit, вне holdout',
            'group': {'validation': signature, 'channel': row['channel'] if use_channel else None},
        }
    return {field: result[field] for field in FIELDS}


def train_field_confidence(data_dir, output_dir):
    """Отдельный расчёт для команд, у которых нет готового прохода по fit."""
    from .evaluate import partition

    directory, output = Path(data_dir), Path(output_dir)
    rows = sorted((row for row in read_applications(directory / 'applications_raw.csv') if row['split'] == 'train'),
                  key=lambda row: (row['created_at'], row['app_id']))
    holdout = partition(rows)
    labels = defaultdict(list)
    for label in read_table(directory / 'labels_train.csv'):
        labels[label['app_id']].append(label)
    builder = FieldConfidenceBuilder(References(directory))
    for row in rows:
        if row['app_id'] not in holdout:
            builder.observe(row, labels[row['app_id']])
    profile = builder.build(holdout_ids=holdout)
    save_profile(profile, output / 'field_confidence.json')
    return profile
