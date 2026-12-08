"""Человекочитаемые результаты команд для локальной панели.

Числа берутся из фактического вывода команды. Технический журнал сохраняется
отдельно: этот модуль не подменяет отсутствующие показатели нулевыми значениями.
"""
from __future__ import annotations

import json
import math
import re


METHOD_NAMES = {'baseline': 'Базовый метод', 'g3': 'Г3', 'ml': 'Г3 + ML'}
TITLES = {
    'inspect': 'Проверка исходных данных',
    'evaluate': 'Сравнение базового метода и Г3',
    'train-ml': 'Обучение ML',
    'evaluate-ml': 'Сравнение методов с ML',
    'process': 'Обработка заявок',
    'resolve': 'Применение решений оператора',
}
EXPECTED_KEYS = {
    'inspect': {'rows', 'splits', 'channels', 'blank_fields', 'repeated_ids'},
    'evaluate': {'methods', 'fit_applications', 'holdout_applications'},
    'evaluate-ml': {'methods', 'fit_applications', 'holdout_applications'},
    'train-ml': {'training_candidates', 'calibration_candidates', 'probability_threshold'},
    'process': {'processed', 'ready', 'pending', 'review_fields'},
    'resolve': {'approved', 'pending', 'rejected'},
}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _count(value):
    if not _number(value) or value < 0:
        return '—'
    return f'{value:,.0f}'.replace(',', ' ')


def _percent(value):
    if not _number(value) or not 0 <= value <= 1:
        return '—'
    return f'{value * 100:.2f}'.replace('.', ',') + ' %'


def _object(value):
    return value if isinstance(value, dict) else {}


def _read_payload(command, stdout):
    """Разбирает полный JSON, в том числе после строк журнала.

    Декодирование идёт последовательно: вложенные объекты внутри принятого JSON
    не могут стать случайным «итоговым отчётом».
    """
    decoder = json.JSONDecoder()
    expected = EXPECTED_KEYS.get(command, set())
    candidates = []
    position = 0
    text = stdout if isinstance(stdout, str) else ''
    while position < len(text):
        start = text.find('{', position)
        if start < 0:
            break
        try:
            data, length = decoder.raw_decode(text[start:])
        except (ValueError, json.JSONDecodeError):
            position = start + 1
            continue
        position = start + length
        if isinstance(data, dict):
            score = len(expected.intersection(data))
            if score or not expected:
                candidates.append((score, data))
    if not candidates:
        return None
    # Среди одинаково подходящих сводок используем последнюю завершённую.
    return max(enumerate(candidates), key=lambda item: (item[1][0], item[0]))[1][1]


def _metric(report, label, value, detail=None, percentage=False):
    if value is None:
        return
    entry = {'label': label, 'value': _percent(value) if percentage else _count(value)}
    if detail:
        entry['detail'] = detail
    report['metrics'].append(entry)


def _mapping_table(title, values, label):
    return {
        'title': title,
        'columns': [{'key': 'name', 'label': label}, {'key': 'count', 'label': 'Заявок'}],
        'rows': [{'name': str(name), 'count': _count(value)} for name, value in values.items()],
    }


def _error_message(stdout, stderr):
    combined = '\n'.join(part for part in (stderr, stdout) if isinstance(part, str) and part.strip())
    if 'TimeoutExpired' in combined or 'timed out' in combined.lower():
        return 'Команда превысила время ожидания. Проверьте объём данных и повторите запуск.'
    if 'requirements-ml.txt' in combined or re.search(r"No module named ['\"](?:sklearn|joblib|numpy)", combined):
        return 'Не установлены зависимости ML. Установите их командой python -m pip install -r requirements-ml.txt и повторите запуск.'
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    error_lines = [line for line in lines if re.match(r'[\w.]+(?:Error|Exception|Expired):', line)]
    last = error_lines[-1] if error_lines else (lines[-1] if lines else '')
    if 'FileNotFoundError' in last or 'No such file or directory' in last:
        names = re.findall(r"['\"]([^'\"]+)['\"]", last)
        name = re.split(r'[/\\]', names[-1])[-1] if names else ''
        suffix = f' «{name}»' if name else ''
        return f'Не найден файл{suffix}. Проверьте загруженные данные и наличие результатов предыдущих шагов.'
    if 'PermissionError' in last:
        return 'Нет доступа к файлу. Закройте его в других программах и проверьте права на папку проекта.'
    if error_lines:
        message = last.split(':', 1)[-1].strip()
        return message[:600] if message else 'Команда завершилась с ошибкой. Подробности доступны в техническом журнале.'
    return 'Команда завершилась с ошибкой. Откройте технический журнал для подробностей.'


def _inspection(report, data):
    report['summary'] = 'Структура файла проверена. Ниже показан состав загруженного набора.'
    _metric(report, 'Заявок в файле', data.get('rows'))
    _metric(report, 'Повторений идентификаторов', data.get('repeated_ids'))
    blanks = _object(data.get('blank_fields'))
    if isinstance(data.get('blank_fields'), dict):
        _metric(report, 'Пустых значений', sum(v for v in blanks.values() if _number(v)))
    for key, title, label in (
        ('splits', 'Распределение по выборкам', 'Выборка'),
        ('channels', 'Каналы поступления', 'Канал'),
        ('blank_fields', 'Поля с пустыми значениями', 'Поле'),
    ):
        values = _object(data.get(key))
        if values:
            table = _mapping_table(title, values, label)
            if key == 'blank_fields':
                table['columns'][1]['label'] = 'Пустых значений'
            report['tables'].append(table)
    report['notes'].append('Проверка структуры не подтверждает правильность содержимого: для этого запустите обработку заявок.')
    report['next_action'] = 'Для подготовки методов откройте вкладку «Обучение и оценка». Для работы с готовыми методами перейдите к заявкам.'


def _evaluation(report, data):
    methods = {key: value for key, value in _object(data.get('methods')).items() if isinstance(value, dict)}
    if not methods:
        report['summary'] = 'Команда завершилась, но в отчёте нет результатов сравнения методов.'
        report['notes'].append('Проверьте технический журнал.')
        return
    report['summary'] = 'Методы проверены на одной отложенной части данных с известными правильными значениями.'
    _metric(report, 'Заявок для настройки', data.get('fit_applications'), 'Fit: обучение и оценка надёжности правил.')
    _metric(report, 'Заявок для проверки', data.get('holdout_applications'), 'Holdout: общая контрольная выборка.')
    columns = [{'key': 'metric', 'label': 'Показатель'}] + [
        {'key': key, 'label': METHOD_NAMES.get(key, key)} for key in methods
    ]
    metric_rows = []
    for key, title, percentage in (
        ('precision', 'Точность обнаружения ошибок', True),
        ('recall', 'Полнота обнаружения ошибок', True),
        ('auto_precision', 'Точность автоисправлений', True),
        ('auto_fields', 'Автоматически изменённых полей', False),
        ('queue_applications', 'Заявок в ручной очереди', False),
        ('residual_error_applications', 'Заявок с оставшимися ошибками', False),
        ('residual_rate', 'Доля заявок с оставшимися ошибками', True),
    ):
        if not any(key in result for result in methods.values()):
            continue
        row = {'metric': title}
        for method, result in methods.items():
            row[method] = (_percent if percentage else _count)(result.get(key))
            if key == 'auto_precision' and result.get('auto_fields') == 0:
                row[method] = 'Нет автоисправлений'
        metric_rows.append(row)
    report['tables'].append({'title': 'Качество обработки', 'columns': columns, 'rows': metric_rows})
    outcomes = []
    for key, label in (
        ('correct', 'Исправлено верно'), ('incorrect', 'Исправлено неверно'),
        ('review', 'Передано оператору'), ('missed', 'Не обнаружено'),
    ):
        if any(key in result for result in methods.values()):
            outcomes.append({'metric': label, **{method: _count(result.get(key)) for method, result in methods.items()}})
    if outcomes:
        report['tables'].append({'title': 'Исходы по строкам разметки ошибок', 'columns': columns, 'rows': outcomes})
    report['notes'] += [
        'Точность и полнота обнаружения рассчитаны по уникальным ошибочным полям. Точность автоисправлений — доля верных изменений среди всех автоматических изменений.',
        'Оставшиеся ошибки подсчитаны до ручной обработки. В их числе ошибки в заявках, уже переданных оператору.',
        'Четыре исхода в отдельной таблице считаются по строкам разметки. На одну заявку и даже одно поле может приходиться несколько таких строк.',
    ]
    report['next_action'] = 'Выберите метод на вкладке «Заявки» и запустите обработку нужной выборки.'


def _training(report, data):
    report['summary'] = 'ML-модель обучена оценивать предложенные Г3 исправления. Порог автоматического применения выбран на калибровочной части.'
    _metric(report, 'Кандидатов для обучения', data.get('training_candidates'))
    _metric(report, 'Кандидатов для калибровки', data.get('calibration_candidates'))
    _metric(report, 'Принято на калибровке', data.get('calibration_auto_count'))
    _metric(report, 'Из них верных', data.get('calibration_auto_correct'))
    threshold = data.get('probability_threshold')
    if _number(threshold) and threshold > 1:
        report['notes'].append('Подходящий порог не найден: модель передаёт все кандидаты оператору.')
    else:
        _metric(report, 'Порог оценки кандидата', threshold, 'Порог принятия решения, не требуемая точность модели.', percentage=True)
    _metric(report, 'Нижняя граница точности', data.get('calibration_lower_precision_bound'),
            '95%-я граница Уилсона для принятых кандидатов на калибровке.', percentage=True)
    if data.get('holdout_used_for_training') is False:
        report['notes'].append('Отложенная контрольная выборка не использовалась при обучении и выборе порога.')
    elif data.get('holdout_used_for_training') is True:
        report['notes'].append('По отчёту контрольная выборка использовалась при обучении. Для независимой проверки нужен другой набор данных.')
    report['notes'].append('ML оценивает правильность предложенной замены. Это не вероятность достоверности исходного поля; отсутствие кандидата оставляет задачу оператору.')
    report['next_action'] = 'Нажмите «Сравнить с ML», затем выберите «Г3 + ML» при обработке заявок.'


def _processing(report, data, context):
    method = METHOD_NAMES.get(context.get('method'), '')
    report['summary'] = f'Обработка завершена{f": {method}" if method else ""}. Заявки распределены между готовой выгрузкой и ручной проверкой.'
    for key, label, detail in (
        ('processed', 'Обработано заявок', None),
        ('ready', 'Готово к выгрузке', 'Заявки без незакрытых замечаний обработчика.'),
        ('pending', 'Нужна ручная проверка', 'Откройте карточки этих заявок и сохраните решения.'),
        ('auto_fields', 'Автоматически исправлено полей', None),
        ('review_fields', 'Полей в ручной очереди', 'У одной заявки может быть несколько замечаний.'),
        ('post_auto_capacity_fields', 'Перегруз после автозамен', 'Замечания, добавленные при проверке массы после автоматических исправлений.'),
    ):
        _metric(report, label, data.get(key), detail)
    report['notes'].append('Статус готовности означает отсутствие замечаний обработчика. Фактическая точность оценивается отдельно на размеченных данных.')
    report['next_action'] = ('Откройте заявку на основной вкладке, сохраните решения, затем нажмите «Применить решения».'
                             if data.get('pending', 0) else 'Откройте вкладку «Выгрузка» и скачайте готовые заявки.')


def _resolution(report, data):
    report['summary'] = 'Сохранённые решения применены. Итоговые файлы доступны во вкладке «Выгрузка».'
    _metric(report, 'В итоговой выгрузке', data.get('approved'), 'Включая заявки, готовые ещё до ручной проверки.')
    _metric(report, 'Осталось на проверке', data.get('pending'), 'Есть замечания, не закрытые решением оператора или повторной проверкой.')
    _metric(report, 'Отклонено заявок', data.get('rejected'))
    _metric(report, 'Повторно проверено заявок', data.get('rechecked_applications'),
            'Проверены текущие значения заявок из ручной очереди. Ранее готовые заявки в это число не входят.')
    _metric(report, 'Замечаний снято повторной проверкой', data.get('auto_resolved_fields'),
            'Закрытые прежние замечания в итоговой выгрузке. Значения этих полей повторная проверка не меняет.')
    if data.get('rechecked_applications', 0) or data.get('auto_resolved_fields', 0):
        report['notes'].append('Повторная проверка учитывает все сохранённые значения и связанные поля. '
                               'Снятые прежние замечания отмечены в журнале действием recheck; это не новые автоисправления.')
        report['notes'].append('Известный перегруз свыше допуска 1,5% блокирует готовность, даже при явном подтверждении. Для остальных правил явные решения сохраняются. '
                               'Отклонение заявки всегда исключает её из итоговой выгрузки.')
    if data.get('pending', 0):
        report['notes'].append('Для оставшихся заявок закройте все замечания и снова примените решения.')
    report['next_action'] = 'Скачайте итоговую выгрузку и, при необходимости, журнал решений оператора.'


def build_job_report(command, status, stdout='', stderr='', context=None):
    """Вернуть структуру для разметки; raw stdout/stderr остаются у вызывающего кода."""
    context = _object(context)
    report = {'title': TITLES.get(command, 'Выполнение команды'), 'status': status,
              'summary': '', 'metrics': [], 'tables': [], 'notes': []}
    if status == 'running':
        report['summary'] = 'Задача выполняется. Можно продолжать просмотр страницы; результат появится автоматически.'
        return report
    if status == 'failed':
        report['summary'] = 'Задача не завершена. Результат этого запуска использовать нельзя.'
        report['error'] = _error_message(stdout, stderr)
        report['next_action'] = 'Устраните причину ошибки и повторите команду.'
        return report
    if status != 'completed':
        report['summary'] = 'Результата выполнения пока нет.'
        return report
    data = _read_payload(command, stdout)
    if data is None:
        report['summary'] = 'Команда завершилась, но итоговую сводку не удалось прочитать.'
        report['notes'].append('Проверьте технический журнал. Показатели этого запуска не определены.')
        return report
    if command == 'inspect':
        _inspection(report, data)
    elif command in ('evaluate', 'evaluate-ml'):
        _evaluation(report, data)
    elif command == 'train-ml':
        _training(report, data)
    elif command == 'process':
        _processing(report, data, context)
    elif command == 'resolve':
        _resolution(report, data)
    else:
        report['summary'] = 'Команда завершилась. Подробности доступны в техническом журнале.'
    profile = _object(data.get('field_confidence'))
    if profile:
        report['notes'].append('Обновлён статистический профиль достоверности полей для карточек заявок.')
        _metric(report, 'Заявок для профиля полей', profile.get('fit_applications'))
        fields = profile.get('supported_fields')
        if isinstance(fields, list):
            _metric(report, 'Полей с оценкой достоверности', len(fields))
    return report
