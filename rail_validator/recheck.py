"""Повторная проверка текущей карточки и актуальность прежних замечаний.

Проверка получает строку уже со всеми сохранёнными изменениями. Отсутствие
сигнала от обработчика не означает, что проверка выполнена: для связанных
полей отдельно проверяются необходимые исходные значения. Вероятности и
алгоритм первого пакетного прохода здесь не меняются.
"""
from __future__ import annotations

from datetime import datetime
from .capacity import check_capacity, positive_number as _positive_number

from .data import FIELDS
from .engine import Engine
from .validation import local_checks, parse_date


def _failure(message):
    return {'available': True, 'has_issue': True, 'message': message}


def _valid(message='Текущая проверка не выявила нарушения по этому полю.'):
    return {'available': True, 'has_issue': False, 'message': message}


def _unknown(message):
    return {'available': False, 'has_issue': None, 'message': message}


def _number_text(value):
    text = str(value)
    if 'E' not in text.upper() and '.' in text:
        text = text.rstrip('0').rstrip('.')
    return text.replace('.', ',')


def _issue_value(issue, key, default=''):
    return issue.get(key, default) if isinstance(issue, dict) else getattr(issue, key, default)


def _client(row, refs, name_field, inn_field):
    # Тот же приоритет идентификации, что в Г3: однозначное имя, затем ИНН.
    by_name = refs.exact('client', row[name_field])
    return refs.clients.get(by_name or row[inn_field])


def recheck_fields(row, refs, historical=None):
    """Вернуть проверки всех полей текущей строки.

    historical — словарь field -> прежний Finding или строка queue.csv.
    available=False означает, что нарушение нельзя ни подтвердить, ни снять
    этой проверкой. В частности, дубликаты требуют контекста всего пакета.
    """
    current = {field: '' if row.get(field) is None else str(row[field]) for field in FIELDS}
    historical = historical or {}
    local = {}
    for issue in local_checks(current):
        local.setdefault(issue.field, []).append(issue.reason)
    findings = {}
    references_available = refs is not None
    if references_available:
        try:
            findings = Engine(refs, advanced=True).analyze(current)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            references_available = False
    checks = {}
    for field in FIELDS:
        if field in findings:
            checks[field] = _failure(findings[field].reason)
        elif field in local:
            checks[field] = _failure('; '.join(local[field]))
        elif references_available:
            checks[field] = _valid()
        else:
            checks[field] = _unknown('Для повторной проверки нужны согласованные справочники.')

    # Непустой ID сам по себе ничего не говорит об уникальности заявки.
    checks['app_id'] = (_failure('Не указан номер заявки.') if not current['app_id'].strip()
                        else _unknown('Уникальность заявки и прежнее замечание о дубликате '
                                      'проверяются по всему набору; одной карточки недостаточно.'))
    checks['channel'] = (_valid('Канал поступления распознан.') if current['channel'] in ('ЛК', 'API', 'email', 'Excel-импорт')
                         else _failure('Неизвестный канал поступления.'))
    checks['split'] = (_valid('Обозначение выборки распознано.') if current['split'] in ('train', 'test', '')
                       else _failure('Неизвестное обозначение выборки.'))

    try:
        created = datetime.fromisoformat(current['created_at']).date()
    except (TypeError, ValueError):
        created = None
    checks['created_at'] = (_valid('Дата создания распознана.') if created is not None
                            else _failure('Не распознана дата создания.'))
    planned = parse_date(current['planned_date'])
    if planned is None:
        checks['planned_date'] = _failure('Не распознана плановая дата.')
    elif created is None:
        checks['planned_date'] = _unknown('Плановая дата распознана, но её нельзя сравнить '
                                          'с некорректной датой создания.')
    elif planned < created:
        checks['planned_date'] = _failure('Плановая дата раньше даты создания.')
    else:
        checks['planned_date'] = _valid('Плановая дата не раньше даты создания.')

    weight = _positive_number(current['weight_t'])
    count = _positive_number(current['wagons_count'], integral=True)
    checks['wagons_count'] = (_valid('Указано положительное целое число вагонов.') if count is not None
                              else _failure('Ожидается положительное целое число вагонов.'))
    capacity = (_positive_number(refs.wagons.get(current['wagon_type']))
                if references_available else None)
    if weight is None:
        checks['weight_t'] = _failure('Масса должна быть конечным положительным числом.')
    elif count is None:
        checks['weight_t'] = _unknown('Грузоподъёмность нельзя проверить: исправьте количество вагонов.')
    elif capacity is None:
        checks['weight_t'] = _unknown('Грузоподъёмность нельзя проверить: нужен известный тип вагона '
                                     'с конечной положительной грузоподъёмностью в справочнике.')
    else:
        mass = check_capacity(weight, count, capacity)
        if mass is None:
            checks['weight_t'] = _unknown('Не удалось рассчитать грузоподъёмность по введённым числам.')
        else:
            detail = (f'Номинальная грузоподъёмность {_number_text(mass.nominal)} т; '
                      f'допустимая с учётом 1,5% — {_number_text(mass.limit)} т.')
            if mass.overloaded:
                checks['weight_t'] = {**_failure(f'Масса {_number_text(weight)} т превышает допустимый предел. ' + detail), 'blocking': True}
            elif mass.within_tolerance:
                checks['weight_t'] = _valid(f'Масса {_number_text(weight)} т в пределах допуска 1,5%. ' + detail)
            else:
                checks['weight_t'] = _valid(f'Масса {_number_text(weight)} т не превышает номинальную грузоподъёмность. ' + detail)

    if references_available:
        sender = _client(current, refs, 'client_name', 'client_inn')
        receiver = _client(current, refs, 'consignee_name', 'consignee_inn')
        for prefix, client in (('departure_station', sender), ('destination_station', receiver)):
            for suffix in ('code', 'name'):
                field = prefix + '_' + suffix
                if checks[field]['has_issue']:
                    continue
                previous = historical.get(field)
                previous_rule = _issue_value(previous, 'rule')
                previous_reason = _issue_value(previous, 'reason')
                swap = previous_rule in ('route_swap_code', 'route_swap_name') or 'перепутаны станции' in previous_reason.lower()
                if not client or not client.get('station_codes') or (swap and (not sender or not receiver)):
                    checks[field] = _unknown('Код и название станции можно сопоставить со справочником, '
                                              'но для проверки маршрута нужно определить клиента и его станции.')
        if not checks['wagon_type']['has_issue']:
            if capacity is None:
                checks['wagon_type'] = _unknown('Для типа вагона не задана конечная положительная грузоподъёмность.')
            elif (checks['cargo_code']['has_issue'] or checks['cargo_name']['has_issue']
                  or current['cargo_code'] not in refs.cargo):
                checks['wagon_type'] = _unknown('Чтобы подтвердить соответствие типа вагона грузу, '
                                                'сначала устраните противоречие в коде и названии груза.')
    # Увеличенная грузоподъёмность заведомо неподходящего вагона не доказывает,
    # что прежняя проблема устранена. Сначала должен быть подтверждён сам тип.
    # Известный перегруз остаётся нарушением независимо от этой зависимости.
    mass, wagon = checks['weight_t'], checks['wagon_type']
    if (mass['available'] is True and mass['has_issue'] is False
            and (wagon['available'] is not True or wagon['has_issue'] is not False)):
        checks['weight_t'] = _unknown(
            'Для текущего типа вагона перегруз не найден, но тип вагона ещё не подтверждён '
            'для указанного груза. Прежнее замечание о грузоподъёмности пока не снято.')
    return checks


def resolve_review(issue, check, decision=''):
    """Связать прежнее замечание, повторную проверку и решение оператора.

    recheck_resolved=True разрешён только для прежнего замечания без решения,
    когда повторная проверка действительно доступна и больше не находит его.
    Сохранённое решение не превращает продолжающееся нарушение в зелёный статус.
    """
    check = check or _unknown('Повторная проверка пока недоступна.')
    explicit = decision in ('accept', 'edit', 'clear')
    has_history = issue is not None
    available = check.get('available') is True
    has_issue = check.get('has_issue') is True
    valid = available and check.get('has_issue') is False
    detail = check.get('message', '')
    if decision == 'drop':
        status, label = 'rejected', 'Заявка отклонена'
        message = 'Сохранено решение отклонить заявку.'
        required, automatic = False, False
    elif has_issue:
        status, label = 'active', 'Нужно исправить'
        message = ('Решение сохранено, но текущая проверка всё ещё выявляет нарушение. ' if explicit else '') + detail
        # Известный перегруз свыше согласованного допуска нельзя закрыть
        # кнопкой подтверждения без исправления. Для прочих правил сохраняется
        # прежняя семантика явного решения оператора.
        required, automatic = bool(check.get('blocking')) or not explicit, False
    elif valid and explicit:
        status, label = 'confirmed', 'Решение подтверждено проверкой'
        message = 'Сохранённое решение не противоречит текущей проверке. ' + detail
        required, automatic = False, False
    elif valid and has_history:
        status, label = 'resolved', 'Замечание больше не актуально'
        message = 'После изменений связанных полей нарушение не воспроизводится. ' + detail
        required, automatic = False, True
    elif has_history or explicit:
        status, label = 'unavailable', 'Требуется проверка'
        message = ('Решение сохранено; автоматически подтвердить его нельзя. ' if explicit
                   else 'Прежнее замечание не снято: повторная проверка не может подтвердить исправление. ') + detail
        required, automatic = not explicit, False
    else:
        status, label = 'none', 'Нет зарегистрированного замечания'
        message = detail
        required, automatic = False, False
    return {'review_status': status, 'review_status_label': label, 'review_message': message,
            'requires_decision': required, 'recheck_resolved': automatic}


def review_application(issues, checks, decisions, additional):
    """Единое состояние заявки для очереди, карточки и итоговой выгрузки."""
    fields = {}
    for field in FIELDS:
        action = (decisions.get(field, {}).get('operator_action', '') if field in issues
                  else 'edit' if field in additional else '')
        fields[field] = resolve_review(issues.get(field), checks.get(field), action)
    rejected = any(item.get('operator_action') == 'drop' for item in decisions.values())
    unresolved = 0 if rejected else sum(item['requires_decision'] for item in fields.values())
    return {'fields': fields, 'rejected': rejected, 'unresolved_fields': unresolved,
            'status': 'rejected' if rejected else 'open' if unresolved else 'closed'}
