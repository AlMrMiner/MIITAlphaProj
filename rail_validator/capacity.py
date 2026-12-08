"""Единая проверка грузоподъёмности для пакетной обработки и карточки."""
from decimal import Decimal, DecimalException
from dataclasses import dataclass

CAPACITY_TOLERANCE = Decimal('0.015')
CAPACITY_FACTOR = Decimal('1') + CAPACITY_TOLERANCE
CAPACITY_POLICY = 'capacity-1.5pct-inclusive-v1'


def positive_number(value, *, integral=False):
    try:
        number = Decimal(str(value).strip().replace(',', '.'))
        if not number.is_finite() or number <= 0:
            return None
        if integral and number != number.to_integral_value():
            return None
        return number
    except (DecimalException, TypeError, ValueError):
        return None


@dataclass(frozen=True)
class CapacityCheck:
    weight: Decimal
    nominal: Decimal
    limit: Decimal

    @property
    def overloaded(self):
        return self.weight > self.limit

    @property
    def within_tolerance(self):
        return self.nominal < self.weight <= self.limit

    def kg_candidate(self):
        # Прежняя эвристика единиц: исходная масса > 100 номинальных
        # грузоподъёмностей. После перевода действует новый допустимый предел.
        if not self.overloaded or self.weight <= self.nominal * 100:
            return None
        try:
            value = round(self.weight / Decimal(1000), 6)
            if not 0 < value <= self.limit:
                return None
            text = format(value, 'f').rstrip('0').rstrip('.')
            return text if '.' in text else text + '.0'
        except DecimalException:
            return None


def check_capacity(weight, count, capacity):
    weight = positive_number(weight)
    count = positive_number(count, integral=True)
    capacity = positive_number(capacity)
    if weight is None or count is None or capacity is None:
        return None
    try:
        nominal = count * capacity
        return CapacityCheck(weight, nominal, nominal * CAPACITY_FACTOR)
    except DecimalException:
        return None


def post_auto_capacity_issue(row, refs):
    """После автозамен тип и число вагонов могли измениться. Не меняет массу."""
    mass = check_capacity(row['weight_t'], row['wagons_count'], refs.wagons.get(row['wagon_type']))
    if mass is None or not mass.overloaded:
        return None
    return {'app_id': row['app_id'], 'field': 'weight_t', 'original': row['weight_t'],
            'candidate': None, 'reason': 'После исправлений масса превышает допустимую грузоподъёмность (1,5%)',
            'rule': 'capacity_after_correction', 'confidence': None, 'action': 'review'}


def load_rule_confidence(path):
    import json
    from pathlib import Path
    confidence = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(confidence, dict):
        raise ValueError('Некорректный файл калибровки Г3')
    policy = confidence.pop('__capacity_policy__', None)
    if confidence and policy != CAPACITY_POLICY:
        raise ValueError('Калибровка Г3 устарела. Выполните evaluate заново (допуск 1,5%).')
    return confidence
