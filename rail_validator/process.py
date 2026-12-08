"""Пакетная обработка и явное подтверждение оператором (без подключения к БД)."""
import json
import uuid
from pathlib import Path
from html import escape
from collections import defaultdict, Counter
from .data import FIELDS, read_applications
from .reference import References, read_table
from .engine import Engine
from .capacity import CAPACITY_POLICY, post_auto_capacity_issue, load_rule_confidence
from .validation import parse_date
from .evaluate import partition, write_csv
from .field_confidence import load_profile, save_profile, reference_digest
from .recheck import recheck_fields, review_application

AUDIT_FIELDS=['app_id','field','original','candidate','reason','rule','confidence','action']
REVIEW_FIELDS=[*AUDIT_FIELDS,'operator_action','operator_value']
TICKET_EDIT_FIELDS=['app_id','field','value']

def render_queue(path,queue,summary):
    cols=['app_id','field','original','candidate','reason','confidence']
    def cell(value): return escape(str(value if value is not None else ''))
    def display(row,key):
        if key=='confidence':
            return '—' if not row.get('candidate') else f'{row[key]:.1%}' if row.get(key) is not None else '—'
        value=row.get(key,'')
        if row.get('field') in ('planned_date','created_at') and key in ('original','candidate') and isinstance(value, str) and value.strip():
            parsed=parse_date(value)
            if parsed is not None:return parsed.strftime('%d.%m.%Y')
        return value
    body=''.join('<tr>'+''.join('<td>'+cell(display(r,k))+'</td>' for k in cols)+'</tr>' for r in queue)
    counts=' · '.join(f'{cell(k)}: {cell(v)}' for k,v in summary.items())
    page='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Rail Validator · Отчёт очереди</title><style>body{font:15px system-ui;margin:32px;color:#172b4d;background:#f5f7fb}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #d9e0ea}th{position:sticky;top:0;background:#e2e9f4}input{padding:10px;width:min(480px,90%);margin:16px 0}td{overflow-wrap:anywhere}p{max-width:900px}</style><h1>Очередь оператора</h1><p>'''+counts+'''</p><p>Это сохранённый отчёт для просмотра. Для исправления заявок запустите <code>python -m rail_validator serve .</code> из папки проекта, откройте <a href="http://127.0.0.1:8765">веб-панель</a> и выберите набор на вкладке «Заявки». Откройте карточку по номеру заявки, сохраните решения, затем нажмите «Применить решения».</p><input id="search" placeholder="Поиск по номеру, полю, причине" oninput="for(const r of document.querySelectorAll('tbody tr'))r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase())"><table><thead><tr>'''+''.join('<th>'+cell(k)+'</th>' for k in cols)+'</tr></thead><tbody>'+body+'</tbody></table></html>'
    path.write_text(page,encoding='utf-8')

def run_processing(data_dir,output_dir,confidence_path,method,split,model_path=None):
    p=Path(data_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    engine=Engine(References(p),method in ('g3','ml'))
    model=None
    if method=='ml':
        from .ml import load_model, ml_decisions
        if not model_path: raise ValueError('Для ML требуется путь к сохранённой модели')
        model=load_model(model_path)
    if method=='g3': engine.confidence=load_rule_confidence(confidence_path)
    rows=sorted((r for r in read_applications(p/'applications_raw.csv') if split=='all' or r['split']==('train' if split=='holdout' else split)),key=lambda r:(r['created_at'],r['app_id']))
    hold=partition(rows) if split=='holdout' else None
    ready=[];pending=[];audit=[];queue=[];counts=Counter()
    if model is not None:
        from .ml import batch_predictions
        analyzed=[(row,engine.analyze(row)) for row in rows]
        scores=batch_predictions(analyzed,model)
    else:
        analyzed=((row,engine.analyze(row)) for row in rows)
        scores=None
    for row,findings in analyzed:
        decisions=ml_decisions(engine,row,findings,model,scores) if model is not None else engine.decisions(findings)
        if hold is not None and row['app_id'] not in hold: continue
        result=dict(row); counts['processed']+=1
        for field,d in decisions.items():
            entry={'app_id':row['app_id'],'original':row[field],**d};audit.append(entry)
            if d['action']=='auto': result[field]=d['candidate'];counts['auto_fields']+=1
            else: queue.append(entry)
        normalized = parse_date(result['planned_date'])
        if normalized is not None:result['planned_date']=normalized.isoformat()
        needs_review = any(d['action']=='review' for d in decisions.values())
        if decisions.get('weight_t', {}).get('action') != 'review':
            capacity_issue = post_auto_capacity_issue(result, engine.refs)
            if capacity_issue is not None:
                queue.append(capacity_issue)
                counts['post_auto_capacity_fields'] += 1
                needs_review = True
        if needs_review: pending.append(result)
        else: ready.append(result)
    counts.update({'ready':len(ready),'pending':len(pending),'review_fields':len(queue)})
    write_csv(out/'ready.csv',ready,FIELDS);write_csv(out/'pending.csv',pending,FIELDS)
    write_csv(out/'audit.csv',audit,AUDIT_FIELDS);write_csv(out/'queue.csv',queue,AUDIT_FIELDS)
    write_csv(out/'operator_decisions.csv',[{**q,'operator_action':'','operator_value':''} for q in queue],REVIEW_FIELDS)
    # Новый запуск создаёт новый набор решений, включая дополнительные правки карточек.
    write_csv(out/'ticket_edits.csv', [], TICKET_EDIT_FIELDS)
    profile_sources = []
    if method == 'ml' and model_path:
        profile_sources.append(Path(model_path).parent/'field_confidence.json')
    if method == 'g3' and confidence_path:
        profile_sources.append(Path(confidence_path).parent/'field_confidence.json')
    profile_sources.append(p.parent/'metrics'/'field_confidence.json')
    profile_path = out/'field_confidence.json'
    profile_path.unlink(missing_ok=True)
    for profile_source in profile_sources:
        if profile_source.is_file():
            try:
                profile = load_profile(profile_source)
                if profile.get('reference_digest') == reference_digest(engine.refs):
                    save_profile(profile, profile_path)
                    break
            except (OSError, ValueError, KeyError, TypeError):
                continue
    render_queue(out/'queue.html',queue,counts)
    (out/'summary.json').write_text(json.dumps({**dict(counts), 'capacity_policy':CAPACITY_POLICY, 'run_id':uuid.uuid4().hex, 'reference_digest':reference_digest(engine.refs), 'method':method, 'split':split},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(counts),ensure_ascii=False,indent=2))

def resolve(directory, decision_path, output_dir, references_dir=None):
    p=Path(directory);out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    # Не смешивать старую первоначальную очередь с изменённой политикой массы.
    summary_path = p/'summary.json'
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding='utf-8'))
        if previous.get('capacity_policy') != CAPACITY_POLICY:
            raise ValueError('Этот набор обработан по прежней проверке грузоподъёмности. Сохраните решения и запустите process заново.')
    refs = References(references_dir) if references_dir is not None else None
    if summary_path.is_file():
        if refs is None:
            raise ValueError('Для применения решений требуется --references с действующими справочниками.')
        if previous.get('reference_digest') and previous['reference_digest'] != reference_digest(refs):
            raise ValueError('Справочники изменились. Сохраните решения и запустите process заново.')
    rechecked_applications = 0
    auto_resolved_fields = 0
    original={(r['app_id'],r['field']):r for r in read_table(p/'queue.csv')}
    edits={}
    for r in read_table(decision_path):
        key=(r['app_id'],r['field']); action=r['operator_action'].strip().lower()
        if key not in original or key in edits: raise ValueError(f'Неизвестный или повторный ключ {key}')
        if action not in ('','accept','edit','clear','drop'): raise ValueError(f'Неизвестное решение {action}')
        edits[key]=(action,r['operator_value'])
    approved=list(read_applications(p/'ready.csv')); pending=[]; rejected=[]; log=[]
    by_id=defaultdict(list)
    for key,q in original.items():by_id[key[0]].append((key,q))
    extra_edits=defaultdict(dict)
    edit_file=p/'ticket_edits.csv'
    if edit_file.exists():
        for edit in read_table(edit_file):
            if edit['field'] not in FIELDS or edit['field'] in ('app_id','split'):
                raise ValueError('Недопустимое поле в ticket_edits.csv')
            if not edit['value'].strip():raise ValueError('Пустое значение в ticket_edits.csv')
            extra_edits[edit['app_id']][edit['field']]=edit['value']
    for row in read_applications(p/'pending.csv'):
        result=dict(row); unresolved=False; drop=False; local=[]
        for key,q in by_id[row['app_id']]:
            action,value=edits.get(key,('','')); field=key[1]
            if action=='drop':drop=True
            elif not action:pass
            elif action=='accept':
                if not q['candidate'] or field=='app_id':raise ValueError(f'Кандидат отсутствует или ID неизменяем: {key}')
                result[field]=q['candidate']
            elif action=='edit':
                if not value.strip() or field=='app_id':raise ValueError(f'Недопустимое значение или ID неизменяем: {key}')
                result[field]=value
            elif action=='clear':pass
            if action:local.append({'app_id':key[0],'field':field,'action':action,'value':result[field]})
        if not drop:
            for field,value in extra_edits.get(row['app_id'],{}).items():
                if (row['app_id'],field) in original:raise ValueError('Конфликт редактирования поля')
                result[field]=value
                local.append({'app_id':row['app_id'],'field':field,'action':'edit','value':value})
            historical = {key[1]: q for key, q in by_id[row['app_id']]}
            if refs is None:
                # Совместимость с прежним режимом: только явные решения по
                # исходной очереди, без автоматического снятия замечаний.
                unresolved = any(not edits.get(key, ('', ''))[0]
                                 for key, _ in by_id[row['app_id']])
            else:
                checks = recheck_fields(result, refs, historical)
                rechecked_applications += 1
                decisions = {
                    key[1]: {'operator_action': edits.get(key, ('', ''))[0]}
                    for key, _ in by_id[row['app_id']]
                }
                review = review_application(historical, checks, decisions,
                                            extra_edits.get(row['app_id'], {}))
                # Новое нарушение связанного поля тоже удерживает заявку,
                # даже если такого поля не было в первоначальной очереди.
                unresolved = review['unresolved_fields'] > 0
                for field, state in review['fields'].items():
                    if state['recheck_resolved']:
                        local.append({'app_id':row['app_id'],'field':field,
                                      'action':'recheck','value':result[field]})
        if drop:rejected.append(row);log.extend(local)
        elif unresolved:pending.append(row)
        else:
            normalized = parse_date(result['planned_date'])
            if normalized is not None:result['planned_date']=normalized.isoformat()
            approved.append(result);log.extend(local)
            auto_resolved_fields += sum(r['action'] == 'recheck' for r in local)
    write_csv(out/'approved.csv',approved,FIELDS);write_csv(out/'pending.csv',pending,FIELDS);write_csv(out/'rejected.csv',rejected,FIELDS)
    write_csv(out/'operator_audit.csv',log,['app_id','field','action','value'])
    print(json.dumps({'approved':len(approved),'pending':len(pending),'rejected':len(rejected),
                      'rechecked_applications':rechecked_applications,'auto_resolved_fields':auto_resolved_fields},ensure_ascii=False))
