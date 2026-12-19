import json
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent
SOURCE = Path('论文收集/模型a.xlsx')
OUT = ROOT / 'modela_raw_v10.json'

wb = load_workbook(SOURCE, data_only=False)
ws = wb['Model_A_Data']
headers = [c.value for c in ws[1]]
assert ws.max_row == 397 and ws.max_column == 33

rows = []
for excel_row in range(2, ws.max_row + 1):
    record = {headers[c - 1]: ws.cell(excel_row, c).value for c in range(1, ws.max_column + 1)}
    if not record.get('Paper'):
        continue
    # Recalculate the auditable conductivity formula for extraction because
    # openpyxl does not evaluate formulas and newly written rows have no cache.
    unit = record.get('Electrical_unit')
    value = record.get('Electrical_value')
    record['Conductivity_S_m'] = None
    if value not in (None, ''):
        if unit == 'S/cm':
            record['Conductivity_S_m'] = float(value) * 100
        elif unit == 'S/m':
            record['Conductivity_S_m'] = float(value)
        elif unit == 'mS/m':
            record['Conductivity_S_m'] = float(value) / 1000
    rows.append(record)

dois = {str(r['DOI']).strip().lower() for r in rows}
assert len(rows) == 396 and len(dois) == 77
OUT.write_text(json.dumps({
    'source': str(SOURCE),
    'usedRange': 'A1:AG397',
    'headers': headers,
    'rows': rows,
}, ensure_ascii=False, indent=2))
print(json.dumps({'usedRange': 'A1:AG397', 'rows': len(rows), 'papers': len(dois)}, ensure_ascii=False))
