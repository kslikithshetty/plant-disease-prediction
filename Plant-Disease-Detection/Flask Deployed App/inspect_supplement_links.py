import pandas as pd
from urllib.parse import urlparse

path = 'supplement_info.csv'
df = pd.read_csv(path, encoding='utf-8', on_bad_lines='skip')

invalid = []
for i, row in df.iterrows():
    url = str(row['buy link']).strip()
    if not url or url.lower() in {'nan', 'none'}:
        invalid.append((i, row['disease_name'], url, 'blank_or_nan'))
        continue
    if ' ' in url:
        invalid.append((i, row['disease_name'], url, 'spaces'))
        continue
    if not url.startswith('https://'):
        invalid.append((i, row['disease_name'], url, 'scheme'))
        continue
    parsed = urlparse(url)
    if not parsed.netloc:
        invalid.append((i, row['disease_name'], url, 'no-netloc'))
        continue

print('total rows', len(df))
print('invalid count', len(invalid))
for item in invalid:
    print(item)
