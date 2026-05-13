import pandas as pd
from urllib.parse import urlparse

path = 'supplement_info.csv'
df = pd.read_csv(path, encoding='utf-8', on_bad_lines='skip')

changed = 0
for idx, row in df.iterrows():
    url = str(row['buy link']).strip()
    if not url or url.lower() in {'nan', 'none'}:
        if url != '':
            df.at[idx, 'buy link'] = ''
            changed += 1
        continue
    if ' ' in url:
        url = url.replace(' ', '%20')
    if url.startswith('http://'):
        url = 'https://' + url[7:]
    if url.startswith('//'):
        url = 'https:' + url[2:]
    if not url.lower().startswith('https://'):
        df.at[idx, 'buy link'] = ''
        changed += 1
        continue
    parsed = urlparse(url)
    if not parsed.netloc:
        df.at[idx, 'buy link'] = ''
        changed += 1
        continue
    df.at[idx, 'buy link'] = url

print('total rows', len(df))
print('rows corrected', changed)
df.to_csv(path, index=False, encoding='utf-8')
