import pandas as pd
import requests
from urllib.parse import urlparse

CSV_PATH = 'supplement_info.csv'
FALLBACK_HOSTS = {
    'agribegri.com': 'https://agribegri.com/',
    'bighaat.com': 'https://www.bighaat.com/',
    'nurserylive.com': 'https://www.nurserylive.com/',
    'flipkart.com': 'https://www.flipkart.com/',
    'amazon.in': 'https://www.amazon.in/',
    'indiamart.com': 'https://www.indiamart.com/',
}


def normalize_url(url):
    if not isinstance(url, str):
        return ''
    url = url.strip()
    if not url:
        return ''
    url = url.replace('\n', '').replace('\r', '').replace('\t', '')
    if ' ' in url:
        url = url.replace(' ', '%20')
    if url.startswith('http://'):
        url = 'https://' + url[len('http://'):]
    if url.startswith('//'):
        url = 'https:' + url
    if not url.lower().startswith('https://'):
        return ''
    return url


def is_live_url(url):
    url = normalize_url(url)
    if not url:
        return False
    try:
        response = requests.head(url, allow_redirects=True, timeout=10)
        if response.status_code == 405:
            response = requests.get(url, allow_redirects=True, timeout=10)
        if 200 <= response.status_code < 400:
            return True
        return False
    except requests.RequestException:
        return False


def get_fallback(url):
    if not url:
        return ''
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    for host, home in FALLBACK_HOSTS.items():
        if host in domain:
            return home
    return ''


def main():
    df = pd.read_csv(CSV_PATH, encoding='utf-8', on_bad_lines='skip')
    df['buy link'] = df['buy link'].astype(str).fillna('').apply(normalize_url)
    corrected = 0
    for idx, row in df.iterrows():
        link = row['buy link']
        if link and is_live_url(link):
            continue
        fallback = get_fallback(link)
        if fallback and is_live_url(fallback):
            df.at[idx, 'buy link'] = fallback
            corrected += 1
            continue
        if not link and row['disease_name']:
            fallback = get_fallback(row.get('buy link', ''))
            if fallback and is_live_url(fallback):
                df.at[idx, 'buy link'] = fallback
                corrected += 1
                continue
        if link and not fallback:
            corrected += 1
        df.at[idx, 'buy link'] = ''
    df.to_csv(CSV_PATH, index=False, encoding='utf-8')
    print(f'Processed {len(df)} rows, corrected {corrected} links.')


if __name__ == '__main__':
    main()
