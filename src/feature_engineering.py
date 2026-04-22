import pandas as pd
import re
from urllib.parse import urlparse

def extract_features_from_url(url):
    """
    Extracts supplementary features from a raw URL string.
    """
    if not isinstance(url, str):
        url = str(url)
        
    features = {}
    
    # Basic lengths
    features['URL_length'] = len(url)
    
    # Character counts
    features['no_dots'] = url.count('.')
    features['no_hyphens'] = url.count('-')
    features['no_underscores'] = url.count('_')
    features['no_slashes'] = url.count('/')
    features['no_at'] = url.count('@')
    
    # Presence checks
    features['is_ip'] = 1 if re.search(r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', url) else 0
    features['is_https'] = 1 if url.startswith('https') else 0
    
    # Redirection check
    features['is_redirection'] = 1 if url.rfind('//') > 7 else 0
    
    # Domain extraction
    parsed_url = urlparse(url)
    domain = parsed_url.netloc
    features['domain_length'] = len(domain)
    
    # Subdomain count
    features['no_subdomains'] = domain.count('.')
    
    # Shortener check
    shorteners = ['bit.ly', 'goo.gl', 'shorte.st', 'go2l.ink', 'x.co', 'ow.ly', 't.co', 'tinyurl', 'tr.im', 'is.gd', 'cli.gs',
                  'yfrog.com', 'migre.me', 'ff.im', 'tiny.cc', 'url4.eu', 'twit.ac', 'su.pr', 'twurl.nl', 'snipurl.com',
                  'short.to', 'BudURL.com', 'ping.fm', 'post.ly', 'Just.as', 'bkite.com', 'snipr.com', 'fic.kr',
                  'loopt.us', 'doiop.com', 'short.ie', 'kl.am', 'wp.me', 'rubyurl.com', 'om.ly', 'to.ly', 'bit.do',
                  't.co', 'lnkd.in', 'db.tt', 'qr.ae', 'adf.ly', 'goo.gl', 'bitly.com', 'cur.lv', 'tinyurl.com', 'ow.ly',
                  'bit.ly', 'ity.im', 'q.gs', 'is.gd', 'po.st', 'bc.vc', 'twitthis.com', 'u.to', 'j.mp', 'buzurl.com',
                  'cutt.us', 'u.bb', 'yourls.org', 'x.co', 'prettylinkpro.com', 'scrnch.me', 'filoops.info', 'vzturl.com',
                  'qr.net', '1url.com', 'tweez.me', 'v.gd', 'tr.im', 'link.zip.net']
    features['is_shortener'] = 1 if any(s in domain for s in shorteners) else 0
    
    # Prefix/Suffix separated by '-'
    features['is_prefix_suffix'] = 1 if '-' in domain else 0
    
    return features

def apply_feature_engineering(df):
    """
    Applies feature extraction to a DataFrame if 'URL' column is present.
    """
    if 'URL' in df.columns:
        print("Extracting supplementary features from raw URLs...")
        # Optimization: use list of dicts instead of apply(pd.Series)
        features_list = [extract_features_from_url(url) for url in df['URL']]
        url_features_df = pd.DataFrame(features_list)
        df = pd.concat([df.reset_index(drop=True), url_features_df.reset_index(drop=True)], axis=1)
    return df
