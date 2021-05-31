import lxml.etree as et
import pandas as pd
import numpy as np
import re
from unidecode import unidecode
import dominate as dom

import vminhash

from regcomments import config

hasher = vminhash.VectorizedMinHash()

bigrams_df = pd.read_csv(config.jones_bigrams_path,sep=r'\s',engine='python')

for c in ['NYT','Encycl','Brown','Web','Usenet']:
    bigrams_df[c] = bigrams_df[c]/bigrams_df[c].sum()
bigrams_df['f'] = bigrams_df[['NYT','Encycl','Brown','Web','Usenet']].mean(axis=1)
bigrams_df['log_f'] = np.log(bigrams_df['f'])

bigrams_df.describe()

bigram_scores = {a+b:s for a,b,s in bigrams_df[['Pred','Succ','log_f']].values}


def mean_log_likelihood(text):
    text = unidecode(text)
    bigrams = [text[i:i+2] for i in range(len(text)-1)]
    bigrams = [b for b in bigrams if len(b.strip()) == 2]
    if bigrams:
        return sum(bigram_scores.get(b,-10) for b in bigrams)/len(bigrams)
    else:
        return 0


def get_element_text(element):
    '''
    Extract text while
        - Adding a space before and after internal tags
        - Skipping
    '''
    head = element.text
    child = ' '.join(s for e in element.getchildren() for s in [get_element_text(e)]
                        if (e.get('class',None) not in ['header','footer']) and s)
    tail = element.tail

    text = ' '.join(s for s in (head,child,tail) if s)

    if element.tag == 'p':
        # Ensure that paragraphs are separated by line breaks
        text = '\n'+text+'\n'

    return text


def get_raw_pages(html):
    """
    Yield the raw text of pages in the parsed document
    """
    try:
        html = html.decode('utf8')
    except (UnicodeDecodeError,AttributeError):
        pass

    root = et.HTML(html)

    body = root.xpath('.//body')[0]

    page_elements = body.xpath('.//div[@class="page"]')

    if not page_elements:
        page_elements = [body]

    for page_element in page_elements:
        page_element_text = get_element_text(page_element)

        for page_text in page_element_text.split('__page_separator__'):
            # page_text = page_text.replace('<br/>','\n')
            if page_text.strip():
                yield page_text


def get_lines(text):
    """
    Split text into lines and (and separating whitespace)
    """
    for m in re.finditer(r'(.+?)([\f\n]\s*|$)',text):
        yield m.group(1).strip(),m.group(2)


def alpha_chars(s):
    """
    Strip all non-alphanumeric characters
    """
    s = unidecode(s)
    s = re.sub(r'[^A-Za-z]','',s)
    return s


def fingerprint(text,split_char='g'):
    chars = text[:100000]  # Don't need the whole document if it is long
    chars = unidecode(chars)
    chars = chars.lower()
    chars = re.sub(r'\W+','',chars)

    chunks = chars.split(split_char)

    hashes = vminhash.token_hashes(chunks,n=1)

    return hasher.fingerprint(hashes)


def unique_texts(texts,jaccard_threshold=0.75):
    """
    Filter texts using minhash jaccard similarity to drop near-duplicates
    """
    texts = list(texts)
    if len(texts) > 1:
        fingerprints = [fingerprint(text) for text in texts]
        groups = vminhash.jaccard_cluster(fingerprints,threshold=jaccard_threshold)
        included = set()
        for text,group in zip(texts,groups):
            if group not in included:
                yield text
                included.add(group)
    else:
        yield texts[0]


def paragraphs_df_to_html(paragraphs_df):
    html = dom.tags.html()
    for page,page_df in paragraphs_df.groupby('page'):
        page_div = html.add(dom.tags.div(_class='page'))
        for label,text in page_df[['label','text']].values:
            page_div.add(dom.tags.p(text,_class=label,
                                    style=f'color: {config.label_colors[label]}'))

    return str(html)


def paragraphs_html_to_df(html):
    try:
        html = html.decode('utf8')
    except (UnicodeDecodeError,AttributeError):
        pass

    root = et.HTML(html)

    paragraphs = []
    for page,page_div in enumerate(root.xpath('.//div')):
        for p in page_div.xpath('.//p'):
            paragraphs.append((page,p.text))

    paragraphs_df = pd.DataFrame(paragraphs,columns=['page','text'])
    paragraphs_df['p'] = range(len(paragraphs))

    paragraphs_df = paragraphs_df[['p','page','text']]

    return paragraphs_df


def paragraphs_html_to_df(html):
    try:
        html = html.decode('utf8')
    except (UnicodeDecodeError,AttributeError):
        pass

    root = et.HTML(html)

    paragraphs = []
    for page,page_div in enumerate(root.xpath('.//div')):
        for p in page_div.xpath('.//p'):
            paragraphs.append((page,p.text,p.get('class')))

    paragraphs_df = pd.DataFrame(paragraphs,columns=['page','text','label'])
    paragraphs_df['p'] = range(len(paragraphs))

    paragraphs_df = paragraphs_df[['p','page','label','text']]

    return paragraphs_df
