import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from msgpack import loads,dumps
import requests
from requests import ConnectionError
# from lxml import etree
import html5lib
import re
import pandas as pd
from tqdm import tqdm
from io import BytesIO, StringIO
from time import sleep
import hashlib
from dateutil.parser import parse as parse_date

import regcomments.data.docket_archives as archives
import regcomments.config as config

"""
Build index files and download metadata for documents posted in the SEC rulemaking archives

"""


def scrape_comments(url):
    """
    Parse an SEC comment archive page and extract comment metadata,
    following regulations.gov and federal register naming conventions
    where possible.
    """

    r = requests.get(url)

    html = html5lib.parse(BytesIO(r.content), treebuilder='lxml', namespaceHTMLElements=False)

    # TODO: Could make the document-comment linking more precise by using release numbers
    # release_nos = None
    for element in html.iter():
        tag = element.tag

        if tag == 'h2':
            pass
    #         s = ''.join(element.itertext()).strip()
    #         m = re.match(r'.{0,3}Release No(s)?.?\s*(([A-Za-z0-9-]+),? *)+',s) # currently doesn't work!
    #         if m:
    #             release_nos = m.group(1)

        elif ((tag == 'tr') and (len(element)==2)) or ((tag=='li') and not element.xpath('ancestor::li')):
            
            for file_url in element.xpath('.//@href'):
                
                # Validate url as an appropriate comment file url
                if re.match('/(rules/(proposed|final|interim|interp|concept)|comments)/',file_url):
            
                    if tag == 'tr':
                        date_element,title_element = element.xpath('./td')
                        title = ''.join(title_element.itertext()).strip()
                        date_strings = [''.join(date_element.itertext()).strip()]

                    else:
                        title = ''.join(element.itertext()).strip()

                        # Find anything that looks like a date
                        date_strings = [m.group(1) for m in re.finditer(r'\s*(\S+\s+\d{1,2}[\s,]+\d{4})',title)]
                           

                    if title.startswith('Memorandum'):
                        # Probably a meeting, not a comment
                        continue

                    # Use the rightmost date_string that can be parsed as the posted date
                    for date_string in reversed(date_strings):
                        try:
                            date = str(parse_date(date_string))
                            break
                        except:
                            continue
                    else:
                        date = None
                        print(f'Warning: Could not parse posted date from element text "{"".join(element.itertext()).strip()}"')

                    attributes = dict(
                                    # release_nos=release_nos,
                                    posted_date=date,
                                    receive_date=date,
                                    title=title)
                    
                    attributes['fileFormats'] = [{
                                            'format':file_url.rsplit('.',1)[-1],
                                            'fileUrl':'https://www.sec.gov'+file_url,
                                            }]
                    
                    # Create a comment id by hashing the base URL, file_url and element text
                    # (This should be stable even if we parse the element text a bit differently)
                    hash_string = url + file_url + ''.join(element.itertext()).strip()
                    h = (hashlib
                            .shake_256(hash_string.encode('utf8'))
                            .hexdigest(8)
                            .upper())

                    # Format metadata to match regulations.gov structure
                    meta = {'data':{'attributes':attributes}}
                    
                    yield h,meta



sec_meta_dir = Path(config.meta_dir)/'sec'

documents = []
for docket_id in tqdm(archives.list_dockets(sec_meta_dir/'documents'),desc='Getting comment pages'):
    for _,f,bytes in archives.iter_docket_files(sec_meta_dir/'documents',docket_id):
        attributes = loads(bytes)['data']['attributes']

        # comment_id = 'SEC-' + '-'.join([m.group(0) for m in re.finditer('[^/\.]+',file_url.upper())][-3:])

        if 'comment_url' in attributes:
            documents.append({
                'document_id':attributes['document_id'],
                'docket_id':attributes.get('docket_id',None),
                'url':attributes['comment_url'].split('#')[0],
                })


documents_df = pd.DataFrame(documents)

dockets_df = (documents_df
              [['docket_id','url']]
                .drop_duplicates()
                .sort_values(['url']))

# Verify that each url appears in only one docket
assert dockets_df.groupby('url')['docket_id'].nunique().max() == 1



existing = {}
new = {}
n_duplicates = 0
for docket_id,url in tqdm(dockets_df[['docket_id','url']].values,
                            desc='Scraping commment pages'):

    docket_meta_file = Path(config.meta_dir)/'sec'/'comments'/f'{docket_id}.zip'
    
    if not os.path.isdir(os.path.dirname(docket_meta_file)):
        os.makedirs(os.path.dirname(docket_meta_file))
    
    if os.path.isfile(docket_meta_file):
        for _,f,bytes in archives.iter_docket_files(sec_meta_dir/'comments',docket_id):
            attributes = loads(bytes)['data']['attributes']
            existing[attributes['comment_id']] = attributes

    with ZipFile(docket_meta_file, 'a', ZIP_DEFLATED) as meta_zip:

        n_docket_comments = 0
        for i,(h,meta) in enumerate(scrape_comments(url)):

            # Construct 
            attributes = meta['data']['attributes']

            # Construct comment id from SEC + docket + comment element hash
            comment_id = f'SEC-{docket_id}-{h}'

            attributes["comment_id"] = comment_id

            # comment_id = generate_comment_id(docket_id,attributes)

            if comment_id in existing.keys():
                pass

            elif comment_id in new.keys():
                print()
                print(url)
                print(f'Found duplicate comment: {comment_id}')
                print(attributes)
                print(new[comment_id])

                n_duplicates += 1
            
            else:
                attributes['comment_id'] = comment_id
                attributes['docket_id'] = docket_id

                meta_file = f'{comment_id}.msgpack'

                # Save meta in msgpack format
                meta_bytes = dumps(meta)
                meta_zip.writestr(meta_file,meta_bytes)
                
                new[comment_id] = attributes

            n_docket_comments += 1
        
        if not n_docket_comments:
            print(f'Warning: No comments found for docket {docket_id} ({url})')

    sleep(0.1)

print(f'Found {len(existing)} comments with existing metadata')
print(f'Downloaded metadata for {len(new)} new comments')
print(f'Skipped {n_duplicates} duplicate comments')






# url = 'https://www.sec.gov/comments/s7-03-23/s70323.htm'

# for url in pages_df['url']:
#     print(url)

#     r = requests.get(url)

#     html = html5lib.parse(BytesIO(r.content), treebuilder='lxml', namespaceHTMLElements=False)

#     # html = etree.parse(StringIO(r.text),parser=etree.HTMLParser(remove_comments=True))

#     release_no = None
#     for element in html.iter():
#         tag = element.tag

#         if tag == 'h2':
#             s = ''.join(element.itertext()).strip()
#             print(s)
#             m = re.match(r'.{0,3}Release No(s)?.?\s*(([A-Za-z0-9-]+)[;,]* *)+',s)
#             if m:
#                 release_nos = m.group(1)
    
    
#     print(release_nos)


# comments = {}
# for docket_id,url in tqdm(pages_df[['docket_id','url']].values,
#                             desc='Scraping commment pages'):
    
#     docket_meta_file = Path(config.meta_dir)/'sec'/'comments'/f'{docket_id}.zip'

#     if not os.path.isdir(os.path.dirname(docket_meta_file)):
#             os.makedirs(os.path.dirname(docket_meta_file))

#     with ZipFile(docket_meta_file, 'a', ZIP_DEFLATED) as meta_zip:
#         n_docket_comments = 0
#         for i,meta in enumerate(scrape_comments(url)):

#             # Construct 
#             attributes = meta['data']['attributes']

#             attributes['docket_id'] = docket_id

#             hash_features = ([attributes[k] for k in ['title','posted_date','release_no']]
#                                 + [attributes['fileFormats'][0]['fileUrl']])
            
#             h = hashlib.shake_256((''.join(str(s) for s in hash_features)).encode('utf8'))
            
#             comment_id = f'SEC-{docket_id}-{h.hexdigest(8).upper()}'

#             # comment_id = attributes["comment_id"]

#             if comment_id in comments:
#                 print()
#                 print(url)
#                 print(f'Found duplicate comment: {comment_id}')
#                 print(attributes)
#                 print(comments[comment_id])
#             else:
#                 comments[comment_id] = attributes.copy()
#                 n_docket_comments += 1
        
#         if not n_docket_comments:
#             print(f'Warning: No comments found for docket {docket_id} ({url})')

#     sleep(0.1)

