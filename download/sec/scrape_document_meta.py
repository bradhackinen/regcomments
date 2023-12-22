import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from msgpack import dumps
import requests
# from requests import ConnectionError
from lxml import etree
import re
# import pandas as pd
from tqdm import tqdm
from io import BytesIO
import hashlib
from dateutil.parser import parse as parse_date

import regcomments.data.docket_archives as archives
import regcomments.config as config

"""
Build index files and download metadata for documents posted in the SEC rulemaking pages

"""

search_urls = {
    'Proposed Rule':'https://www.sec.gov/rules/rulemaking-activity?aId=&search=&rulemaking_status=178631&division_office=All&regulation_year=',
    'Final Rule':'https://www.sec.gov/rules/rulemaking-activity?aId=&search=&rulemaking_status=177456&division_office=All&regulation_year=',
    'Interim Final Rule':'https://www.sec.gov/rules/rulemaking-activity?aId=&search=&rulemaking_status=178151&division_office=All&regulation_year='
}

def load_page(url):
    r = requests.get(url)

    html = etree.parse(BytesIO(r.content),parser=etree.HTMLParser(remove_comments=True))

    return html


def get_docket_urls():
    urls = []
    for i in range(100):
        print(f'Collecting docket urls from page {i+1}')
        if i == 0:
            html = load_page('https://www.sec.gov/rules/rulemaking-activity')
        else:
            html = load_page(f'https://www.sec.gov/rules/rulemaking-activity?page={i}')

        for href in html.xpath('//tr//a[contains(@class,"regulation")]/@href'):

            urls.append('https://www.sec.gov/'+href)

        if not html.xpath('//a[@title="Go to next page"]'):
            break

    return urls


def iter_document_meta(docket_url):
    html = load_page(docket_url)
    
    details_elements = html.xpath('//div[@class="details-section"]')

    for i,details_element in enumerate(details_elements):


        # Get the FR url
        fr_urls = [url for url in details_element.xpath('.//@href') if 'federalregister.gov' in url.lower()]

        if not fr_urls:
            continue
        elif len(set(fr_urls)) > 1:
            print(f'Warning: Multiple FR urls for details element {i+1}/{len(details_elements)} at {docket_url}')

        
        fr_url = fr_urls[0]


        if i + 1 < len(details_elements):
            comment_urls = details_element.xpath('.//a[contains(text(),"View Received Comments")]/@href')
        else:
            # The last details element is the side-bar.
            # Need to get the comment link from the button instead
            comment_urls = html.xpath('.//div[@class="public-comments"]//a[contains(text(),"View Received Comments")]/@href')

        # # Fall back to a looser search
        # if not comment_urls:
        #     comment_urls = list(set(
        #                     details_element.xpath('.//a[contains(text(),"comments")]/@href')
        #                     + details_element.xpath('.//a[contains(text(),"Comments")]/@href')))

        #     # Drop "_0" urls
        #     comment_urls = [h for h in comment_urls if '_0.' not in h]



        # if (not comment_urls) and (i + 1 == len(details_elements)):
        #     # The last details element is the side-bar.
        #     # We may need to get the comment link from the button instead
        #     comment_urls = html.xpath('.//div[@class="public-comments"]//a[contains(text(),"View Received Comments")]/@href')


        # comment_url_dockets = {h.rsplit('/')[-1].split('.')[0].replace('_0','').lower() for h in comment_urls}

        if not comment_urls:
            continue

        # elif len(comment_url_dockets) > 1:
        #     print(f'Warning: Multiple comment urls for details element {i+1}/{len(details_elements)} at {docket_url}')
        #     continue            

        else:
            comment_url = comment_urls[-1]

        # Build metadata
        frdoc_number = re.search('/([^/]+-\d+)(/|$)',fr_url).group(1).upper()
        docket_id = comment_url.split('/')[-1].split('.')[0].upper()

        attributes = {
            'document_id':f'SEC-{docket_id}-{frdoc_number}',
            'docket_url':docket_url,
            'docket_id':docket_id,
            'comment_url':comment_url,
            'fr_url':fr_url,
            'frdoc_number':frdoc_number
            }
        
        meta = {'data':{'attributes':attributes}}
 
        yield meta





# Get docket urls
docket_urls = get_docket_urls()


existing = 0
saved = 0
for docket_url in tqdm(docket_urls,desc=f'Scraping document metadata by docket'):
    for meta in iter_document_meta(docket_url):
        docket_id = meta['data']['attributes']['docket_id']

        docket_meta_file = Path(config.meta_dir)/'sec'/'documents'/f'{docket_id}.zip'

        if not os.path.isdir(os.path.dirname(docket_meta_file)):
                os.makedirs(os.path.dirname(docket_meta_file))

        with ZipFile(docket_meta_file, 'a', ZIP_DEFLATED) as meta_zip:

            document_id = meta['data']['attributes']['document_id']

            meta_file = f'{document_id}.msgpack'

            # Save meta in msgpack format
            meta_bytes = dumps(meta)
            if meta_file not in meta_zip.namelist():
                meta_zip.writestr(meta_file,meta_bytes)
                saved += 1
            else:
                existing += 1

if existing + saved:
    print(f'Found {saved} new and {existing} documents with comment links')
else:
    print(f'\nNo {document_type}s found')






# def iter_document_meta(docket_url):
#     html = load_page(docket_url)
    
#     comment_urls = html.xpath('.//a[contains(text(),"View Received Comments")]/@href')

#     if comment_urls:

#         if len(set(comment_urls)) > 1:
#             # Try dropping .shtm links
#             comment_urls = [url for url in comment_urls if url.endswith('.htm')]
            
#             if len(set(comment_urls)) > 1:
#                 print(f'Warning: Multiple comment links at {docket_url}')

#         comment_url = comment_urls[0]
#         docket_id = comment_url.split('/')[-1].split('.')[0].upper()


#         fr_urls = [url for url in html.xpath('.//a[contains(text(),"Federal Register Version")]/@href')
#                 if 'federalregister.gov' in url.lower()]
        
#         if not fr_urls:
#             print(f'Warning: No FR links at {docket_url}')

#         for fr_url in fr_urls:
#             frdoc_number = re.search('/([^/]+-\d+)(/|$)',fr_url).group(1).upper()

#             attributes = {
#                 'document_id':f'SEC-{docket_id}-{frdoc_number}',
#                 'docket_url':docket_url,
#                 'docket_id':docket_id,
#                 'comment_url':comment_url,
#                 'fr_url':fr_url,
#                 'frdoc_number':frdoc_number
#                 }
            
#             meta = {'data':{'attributes':attributes}}

#             yield meta



# for document_type in ['Proposed Rule','Final Rule','Interim Final Rule']:

#     # Load results list and get document hrefs
#     html = load_page(search_urls[document_type])
#     hrefs = html.xpath('//tr//a[contains(@class,"regulation")]/@href')

#     # Get and save metadata
#     for href in tqdm(hrefs,desc=f'Scraping {document_type} metadata'):
#         meta = get_meta(href)

#         docket_id = meta.get('docket_id','unknown')      

#         docket_meta_file = Path(config.meta_dir)/'sec'/'documents'/f'{docket_id}.zip'

#         if not os.path.isdir(os.path.dirname(docket_meta_file)):
#                 os.makedirs(os.path.dirname(docket_meta_file))

#         with ZipFile(docket_meta_file, 'a', ZIP_DEFLATED) as meta_zip:

#             document_id = meta['data']['attributes']['document_id']

#             meta_file = f'{document_id}.msgpack'

#             # Save meta in msgpack format
#             meta_bytes = dumps(meta)
#             if meta_file not in meta_zip.namelist():
#                 meta_zip.writestr(meta_file,meta_bytes)
#                 saved += 1
#             else:
#                 existing += 1
    
#     if existing + saved:
#         print(f'Found {saved} new and {existing} {document_type}s')
#     else:
#         print(f'\nNo {document_type}s found')

