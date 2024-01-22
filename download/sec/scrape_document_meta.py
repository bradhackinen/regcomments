import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from msgpack import dumps
import requests
from lxml import etree
import re
from tqdm import tqdm
from io import BytesIO
import hashlib
from dateutil.parser import parse as parse_date
import regcomments.data.docket_archives as archives
import regcomments.config as config
from time import sleep

"""
Build index files and download metadata for documents posted in the SEC rulemaking pages
"""

search_urls = {
    "Proposed Rule": "https://www.sec.gov/rules/rulemaking-activity?aId=&search=&rulemaking_status=178631&division_office=All&regulation_year=",
    "Final Rule": "https://www.sec.gov/rules/rulemaking-activity?aId=&search=&rulemaking_status=177456&division_office=All&regulation_year=",
    "Interim Final Rule": "https://www.sec.gov/rules/rulemaking-activity?aId=&search=&rulemaking_status=178151&division_office=All&regulation_year=",
}


def load_page(url):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    r = requests.get(url, headers=headers)

    html = etree.parse(
        BytesIO(r.content), parser=etree.HTMLParser(remove_comments=True)
    )

    return html


def get_docket_urls():
    urls = []
    i = 0

    while True:
        print(f"Collecting docket urls from page {i}")
        html = load_page(f"https://www.sec.gov/rules/rulemaking-activity?page={i}")

        for href in html.xpath('//tr//a[contains(@class,"regulation")]/@href'):
            urls.append("https://www.sec.gov/" + href)

        if not html.xpath('//a[@title="Go to next page"]'):
            break

        i += 1
        sleep(config.scraper_delay)

    return urls


def iter_document_meta(docket_url):
    html = load_page(docket_url)

    details_elements = html.xpath('//div[@class="details-section"]')

    for i, details_element in enumerate(details_elements):
        fr_urls = [url for url in details_element.xpath(".//@href") if "federalregister.gov" in url.lower()]

        if not fr_urls:
            continue
        elif len(set(fr_urls)) > 1:
            print(f"Warning: Multiple FR urls for details element {i+1}/{len(details_elements)} at {docket_url}")

        fr_url = fr_urls[0]

        if i + 1 < len(details_elements):
            comment_urls = details_element.xpath('.//a[contains(text(),"View Received Comments")]/@href')
        else:
            comment_urls = html.xpath('.//div[@class="public-comments"]//a[contains(text(),"View Received Comments")]/@href')

        if not comment_urls:
            continue
        else:
            comment_url = comment_urls[-1]

        # Build metadata
        frdoc_number = re.search("/([^/]+-\d+)(/|$)", fr_url).group(1).upper()
        docket_id = comment_url.split("/")[-1].split(".")[0].upper()

        attributes = {
            "document_id": f"SEC-{docket_id}-{frdoc_number}",
            "docket_url": docket_url,
            "docket_id": docket_id,
            "comment_url": comment_url,
            "fr_url": fr_url,
            "frdoc_number": frdoc_number,
        }

        meta = {"data": {"attributes": attributes}}

        yield meta


docket_urls = get_docket_urls()

existing = 0
saved = 0
for docket_url in tqdm(docket_urls, desc=f"Scraping document metadata by docket"):
    for meta in iter_document_meta(docket_url):
        docket_id = meta["data"]["attributes"]["docket_id"]

        docket_meta_file = (Path(config.meta_dir) / "sec" / "documents" / f"{docket_id}.zip")

        if not os.path.isdir(os.path.dirname(docket_meta_file)):
            os.makedirs(os.path.dirname(docket_meta_file))

        with ZipFile(docket_meta_file, "a", ZIP_DEFLATED) as meta_zip:
            document_id = meta["data"]["attributes"]["document_id"]

            meta_file = f"{document_id}.msgpack"

            # Save meta in msgpack format
            meta_bytes = dumps(meta)
            if meta_file not in meta_zip.namelist():
                meta_zip.writestr(meta_file, meta_bytes)
                saved += 1
            else:
                existing += 1

        sleep(config.scraper_delay)

if existing + saved:
    print(f"Found {saved} new and {existing} documents with comment links")
else:
    print(f"\nNo {document_type}s found")
