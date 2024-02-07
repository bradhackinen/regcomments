import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from msgpack import loads, dumps
import requests
from requests import ConnectionError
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

from lxml import html as lxml_html

"""
Build index files and download metadata for documents posted in the SEC rulemaking archives
"""

def extract_from_date_string(date_string):
    date_string = date_string.replace("\n", " ").replace("\t", " ").strip()
    date_string = re.sub(' +', ' ', date_string)

    # Check if the date string contains two dates connected with "and"
    date_components = date_string.split(' and ')
    if len(date_components) == 2:
        first_date, second_date = date_components
        if not re.search(r'\b\d{4}\b', first_date):
            match = re.search(r'\b\d{4}\b', second_date)
            if match:
                second_date_year = match.group()
                first_date_with_year = f'{first_date}, {second_date_year}'
                date_string = first_date_with_year
    # If no modification is needed, return the original date string
    date_string = re.sub(r'(?<=[A-Za-z])1(?=\.\s*\d{1,2}\b)', 'l', date_string)
    return date_string

def scrape_comments(url):
    """
    Parse an SEC comment archive page and extract comment metadata,
    following regulations.gov and federal register naming conventions
    where possible.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    r = requests.get(url, headers=headers)

    html_content = r.content

    # Parse HTML content using lxml
    parsed_html = lxml_html.fromstring(html_content)

    # Fix comments that end with a dash and contain adjacent dashes
    for comment in parsed_html.xpath('//comment()'):
        if comment.text:
            # Remove trailing dash
            comment.text = comment.text.rstrip('-')
            # Replace adjacent dashes with a single dash
            comment.text = comment.text.replace('--', '-')

    # Serialize the modified HTML back to bytes
    fixed_html_content = lxml_html.tostring(parsed_html, encoding='utf-8')

    # Serialize the modified HTML back to bytes
    fixed_html_content = lxml_html.tostring(parsed_html, encoding='utf-8')

    # Now, parse the modified HTML using html5lib
    html = html5lib.parse(BytesIO(fixed_html_content), treebuilder="lxml", namespaceHTMLElements=False)

    # TODO: Could make the document-comment linking more precise by using release numbers
    release_nos = None
    for element in html.iter():
        tag = element.tag

        if tag == "h2":
            s = ''.join(element.itertext()).strip()
            release_number_pattern = r"Release No[s]*\. (\S+);"
            match = re.search(release_number_pattern, s)
            if match:
                release_nos = match.group(1)

        elif ((tag == "tr") and (len(element) == 2)) or ((tag == "li") and not element.xpath("ancestor::li")):
            for file_url in element.xpath(".//@href"):
                # Validate url as an appropriate comment file url
                if re.match("/(rules/(proposed|final|interim|interp|concept)|comments)/", file_url,):
                    if tag == "tr":
                        date_element, title_element = element.xpath("./td")
                        title = "".join(title_element.itertext()).strip()
                        date_strings = ["".join(date_element.itertext()).strip()]

                    else:
                        title = "".join(element.itertext()).strip()

                        # Find anything that looks like a date
                        date_strings = [m.group(1) for m in re.finditer(r"\s*(\S+\s+\d{1,2}[\s,]+\d{4}|\d{1,2}/\d{1,2}/\d{4})", title)]

                    if title.startswith("Memorandum"):
                        # Probably a meeting, not a comment
                        continue

                    # Use the rightmost date_string that can be parsed as the posted date
                    for date_string in reversed(date_strings):
                        date_string = extract_from_date_string(date_string)
                        try:
                            date = str(parse_date(date_string))
                            break
                        except:
                            continue
                    else:
                        date = None
                        print(f'Warning: Could not parse posted date from element text "{"".join(element.itertext()).strip()}"')

                    attributes = dict(
                        release_nos=release_nos,
                        posted_date=date,
                        receive_date=date,
                        title=title,
                    )

                    attributes["fileFormats"] = [
                        {
                            "format": file_url.rsplit(".", 1)[-1],
                            "fileUrl": "https://www.sec.gov" + file_url,
                        }
                    ]

                    # Create a comment id by hashing the base URL, file_url and element text
                    # (This should be stable even if we parse the element text a bit differently)
                    hash_string = url + file_url + "".join(element.itertext()).strip()
                    h = (
                        hashlib.shake_256(hash_string.encode("utf8"))
                        .hexdigest(8)
                        .upper()
                    )

                    # Format metadata to match regulations.gov structure
                    meta = {"data": {"attributes": attributes}}

                    yield h, meta


sec_meta_dir = Path(config.meta_dir)/"sec"

if not os.path.isdir(os.path.dirname(sec_meta_dir/"documents")):
    os.makedirs(os.path.dirname(sec_meta_dir/"documents"))

documents = []
for docket_id in tqdm(archives.list_dockets(sec_meta_dir/"documents"), desc="Getting comment pages"):
    for _, f, bytes in archives.iter_docket_files(sec_meta_dir/"documents", docket_id):
        attributes = loads(bytes)["data"]["attributes"]

        if "comment_url" in attributes:
            documents.append(
                {
                    "document_id": attributes["document_id"],
                    "docket_id": attributes.get("docket_id", None),
                    "url": attributes["comment_url"].split("#")[0],
                }
            )

documents_df = pd.DataFrame(documents)

if documents_df.empty:
    columns = ["document_id", "docket_id", "url"]
    documents_df = pd.DataFrame(columns=columns)

dockets_df = documents_df[["docket_id", "url"]].drop_duplicates().sort_values(["url"])

# Verify that each url appears in only one docket
assert dockets_df.empty or dockets_df.groupby("url")["docket_id"].nunique().max() == 1

existing = {}
new = {}
n_duplicates = 0
for docket_id, url in tqdm(dockets_df[["docket_id", "url"]].values, desc="Scraping commment pages"):
    docket_meta_file = Path(config.meta_dir)/"sec"/"comments"/f"{docket_id}.zip"

    if not os.path.isdir(os.path.dirname(docket_meta_file)):
        os.makedirs(os.path.dirname(docket_meta_file))

    if os.path.isfile(docket_meta_file):
        for _, f, bytes in archives.iter_docket_files(
            sec_meta_dir/"comments", docket_id
        ):
            attributes = loads(bytes)["data"]["attributes"]
            existing[attributes["comment_id"]] = attributes

    with ZipFile(docket_meta_file, "a", ZIP_DEFLATED) as meta_zip:
        n_docket_comments = 0
        for i, (h, meta) in enumerate(scrape_comments(url)):
            # Construct
            attributes = meta["data"]["attributes"]

            # Construct comment id from SEC + docket + comment element hash
            comment_id = f"SEC-{docket_id}-{h}"

            attributes["comment_id"] = comment_id

            if comment_id in existing.keys():
                pass

            elif comment_id in new.keys():
                print()
                print(url)
                print(f"Found duplicate comment: {comment_id}")
                print(attributes)
                print(new[comment_id])

                n_duplicates += 1

            else:
                attributes["comment_id"] = comment_id
                attributes["docket_id"] = docket_id

                meta_file = f"{comment_id}.msgpack"

                # Save meta in msgpack format
                meta_bytes = dumps(meta)
                meta_zip.writestr(meta_file, meta_bytes)

                new[comment_id] = attributes

            n_docket_comments += 1

            if not n_docket_comments:
                print(f"Warning: No comments found for docket {docket_id} ({url})")

    sleep(config.scraper_delay)

print(f"Found {len(existing)} comments with existing metadata")
print(f"Downloaded metadata for {len(new)} new comments")
print(f"Skipped {n_duplicates} duplicate comments")
