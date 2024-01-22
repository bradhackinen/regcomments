# regcomments
*Code for downloading, cleaning, and standardizing regulatory comment data*

This repository contains code to download comment data from regulations.gov and other agency websites.

file structure (roughly in order of creation):

- <index_dir>
  - <source>
    - dockets.csv
    - documents.csv
    - comments.csv

- <meta_dir>
  - <source>
    - <doc_type>
      - <docket_id>.zip
        - <document_id>.msgpack

- <content_dir>
  - <source>
    - <doc_type>
      - <docket_id>.zip
        - <comment_id>-<attachment_number>.*
  
- <parsed_dir>
  - <source>
    - <doc_type>
      - <docket_id>.zip
        - <comment_id>.txt

- <paragraphs_dir>
  - <source>
    - <doc_type>
      - <docket_id>.zip
        - <comment_id>.html

- <db_dir>
  - regcomments.db


*TODO: Add more detail about which scripts to run here*


## Identifying comment authors
The present functionality is pretty minimal. This data is just pulled from the most relevant  field in the downloaded comment data.

- regulations.gov: Author data is pulled from the "author" field.

## Identifying commenting organizations
Correctly identifying commenting organizations is challenging. The regulations.gov metadata has an "organization" field, but it is not very reliable. Many "organization" strings are not valid (for example "none", or "citizen"), and the correct organization names often appear only in the comment title or attachment text. This library uses a custom trained NLP model to extract organization name substrings from the organization field, comment title, and introductory comment text.

## Extracting comment text
Extracting comment text takes place in two stages:

1) **Raw text extraction:** Most comment text is submitted in PDFs or word documents. The first step is to extract the text of these documents to a simpler `.txt` format (saved in the parsed_dir)
2) **Text cleaning:** The raw comment document text contains a large amount of superfluous text such has headers, footers, page numbers, addresses, and salutations. The text cleaning stage strips as much of this away as possible to isolate the text of body paragraphs (saved in the paragraphs_dir)



# Contributors:

Project lead: Brad Hackinen

CS4470 regulations.gov downloader team:

- Lionel Foxcroft
- Vladimir Zhurov
- Xiaoyu Xie
- Yuankun Li

CS4470 comment text extraction team:

- Dallas Blaney
- Shkurte Marevci


# Known issues

- SEC comment scraper does parse counts of form letters (often misses the posted date for these comments as well)