# regcomments
*Code for downloading, cleaning, and standardizing regulatory comment data*

This repository contains code to download comment data from [regulations.gov](https://www.regulations.gov) and the SEC website, extract the text of comments and attachments, and compile the results into a single `sqlite3` database.

## Installation

1. Clone the repository into a folder named `regcomments`, and make sure that the *parent* of that folder is on your `PYTHONPATH`.
2. Install the required packages: `pandas numpy requests requests-futures tqdm msgpack inflection lxml html5lib python-dateutil pytz unidecode dominate`. Also clone [vminhash](https://github.com/bradhackinen/vminhash) into the same parent folder (it is not on PyPI).
3. Copy `example_config.py` to `config.py` and edit it to set your data locations and [regulations.gov API key](https://open.gsa.gov/api/regulationsgov/). `config.py` is ignored by git, so your key stays out of the repository.
4. Text extraction also requires Java, an [Apache Tika](https://tika.apache.org/) server jar, and the Jones (2004) bigram frequency file (used to score the quality of extracted text). Set the paths to both files in `config.py`.

## Usage

Run `update.py` to download and process regulations.gov data. It runs these steps in order, and each can be skipped with the flag shown:

1. `download/regulations_gov/build_index.py` builds an index of dockets, documents, and comments (`--skip_index`)
2. `download/regulations_gov/download_meta.py` downloads detailed metadata for each document and comment (`--skip_meta`)
3. `download/download_content.py` downloads attachments and other content files (`--skip_content`)
4. `text/parse_content.py` extracts raw text from the content files (`--skip_parsing`)
5. `text/label_comment_paragraphs.py` identifies and labels paragraphs in the raw text (`--skip_paragraphs`)
6. `build_db.py` compiles the database (`--skip_db`). Use `--overwrite_db` to replace an existing database file.

SEC data is collected separately. Run `download/sec/scrape_document_meta.py` and then `download/sec/scrape_comment_meta.py`, and then run `update.py --skip_index --skip_meta --sources regulations_gov sec`.

## File structure

Data files, roughly in order of creation:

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
        - <comment_id>-<attachment_number>.html

- <paragraphs_dir>
  - <source>
    - <doc_type>
      - <docket_id>.zip
        - <comment_id>-<attachment_number>.html

- <db_file>


## Identifying comment authors
The present functionality is pretty minimal. This data is just pulled from the most relevant  field in the downloaded comment data.

- regulations.gov: Author data is pulled from the "author" field.

## Identifying commenting organizations
Correctly identifying commenting organizations is challenging. The regulations.gov metadata has an "organization" field, but it is not very reliable. Many "organization" strings are not valid (for example "none", or "citizen"), and the correct organization names often appear only in the comment title or attachment text. We use a custom trained NLP model to extract organization name substrings from the organization field, comment title, and introductory comment text.

The code for this is in `commenters/`, and runs after `update.py` has built the database. Each step adds a table to the database:

1. `commenters/org_extraction/extract_org_strings.py` extracts organization names from each comment
2. `commenters/comment_types/classify_comments.py` classifies comments by type of author (organization, individual, politician, etc.)
3. `commenters/org_types/classify_orgs.py` classifies the extracted organizations by type
4. `commenters/org_roles/classify_orgs.py` classifies the role of each extracted organization in the comment (author, recipient, mentioned, etc.)

These steps use fine-tuned RoBERTa models, which are expected in `commenters_dir`. The trained models are not included, but they can be rebuilt with the `train_*.py` scripts from the GPT-4 training labels in `commenters/training_labels/`. To do so, copy the contents of that folder into `commenters_dir`, which is where the training scripts look for them. The `collect_*_training_data.py` scripts show how the labels were collected from the OpenAI API. `bad_orgs.txt`, a list of strings to ignore during extraction, is also in that folder. `commenters/org_extraction/annotation_instructions.md` describes how organization names are labeled.

Additional requirements: `torch transformers openai tenacity`, and [nama](https://github.com/bradhackinen/nama) to test the extraction model. Note that `org_extraction/collect_gpt_training_data.py` was written for `openai<1.0`, while the other collection scripts need `openai>=1.0`.

## Extracting comment text
Extracting comment text takes place in two stages:

1) **Raw text extraction:** Most comment text is submitted in PDFs or word documents. The first step is to extract the text of these documents to a simpler `.html` format (saved in the parsed_dir)
2) **Text cleaning:** The raw comment document text contains a large amount of superfluous text such as headers, footers, page numbers, addresses, and salutations. The text cleaning stage strips as much of this away as possible to isolate the text of body paragraphs (saved in the paragraphs_dir)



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

- SEC comment scraper does not parse counts of form letters (often misses the posted date for these comments as well)


# License

Apache License 2.0. See [LICENSE](LICENSE).
