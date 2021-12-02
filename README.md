# regcomments
*Code for downloading, cleaning, and standardizing regulatory comment data*

This repository contains code to download, clean, and standardize comment data from regulations.gov and other agency websites.


The code produces four main output files:

- `comments.csv`: This table identifies all comments and contains basic information including:
  - a universal `comment_id`
  - `docket_id`: The docket to which the comment was posted
  - `agency_id`: The agency that owns the docket (in short/acronym form)
  - `posted_date`: The date when the comment was posted
  - `frdoc`: The Federal Register document number identifying the document this comment was posted in response to.
  - `count`: The number of copies of this comment received by the regulator

- `comment_authors.csv`: A table of author names extracted from comment metadata and the associated comment_id *(TODO)*
- `comment_orgs.csv`: A table of organization names extracted from the comment metadata or text (not fully cleaned or standardized) and the associated comment_id
- `comment_text.txt`: A large text file containing the body text of all comments, with one comment per line. Cleaned to remove as much extraneous material as possible (intro addresses, headers, footers, salutations, page numbers, etc.). *(TODO)*

## Identifying comment authors
The present functionality is pretty minimal. This data is just pulled from the most relevant  field in the downloaded comment data.

- regulations.gov: Author data is pulled from the "author" field.

## Identifying commenting organizations
Correctly identifying commenting organizations is challenging. The regulations.gov metadata has an "organization" field, but it is not very reliable. Many "organization" strings are not valid (for example "none", or "citizen"), and the correct organization names often appear only in the comment title or attachment text. This library uses a custom trained NLP model to extract organization name substrings from the organization field, comment title, and introductory comment text.

*TODO: Add more detail about which scripts to run here*

## Extracting comment text
Extracting comment text takes place in two stages:

1) **Raw text extraction:** Most comment text is submitted in PDFs or word documents. The first step is to extract the text of these documents to a simpler `.txt` format
2) **Text cleaning:** The raw comment document text contains a large amount of superfluous text such has headers, footers, page numbers, addresses, and salutations. The text cleaning stage strips as much of this away as possible to isolate the text of body paragraphs.

*TODO: Add more detail about which scripts to run here*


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
