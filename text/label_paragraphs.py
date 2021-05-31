"""
This script extracts comment text from files which have been parsed by the
tika parser and attempts to:
- Drop duplicate pages
- Omit headers and footers where possible
- Standardize paragraphs (separating by double line-breaks)
- Label paragraphs by type (intro, body, closing, other)

Format notes:
- doc, docx, wpd and rtf(?) have good paragraph information (indicated by <p> tags)
    -Unfortunately, can also contain scanned material with extra line-breaks!
- doc and docx files have "class=header" and "class=footer" elements which can be discarded.
- CMS (?) .htm files include additional (useful) metadata. Body text follows
    2-part(?) "Issue Areas/Comments" field
- Pages are indicated by <div class="page">, except for ocr, where they are
    indicated  with "__page_separator__"
    - Unfortunately, some formats (rtf?) have no page information at all
"""

import os
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
from tqdm import tqdm
import pandas as pd
import numpy as np
import re

import regcomments.data.docket_archives as archives
import regcomments.config as config
from regcomments.text.utilities import get_raw_pages, get_lines, alpha_chars, unique_texts, mean_log_likelihood, paragraphs_df_to_html


def label_line(line):
    """
    Use basic heuristics to classify the line type
    """

    alpha = alpha_chars(line)

    if (len(alpha) < 3) | (alpha.lower() == 'page'):
        return 'junk'

    start_upper = alpha[0] == alpha[0].upper()

    if start_upper and re.fullmatch(r'(Dear |To |Ladies|Gentlemen).{,500}?[:;,]',line,flags=re.IGNORECASE):
        return 'salutation'

    if re.fullmatch(r'(Sincerely.{,50}?|.{,50}?Yours.{,50}?|Best|Respectfully.{,50}?),|Thank\s*you.{,50}?',line,flags=re.IGNORECASE):
        return 'closing'

    if re.match(r'(Docket:? |Submitted Electronically|Via Electronic|Electronic Submission|Comments (concerning|regarding|submitted|from)|Re:|Subject:|Attention:)',line,flags=re.IGNORECASE):
        return 'subject'

    if mean_log_likelihood(line) < -6.5:
        # Might be junk, but could also be intro or closing
        return 'junk?'

    if len(alpha) > 50:
        return 'body'

    return np.nan


def label_page_lines(lines):
    """
    Use global information to refine the labels of lines within a page
    """
    lines_df = pd.DataFrame(lines,columns=['text'])

    lines_df['label'] = lines_df['text'].apply(label_line)

    # Handle the special case of CMS comments that have formatted fields at the start
    cms_intro = (lines_df['text'] == 'GENERAL') & (lines_df['text'] == 'GENERAL').shift(1)
    if cms_intro.any():
        lines_df.loc[cms_intro.cumsum() == 0,'label'] = 'intro'

    # Remember where the junk is
    junk = lines_df['label'] == 'junk'

    # If page has a salutation, label lines up to the first salutation as "intro"
    if (lines_df['label'] == 'salutation').any():
        lines_df.loc[(lines_df['label'] == 'salutation').cumsum() == 0,'label'] = 'intro'

    # If page has a closing, label everything after the last closing as as "closing"
    n_closing = (lines_df['label'] == 'closing').sum()
    if n_closing:
        lines_df.loc[(lines_df['label'] == 'closing').cumsum() == n_closing,'label'] = 'closing'

    lines_df.loc[lines_df['label'].isin(['subject','salutation']),'label'] = 'intro'
    lines_df.loc[lines_df['label'] == 'closing','label'] = 'closing'

    # # If last line is unlabeled, guess it is "header"
    # if lines_df.loc[lines_df.index[0],'label'].isnull():
    #     lines_df.loc[lines_df.index[0],'label'] = 'footer'
    #
    # # If last line is unlabeled, guess it is "footer"
    # if lines_df.iloc[lines_df.index[-1],'label'].isnull():
    #     lines_df.iloc[lines_df.index[-1],'label'] = 'footer'
    #

    # Propagate labels to fill remaining missing labels
    while lines_df['label'].isnull().any() and lines_df['label'].notnull().any():
        lines_df['label'] = lines_df['label'].fillna(method='ffill',limit=1)
        lines_df['label'] = lines_df['label'].fillna(method='bfill',limit=1)

    # Restore the junk labels
    lines_df.loc[junk,'label'] = 'junk'

    # Confirm any remaining likely junk
    lines_df['label'] = lines_df['label'].replace({'junk?':'junk'})

    lines_df['label'] = lines_df['label'].fillna('other')

    return lines_df['label']


def detect_paragraphs(pages):

    labeled_pages = []
    for page,page_text in enumerate(pages):
        # break
        page_df = pd.DataFrame(list(get_lines(page_text)),columns=['text','sep'])
        page_df['page'] = page
        page_df['label'] = label_page_lines(page_df['text'])

        labeled_pages.append(page_df)

    lines_df = pd.concat(labeled_pages)

    lines_df = lines_df[lines_df['label'] != 'junk']

    if not len(lines_df):
        return None

    """
    Build features for choosing whether to join
    """
    lines_df['text_len'] = lines_df['text'].str.len()
    lines_df['sep_len'] = lines_df['sep'].str.len()
    lines_df['end_punct'] = lines_df['text'].str.slice(-1).isin(list(';:.?!'))
    lines_df['end_hyphen'] = lines_df['text'].str.slice(-1) == '-'
    lines_df['start_lower'] = lines_df['text'].str.match(r'[^A-Z]*[a-z]')

    """
    Try to detect text wrapping

    There are basically two types of paragraphs:
    - One-liners like addresses, names, dates and titles. These are usually <40 chars.
    - Body paragraphs, usually much longer than 40 chars

    If paragraphs are split by line wrapping, there will be a large number of
    lines of similar length, especially once excluding paragraphs with < 40 chars.

    One complication is that the length of lines can change within the
    document, though there are usually blocks with the same length. This
    code assumes that the wrap length will be constant for each page.
    """

    # Estimate wrap lengths for each page
    long_lines_df = lines_df[lines_df['text_len'] >= 40]

    if len(long_lines_df):

        wrap_len_df = long_lines_df.groupby('page')['text_len'].quantile(0.9).to_frame('wrap_len').reset_index()

        lines_df = pd.merge(lines_df,wrap_len_df,'left',on='page')

        lines_df['wrap_len'] = lines_df['wrap_len'].fillna(lines_df['wrap_len'].median())

    else:
        lines_df['wrap_len'] = lines_df['text_len'].quantile(0.9)

    lines_df['long_text'] = (lines_df['text_len'] > 0.85*lines_df['wrap_len']).astype(float)
    lines_df['long_sep'] = lines_df['sep_len'] > lines_df['sep_len'].quantile(0.75)

    lines_df['join_score'] = 1 \
                            + lines_df['long_text'] \
                            + lines_df['end_hyphen'] \
                            + 2*lines_df['start_lower'].shift(-1,fill_value=0) \
                            - lines_df['long_sep'] \
                            - 2*lines_df['end_punct']

    # lines_df['same_label'] = lines_df['label'] == lines_df['label']

    lines_df['join'] = (lines_df['join_score'] > 0) \
                    & (lines_df['label'] == 'body') \
                    & (lines_df['label'].shift(-1) == 'body')

    """
    If it appears that the text has been wrapped, try to join wrapped lines
    """

    # if lines_df[lines_df['text_len'] >= 40]['join'].mean() > 0.25:

    lines_df['p'] = (1-lines_df['join'].shift(1,fill_value=0)).cumsum()

    paragraphs_df = lines_df.groupby('p').agg({
                                'page':'min',
                                'text':lambda x: '\n'.join(x),
                                'label':'first',
                                })

    return paragraphs_df



    # # If no joining was done, return original lines
    # paragraphs_df = lines_df[['page','text','alpha','salutation','closing','subject']]
    #
    # return paragraphs_df


#
#
# def detect_paragraphs(pages):
#     """
#     Attempt to identify paragraphs the text using heuristics to detect and join
#     lines that have been broken by text wrapping and page breaks.
#     """
#     lines_df = pd.concat([pd.DataFrame(list(get_lines(page_text)),columns=['text','sep']) \
#                           .assign(page=page_number)
#                           for page_number,page_text in enumerate(pages)])
#
#     """
#     Drop:
#     -Lines that have few or no alphabetic characters (these are often page numbers or OCR garbage)
#     -Lines that only say "Page #", or something similar
#     """
#     lines_df['alpha'] = lines_df['text'].apply(alpha_chars)
#     lines_df = lines_df[lines_df['alpha'].str.len() >= 3]
#     lines_df = lines_df[lines_df['alpha'].str.lower() != 'page']
#
#     """
#     Build features for choosing whether to join
#     """
#     lines_df['text_len'] = lines_df['text'].str.len()
#     lines_df['sep_len'] = lines_df['sep'].str.len()
#     lines_df['end_punct'] = lines_df['text'].str.slice(-1).isin(list(';:.?!'))
#     lines_df['end_hyphen'] = lines_df['text'].str.slice(-1) == '-'
#     lines_df['start_lower'] = (lines_df['alpha'].str.slice(0,1) == lines_df['alpha'].str.slice(0,1).str.lower())
#     lines_df['salutation'] = lines_df['text'].str.fullmatch(r'(Dear |To |Ladies|Gentlemen).{,500}?[:;,]',case=False) \
#                                 | lines_df['text'].str.match(r'(To|From): ',case=False) \
#                                 & ~lines_df['start_lower']
#     lines_df['subject'] = lines_df['text'].str.match(r'(Docket:? |Submitted Electronically|Via Electronic|Electronic Submission|Comments (concerning|regarding|submitted|from)|Re:|Subject:|Attention:)',case=False)
#     lines_df['closing'] = lines_df['text'].str.fullmatch(r'(Sincerely.{,50}?|.{,50}?Yours.{,50}?|Best|Respectfully.{,50}?),',case=False)
#
#
#     #
#     #
#     #
#     # lines_df['likelyhood'] = lines_df['text'].apply(mean_log_likelihood)
#     # lines_df = lines_df[lines_df['likelyhood'] > -7]
#
#
#     """
#     Try to detect text wrapping
#
#     There are basically two types of paragraphs:
#     - One-liners like addresses, names, dates and titles. These are usually <40 chars.
#     - Body paragraphs, usually much longer than 40 chars
#
#     If paragraphs are split by line wrapping, there will be a large number of
#     lines of similar length, especially once excluding paragraphs with < 40 chars.
#
#     One complication is that the length of lines can change within the
#     document, though there are usually blocks with the same length. This
#     code assumes that the wrap length will be constant for each page.
#     """
#
#     # Estimate wrap lengths for each page
#     long_lines_df = lines_df[lines_df['text_len'] >= 40]
#
#     if len(long_lines_df):
#
#         wrap_len_df = long_lines_df.groupby('page')['text_len'].quantile(0.9).to_frame('wrap_len').reset_index()
#
#         lines_df = pd.merge(lines_df,wrap_len_df,'left',on='page')
#
#         lines_df['wrap_len'] = lines_df['wrap_len'].fillna(lines_df['wrap_len'].median())
#
#         lines_df['long_text'] = (lines_df['text_len'] > 0.85*lines_df['wrap_len']).astype(float)
#
#         """
#         Join all lines unless:
#         - The first line ends with [;:.?!] AND the second line starts with uppercase
#         - Either line is flagged as salutation, subject, or closing
#         """
#         # lines_df['join'] = lines_df['long_text'] \
#         #                     & ~(lines_df['end_punct'] & lines_df['start_lower'].shift(-1,fill_value=False)) \
#         #                     & ~lines_df[['salutation','subject','closing']].any(axis=1) \
#         #                     & ~lines_df[['salutation','subject','closing']].any(axis=1).shift(-1,fill_value=0)
#
#         #     lines_df['join'] = ~(lines_df['end_punct'] & lines_df['start_lower'].shift(-1,fill_value=False)) \
#         #                      & ~lines_df[['salutation','subject','closing']].any(axis=1) \
#         #                      & ~lines_df[['salutation','subject','closing']].any(axis=1).shift(-1,fill_value=0)
#
#         lines_df['long_sep'] = lines_df['sep_len'] > lines_df['sep_len'].quantile(0.75)
#
#         lines_df['join_score'] = 1 \
#                                 + lines_df['long_text'] \
#                                 + lines_df['end_hyphen'] \
#                                 + 2*lines_df['start_lower'].shift(-1,fill_value=0) \
#                                 - lines_df['long_sep'] \
#                                 - 2*lines_df['end_punct'] \
#
#         lines_df['join'] = (lines_df['join_score'] > 0) \
#                             & ~lines_df[['salutation','subject','closing']].any(axis=1) \
#                             & ~lines_df[['salutation','subject','closing']].any(axis=1).shift(-1,fill_value=0)
#
#         """
#         If it appears that the text has been wrapped, try to join wrapped lines
#         """
#
#         if lines_df[lines_df['text_len'] >= 40]['join'].mean() > 0.25:
#
#             lines_df['p'] = (1-lines_df['join'].shift(1,fill_value=0)).cumsum()
#
#             paragraphs_df = lines_df.groupby('p').agg({
#                                         'page':'min',
#                                         'text':lambda x: '\n'.join(x),
#                                         'alpha':lambda x: ''.join(x),
#                                         'salutation':'any',
#                                         'closing':'any',
#                                         'subject':'any'
#                                         })
#
#             return paragraphs_df
#
#     # If no joining was done, return original lines
#     paragraphs_df = lines_df[['page','text','alpha','salutation','closing','subject']]
#
#     return paragraphs_df
#
#
# def label_paragraphs(paragraphs_df):
#     """
#     Classify paragraphs into mutually exclusive categories:
#     -intro: lines up to and including the salutation on that page
#     -closing: From the closing line to the end of that page
#     -body: Non-intro, non-closing paragraphs with at least 40 alpha chars
#     -other: Everything else (short paragraphs basically)
#     """
#
#     labeled_pages = []
#     for page,page_df in paragraphs_df.groupby('page'):
#
#         page_df['likelyhood'] = page_df['text'].apply(mean_log_likelihood)
#
#         page_df['body'] = (page_df['likelyhood'] > -6.5) & (page_df['alpha'].str.len() > 40)
#
#         # page_df['body'] = (paragraphs_df['alpha'].str.len() >= 50) \
#         #                 & (paragraphs_df['alpha'].str.len() > 0.5*paragraphs_df['text'].str.len())
#         page_df.loc[page_df['body'],'label'] = 'body'
#
#         page_df.loc[page_df['salutation'],'label'] = 'intro'
#         page_df.loc[page_df['subject'],'label'] = 'intro'
#         page_df.loc[page_df['closing'],'label'] = 'closing'
#
#         # If page has a salutation, label lines up to that point as "intro"
#         if page_df['salutation'].any() == 1:
#             page_df.loc[page_df['salutation'].cumsum() == 0,'label'] = 'intro'
#
#         # If page has a closing, label after up to that point as "closing"
#         if page_df['closing'].any() == 1:
#             page_df.loc[page_df['closing'].cumsum() == 1,'label'] = 'closing'
#
#         # Propagate labels to fill remaining missing lines
#         while page_df['label'].isnull().any() and page_df['label'].notnull().any():
#             page_df['label'] = page_df['label'].fillna(method='ffill',limit=1)
#             page_df['label'] = page_df['label'].fillna(method='bfill',limit=1)
#
#         # Set very short non-body paragraphs to "other"
#         page_df.loc[(page_df['likelyhood'] <= -7) & (page_df['label'] == 'body'),'label'] = 'other'
#         # page_df.loc[(page_df['alpha'].str.len() < 30) & (page_df['label'] == 'body'),'label'] = 'other'
#
#         # Fill any remaining unlabeled paragraphs as "other"
#         page_df['label'] = page_df['label'].fillna('other')
#
#         labeled_pages.append(page_df[['page','label','text']])
#
#     labeled_df = pd.concat(labeled_pages)
#
#     return labeled_df.reset_index().rename(columns={'index':'p'})


# def get_labeled_pagraphs(content_html):
#     pages = list(unique_texts(get_raw_pages(content_html)))
#     if pages:
#         paragraphs_df = detect_paragraphs(pages)
#         if len(paragraphs_df):
#             labeled_df = label_paragraphs(paragraphs_df)
#
#             return labeled_df


def main(args):

    if args.documents:
        dir = Path(args.root_dir)/'documents'
    else:
        dir = Path(args.root_dir)/'comments'

    if args.test:
        dir = Path(config.project_dir)/'test'/'text_extraction'

    os.makedirs(dir/'paragraphs', exist_ok=True)

    n_existing = 0
    n_extracted = 0
    n_failed = 0
    for docket_id in archives.list_dockets(dir/'parsed'):
        parsed_file = dir/'parsed'/f'{docket_id}.zip'
        paragraphs_file = dir/'paragraphs'/f'{docket_id}.zip'

        if args.overwrite:
            if os.path.isfile(paragraphs_file):
                os.remove(paragraphs_file)

        try:
            with ZipFile(parsed_file, 'r', ZIP_DEFLATED) as parsed_zip, \
                    ZipFile(paragraphs_file, 'a', ZIP_DEFLATED) as paragraphs_zip:

                # Identify existing content ids
                existing_ids = {f.rsplit('.',1)[0] for f in paragraphs_zip.namelist()}
                parsed_ids = [f.rsplit('.',1)[0] for f in parsed_zip.namelist()]
                remaining_ids = [f for f in parsed_ids if f not in existing_ids]

                n_existing += len(existing_ids)

                for content_id in tqdm(remaining_ids,desc=f'Labeling {docket_id}',delay=0.01):
                    try:
                        content_html = parsed_zip.read(f'{content_id}.html')
                        pages = list(unique_texts(get_raw_pages(content_html)))
                        paragraphs_df = detect_paragraphs(pages)

                        if paragraphs_df is not None and len(paragraphs_df):
                            html = paragraphs_df_to_html(paragraphs_df)
                            paragraphs_zip.writestr(f'{content_id}.html',html)

                            n_extracted += 1

                        else:
                            print(f'No paragraphs detected for {content_id}')
                            # raise Exception()
                            n_failed += 1

                    except Exception as e:
                        print(f'Extracting paragraphs from {content_id}.html failed with error: {e}')
                        n_failed += 1

        except BadZipFile:
            # If a zipfile is currently being written by the content downloader,
            # it will raise a BadZipFile error. Skip docket and continue.
            print(f'BadZipFile: {docket_id}')

    print(f'Found {n_existing} existing paragraphs files')
    print(f'Created {n_extracted} new paragraphs files ({n_failed} failed)')


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--test',action='store_true',dest='test')
    parser.add_argument('--overwrite',action='store_true',dest='overwrite')
    parser.add_argument('--documents',action='store_true',dest='documents')
    parser.add_argument('--root_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))

    args = parser.parse_args()

    main(args)


else:
    # Test code for interactive debugging
    # docket_id = 'format_sample'
    docket_id = 'SSA-2008-0015'
    content_id = 'SSA-2008-0015-0005-0'
    # content_id = 'DOT-OST-1998-4043-0068-1'
    # content_id = 'CMS-2015-0033-0418-1'

    dir = Path(config.project_dir)/'test'/'text_extraction'
    parsed_file = dir/'parsed'/f'{docket_id}.zip'
    paragraphs_file = dir/'paragraphs'/f'{docket_id}.zip'

    with ZipFile(parsed_file, 'r', ZIP_DEFLATED) as parsed_zip:
        content_html = parsed_zip.read(f'{content_id}.html')
        pages = list(unique_texts(get_raw_pages(content_html)))
        paragraphs_df = detect_paragraphs(pages)
