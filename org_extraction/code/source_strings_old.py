"""
Org Extraction Source Strings

There doesn't seem to be any simple way to identify commenting organizations.
- "organization" strings are not perfect because they can have bag orgs
like "me", or "N/A", or extra stuff like "et. al" or d/b/a.
- Organization strings are often simply missing. In the regulations.gov
metadata, even some comments with non-empty "submitter name" but no
"organization" still have org names in the "title" field.
- There are  sometimes org names in the comment text that do not appear in
any metadata field.

This code compiles a set of "source strings" that may contain authorship
information from the comment metadata and labeled paragraphs.

Sources:
- "organization": metadata field + CMS html comment headers
- "title": metadata field
- "body": The first line if the comment body
- "closing": The text immediately following the closing line (e.g. "Sincerely, ...")
- "description": Metadata text field often consists of a short discription of the attached files (like "see attached comment from ...")
"""

"""
Submit(s|ted)
comment(s)
appreciates
opportunity
on behalf of
represents
response
support
oppose
inc
co
group
alliance

"""



import os
import argparse
from pathlib import Path
import re
import pandas as pd
import numpy as np
from tqdm import tqdm
from msgpack import loads

import regcomments.config as config
import regcomments.data.docket_archives as archives
from regcomments.text.utilities import paragraphs_html_to_df


def clean_whitespace(s):
    """
    Replace \r and \r\n with \n, and all non-newline whitespace chars with spaces

    (This is mostly to make sure the produced csv can be loaded)
    """
    s = re.sub(r'\r\n?','\n',s)
    s = re.sub(r'[^\S\n ]',' ',s)
    return s


def find_text_source_strings(paragraphs_df,form_text=False):
    """
    This function finds and yields strings from comment text files that are
    good places to look for organization names.
    """

    # Search for useful description string
    text_len = int(paragraphs_df['text'].str.len().sum())
    if form_text and text_len < 1000:
        """
        Short form text may be a description of the attached files.

        There are many uninformative lines like "See attached file{s}", so
        we need to refine the search a little.

        Requiring the words "attach*" + "by","of" or "from" seems to help a lot.
        """
        s = '\n'.join(paragraphs_df['text'])

        if ('attach' in s.lower()) and re.search(r'\s(by|of|from)\s',s):
            yield {'source':'description','string':s}

    # Get first body paragraph in longer comments
    if (paragraphs_df['label'] == 'body').any():
        s = paragraphs_df[paragraphs_df['label'] == 'body']['text'].values[0]
        s = re.sub(r'\s+',' ',s)

        # if len(s) > 50:
        #
        #     s = s[:1000]

        yield {'source':'body','string':s}

        # sent_matches = list(re.finditer(r'.{50,}?\.(?=\s+[A-Z]|$)',s))
        #
        # if sent_matches:
        #
        #     s = ' '.join(m.group(0).strip() for m in sent_matches[:3])
        #
        #     yield {'source':'body','string':s}

    # Get closing string
    if (paragraphs_df['label'] == 'closing').any():
        s = '\n'.join(paragraphs_df[paragraphs_df['label'] == 'closing']['text'])

        yield {'source':'closing','string':s}

    # Check for "organization:" indicator in intro text (appears in CMS comments)
    if (paragraphs_df['label'] == 'intro').any():
        s = '\n'.join(paragraphs_df[paragraphs_df['label'] == 'intro']['text'])

        m = re.search(r'\nOrganization:\s+(.+)\n',s,flags=re.IGNORECASE)
        if m:

            yield {'source':'closing','string':m.group(1)}


def build_source_strings(args):

    print('\nBuilding input data')

    print('Collecting "title" and "organization" strings')
    comments_df = pd.read_csv(Path(config.data_dir)/'comments.csv',
                                    usecols=['comment_id','docket_id','title','organization','gov_agency_type'])

    comments_df = comments_df[comments_df['gov_agency_type'].isnull()]

    if args.test_source_strings:
        comments_df = comments_df.sample(1000)

    comment_ids = set(comments_df['comment_id'])
    docket_ids = set(comments_df['docket_id'])

    title_df = comments_df[['comment_id','title']] \
                                .rename(columns={'title':'string'}) \
                                .assign(source='title') \
                                .dropna()

    # # Filter out some common bad search strings
    # title_df = title_df[title_df['string'].str.len() > 2]
    # title_df = title_df[
    #                     ~title_df['string'].isin(
    #                                 {'Submitted Electronically via eRulemaking Portal',
    #                                  'Anonymous public comment',
    #                                  'Comment from Anonymous',
    #                                  'AP44-Proposed Rule-Comment Submitter',
    #                                  'Anonymous'}) \
    #                     & ~title_df['string'].str.fullmatch(r'Comment on( FR Doc #)? \S+') \
    #                     & ~title_df['string'].str.fullmatch(r'(Multiple|Various) Submitters( \(\d+\))?( - Comments)?',case=False) \
    #                     & ~title_df['string'].str.fullmatch(r'BIS Decision Memo - \S+',case=False) \
    #                     ]

    organization_df = comments_df[['comment_id','organization']] \
                                .rename(columns={'organization':'string'}) \
                                .assign(source='organization') \
                                .dropna()

    print('Collecting strings from regulations.gov comment text:')

    text_dir = Path(config.data_dir)/'regulations_gov'/'comments'/'paragraphs'
    text_strings = []
    for docket_id in tqdm(archives.list_dockets(text_dir),desc='Docket progress'):
        if docket_id in docket_ids:
            for i,(_,f,html) in enumerate(archives.iter_docket_files(text_dir,docket_id)):
                comment_id = f.rsplit('-',1)[0]
                if comment_id in comment_ids:
                    paragraphs_df = paragraphs_html_to_df(html)
                    for result in find_text_source_strings(paragraphs_df,form_text=f.rsplit('.',1)[0].endswith('-0')):
                        result['comment_id'] = comment_id
                        text_strings.append(result)

    text_strings_df = pd.DataFrame(text_strings)

    print('\nCombining source strings')
    source_df = pd.concat([
                    title_df,
                    organization_df,
                    text_strings_df,
                    ])

    # Clean whitespace
    source_df['string'] = source_df['string'].apply(clean_whitespace)

    source_df['string'] = source_df['source'].str.upper() + ':\n' + source_df['string'] + '\n'

    combined_df = source_df.groupby('comment_id')['string'].sum().reset_index()

    # Filter out some common bad search strings
    combined_df = combined_df[combined_df['string'].str.len() > 10]
    combined_df = combined_df[
                            ~combined_df['string'].isin(
                                        {'TITLE: Submitted Electronically via eRulemaking Portal',
                                         'TITLE: Anonymous public comment',
                                         'TITLE: Comment from Anonymous',
                                         'TITLE: AP44-Proposed Rule-Comment Submitter',
                                         'TITLE: Anonymous'}) \
                            & ~combined_df['string'].str.fullmatch(r'TITLE: Comment on( FR Doc #)? \S+') \
                            & ~combined_df['string'].str.fullmatch(r'TITLE: BIS Decision Memo - \S+',case=False) \
                        ]

    # # Filter out some common bad search strings
    # source_df = source_df[source_df['string'].str.len() > 1]
    # source_df = source_df[
    #                     ~source_df['string'].isin(
    #                                 {'Submitted Electronically via eRulemaking Portal',
    #                                  'Anonymous public comment',
    #                                  'Comment from Anonymous',
    #                                  'AP44-Proposed Rule-Comment Submitter',
    #                                  'Anonymous'}) \
    #                     & ~source_df['string'].str.fullmatch(r'Comment on( FR Doc #)? \S+') \
    #                     & ~source_df['string'].str.fullmatch(r'(Multiple|Various) Submitters( \(\d+\))?( - Comments)?',case=False) \
    #                     & ~source_df['string'].str.fullmatch(r'BIS Decision Memo - \S+',case=False) \
    #                     ]

    print(f"Found {len(source_df)} strings for {source_df['comment_id'].nunique()} unique comments")
    print(source_df.groupby('source')[['string']].count().rename(columns={'string':'string count'}).reset_index())

    if args.test_source_strings:
        save_dir = Path(config.project_dir)/'test'/'org_extraction'
    else:
        save_dir = Path(config.data_dir)/'org_extraction'

    if not os.path.isdir(save_dir):
        os.mkdir(save_dir)

    print(f'Saving source strings as {save_dir/"org_source_strings.csv"}')
    combined_df.to_csv(save_dir/'org_source_strings.csv',index=False)


def main(args):
    build_source_strings(args)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--test_source_strings',action='store_true',dest='test_source_strings')
    # parser.add_argument('--root_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))
    # parser.add_argument('--save_dir',type=str,default=str(Path(config.data_dir)/'regulations_gov'))

    args = parser.parse_args()

    main(args)

# TITLE:
# AB
#
# Attached please find the comments of the following consumer and civil rights groups:
#
# Center for Responsible Lending
# Americans for Financial Reform Education Fund
# Consumer Federation of America
# Leadership Conference on Civil and Human Rights
# League of United Latin American Citizens (LULAC)
# NAACP
# National Association for Latino Community Asset Builders
# National Coalition for Asian Pacific American Community Development (National CAPACD)
# National Consumer Law Center (on behalf of its low income clients)
# UnidosUS
# U.S. PIRG
