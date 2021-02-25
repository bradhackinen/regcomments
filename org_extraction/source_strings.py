from pathlib import Path
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

from regDotGov.config import dataDir as regdotgov_data_dir
from regDotGov.comments import listCommentDockets,getCommentText
from regDotGov.docketArchives import readDocketFiles

from regcomments.config import data_dir,project_dir


"""
Org Extraction Source Strings

There doesn't seem to be any reliable way to identify commenting organizations.
    - "organization" strings are not perfect because they can have bag orgs
      like "me", or "N/A", or extra stuff like "et. al" or d/b/a.
    - Organization strings are often simply missing. In the regulations.gov
      metadata, even some comments with non-empty "submitter name" but no
      "organization" still have org names in the "title" field.
    - There are  sometimes org names in the comment text that do not appear in
      any metadata field.


So the first step is to build a large table of strings to search for org names.
These will be sourced from:
    - "organization": metadata field
    - "title": metadata field
    - "intro": The first line after the comment salutation
    - "closing": The text immediately following the closing line (e.g. "Sincerely, ...")
    - "attachment_instructions": The short "see attached comment from ..." one-liners that are often submitted along with the comment

"""



def find_text_source_strings(text):
    """
    This function finds and yields strings from comment text files that are
    good places to look for organization names.
    """

    if len(text) < 500:
        """
        **Search for useful attachment instruction string**

        If the text is very short, it may be instructions to view an attachment.

        There are many uninformative lines like "See attached file{s}", so
        we need to refine the search a little.

        Requiring the words "of" or "from" seems to help a lot.
        """
        if 'attach' in text.lower() and 'from':
            if re.search('\s(of|from)\s',text):
                yield {'source':'attachment_instructions','string':text}
    else:
        """
        **Search for intro string**

        Salutations generally follow the form:
        '\nDear XXXX:\n' or '\nTo XXXX:\n'

        (Though there is also at least one occurence of "\nGentlemen:\n")

        Examples:
        "\nDear Sir or Madam:\n"
        "\nTo Whom it may concern:\n"
        "\nDear Chairman Busis:\n"
        "\nDear Sir/Madam:\n"
        "\nGentlemen:\n"
        "\nDear Administrator Wheeler and Secretary Esper:\n"
        "\nTo the USDA:\n"

        Note the consistent use of newlines and a colon.

        The following line often starts with the organization name.
        """

        head = text[:1000]
        intro_match = re.search(r'\n(Dear |To |Gentlemen).*?\:\n+(\S+\s+){1,20}',head)

        if intro_match:
            yield {'source':'intro','string':intro_match.group(0)}


        """
        **Search for closing string**

        Closing text usually starts with "Sincerely," but other variations
        are possible such as
        "\nSincerely Yours,\n"
        "\Very Truly Yours,\n"
        "\nBest,\n"
        "Thank You.\n"

        The organization name often appears on its own line below a few
        lines of other information about the author (name, title, etc)
        """
        tail = text[-1000:]
        closing_match = re.search(r'\n(Sincerely.*?|.*?Yours.*?|Best|Respectfully),(\n+.+){1,10}',tail)

        if closing_match:
            yield {'source':'closing','string':closing_match.group(0)}


def build_source_strings():

    print('\nBuilding input data')

    # Pull search strings from regulations.gov metadata
    print('Collecting regulations.gov "title" and "organization" strings')
    regdotgov_df = pd.read_csv(Path(regdotgov_data_dir) / 'PS' / 'info.csv',usecols=['documentId','title','organization'])


    regdotgov_title_df = regdotgov_df[['documentId','title']] \
                                .rename(columns={'documentId':'comment_id','title':'string'}) \
                                .assign(source='title') \
                                .dropna()

    regdotgov_organization_df = regdotgov_df[['documentId','organization']] \
                                .rename(columns={'documentId':'comment_id','organization':'string'}) \
                                .assign(source='organization') \
                                .dropna()




    print('Collecting strings from regulations.gov comment text\nProgress (by docket):')


    regdotgov_text_strings = []
    for docket_id in tqdm(listCommentDockets(clean=False)):
        # if np.random.uniform() < 0.01:
            for (filename,text) in readDocketFiles('PS','text',docket_id,files=None):
                # if np.random.uniform() < 0.01:
                    comment_id = filename.rsplit('-',1)[0]

                    text = text.decode('utf8')

                    for result in find_text_source_strings(text):
                        result['comment_id'] = comment_id
                        regdotgov_text_strings.append(result)


    regdotgov_text_strings_df = pd.DataFrame(regdotgov_text_strings)


    regdotgov_text_strings_df.groupby('string')['comment_id'].nunique().describe()



    print('\nCombining source strings')
    source_df = pd.concat([
                    regdotgov_title_df,
                    regdotgov_organization_df,
                    regdotgov_text_strings_df,
                    ])

    # Filter out some common bad search strings
    source_df = source_df[source_df['string'].str.len()>1]
    source_df = source_df[
                      ~source_df['string'].isin(
                                {'Submitted Electronically via eRulemaking Portal',
                                'Anonymous public comment',
                                'Comment from Anonymous',
                                'AP44-Proposed Rule-Comment Submitter',
                                'Anonymous'}) \
                    & ~source_df['string'].str.contains(r'^Comment on( FR Doc #)? \S+$') \
                    & ~source_df['string'].str.contains(r'^(Multiple|Various) Submitters( \(\d+\))?( - Comments)?$',case=False) \
                    & ~source_df['string'].str.contains(r'^BIS Decision Memo - \S+$',case=False) \
                    ]


    source_df.to_csv(Path(data_dir)/'org_extraction'/'org_source_strings.csv',index=False)
