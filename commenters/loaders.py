import os
import re
import sqlite3
import pandas as pd
from time import sleep
import torch
from torch.utils.data import Dataset

import regcomments
from regcomments import config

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

assert os.path.isfile(config.db_file)

db = sqlite3.connect(config.db_file)


def iter_comment_string_parts(comment_id):

    # Add title and organization fields from the comment metdata
    details = (db.execute('''
                    SELECT title, organization
                    FROM comments
                    WHERE comment_id = (?)
                    ''',(comment_id,))
                    .fetchone())
    
    
    if details is not None:
        if details[0] is not None:
            yield 'title',details[0]
        if details[1] is not None:
            yield 'organization',details[1]


    paragraphs_df = pd.read_sql_query(f'''
                SELECT comment_id, attachment_number, paragraph_number, paragraph_label, comment_paragraphs.paragraph_id, text
                FROM comment_paragraphs
                INNER JOIN paragraphs
                ON comment_paragraphs.paragraph_id = paragraphs.paragraph_id
                WHERE (comment_paragraphs.comment_id = ?)
                ''',db,params=(comment_id,))

    # paragraphs_df = regcomments.get_comment_paragraphs_df(comment_id)

    if len(paragraphs_df):
        paragraphs_df = paragraphs_df[paragraphs_df['attachment_number'] <= 3]

        for attachment_number,df in paragraphs_df.groupby('attachment_number'):

            """
            Find strings from inside the comment content that are good places to
            look for organization names.
            """

            if (df['paragraph_label'] == 'intro').any():
                s = ' \n'.join(df[df['paragraph_label'] == 'intro']['text'])

                m = re.search(r'\nOrganization:\s+(.+)\n',s,flags=re.IGNORECASE)
                if m:

                    yield 'closing',m.group(1)

            text_len = int(df['text'].str.len().sum())
            any_body = (df['paragraph_label'] == 'body').any()
            any_closing = (df['paragraph_label'] == 'closing').any()

            # Get first body paragraph in longer comments
            if any_body:
                s = df[df['paragraph_label'] == 'body']['text'].values[0]
                s = re.sub(r'\s+',' ',s)

                if len(s) > 500:
                    s = s[:500] + '...'

                yield f'body {attachment_number}',s

            # Add closing string
            if any_closing:
                s = ' \n'.join(df[df['paragraph_label'] == 'closing']['text'])

                yield 'closing',s

            if (not (any_body | any_closing)) and (attachment_number == 0) and (text_len < 500):
                """
                Short form text may be a description of the attached files.

                There are many uninformative lines like "See attached file{s}", so
                we need to refine the search a little.

                Requiring the words "attach*" + "by","of" or "from" seems to help a lot.
                """
                s = ' \n'.join(df['text'])

                if ('attach' in s.lower()) and re.search(r'\s(by|of|from)\s',s):
                    yield 'description',s


def build_comment_string(comment_id,attempts=100,max_part_len=10000):
    for i in range(attempts):
        try:
            return '\n'.join([f'{source.upper()}: {s[:max_part_len]}' for source,s in iter_comment_string_parts(comment_id)])
        except sqlite3.OperationalError:
            sleep(1)
            continue
    else:
        raise Exception(f'Database locked while building comment string (attempts={attempts})')
        
def build_org_comment_string(comment_id,org_string,attempts=100):
    comment_string = build_comment_string(comment_id,attempts=attempts)

    return f'ORG_STRING: "{org_string}"\n\n{comment_string}'
        
# comment_id = 'PTO-T-2009-0030-0011'
# print(build_comment_string('PTO-T-2009-0030-0011'))


class CommentStringData(Dataset):

    def __init__(self,model,comment_ids):

        self.model = model
        self.comment_ids = list(comment_ids)

    def __len__(self):
        return len(self.comment_ids)

    def __getitem__(self,index):
        comment_id = self.comment_ids[index]
        comment_string = build_comment_string(comment_id)

        obs = self.model.encode_string(comment_string)

        obs['comment_string'] = comment_string
        obs['comment_id'] = comment_id
        obs['index'] = torch.tensor(index)

        return obs


class OrgStringData(Dataset):

    def __init__(self,model,org_strings_df):

        self.model = model
        self.comment_ids = list(org_strings_df['comment_id'])
        self.org_strings = list(org_strings_df['org_string'])

    def __len__(self):
        return len(self.comment_ids)

    def __getitem__(self,index):
        comment_id = self.comment_ids[index]
        org_string = self.org_strings[index]
        comment_org_string = build_org_comment_string(comment_id,org_string)

        obs = self.model.encode_string(comment_org_string)

        obs['comment_id'] = comment_id
        obs['org_string'] = org_string
        obs['index'] = torch.tensor(index)

        return obs

class GoldCommentOrgsData(Dataset):

    def __init__(self,model,org_strings_df,print_warnings=True,tensors_only=False):
        self.print_warnings = print_warnings
        self.tensors_only = tensors_only
        self.model = model
        self.comment_ids = list(org_strings_df['comment_id'])
        self.match_strings = list(org_strings_df['org_strings'])

    def __len__(self):
        return len(self.comment_ids)

    def __getitem__(self,index):
        comment_id = self.comment_ids[index]
        match_string = self.match_strings[index]
        comment_string = build_comment_string(comment_id)

        obs = self.model.encode_matches(comment_string,match_string,print_warnings=self.print_warnings)

        obs['comment_string'] = comment_string
        obs['comment_id'] = comment_id
        obs['index'] = torch.tensor(index)

        if self.tensors_only:
            obs = {k:v for k,v in obs.items() if torch.is_tensor(v)}

        return obs


class GoldCommentLabelData(Dataset):

    def __init__(self,model,comment_labels_df,print_warnings=True,tensors_only=False):
        self.print_warnings = print_warnings
        self.tensors_only = tensors_only
        self.model = model
        self.comment_ids = list(comment_labels_df['comment_id'])
        self.label_ids = [model.label_id_map[label] for label in comment_labels_df['label']]

    def __len__(self):
        return len(self.comment_ids)

    def __getitem__(self,index):
        comment_id = self.comment_ids[index]
        label_id = self.label_ids[index]
        comment_string = build_comment_string(comment_id)

        obs = self.model.encode_string(comment_string)

        obs['comment_id'] = comment_id
        obs['label_id'] = label_id
        obs['index'] = torch.tensor(index)

        if self.tensors_only:
            obs = {k:v for k,v in obs.items() if torch.is_tensor(v)}

        return obs


class GoldOrgLabelData(Dataset):

    def __init__(self,model,org_labels_df,print_warnings=True,tensors_only=False):
        self.print_warnings = print_warnings
        self.tensors_only = tensors_only
        self.model = model
        self.comment_ids = list(org_labels_df['comment_id'])
        self.org_strings = list(org_labels_df['org_string'])
        self.label_ids = [model.label_id_map[label] for label in org_labels_df['label']]

    def __len__(self):
        return len(self.comment_ids)
    
    def __getitem__(self,index):
        comment_id = self.comment_ids[index]
        org_string = self.org_strings[index]
        label_id = self.label_ids[index]
        comment_org_string = build_org_comment_string(comment_id,org_string)

        obs = self.model.encode_string(comment_org_string)

        obs['comment_id'] = comment_id
        obs['org_string'] = org_string
        obs['label_id'] = label_id
        obs['index'] = torch.tensor(index)

        if self.tensors_only:
            obs = {k:v for k,v in obs.items() if torch.is_tensor(v)}

        return obs
    


# from pathlib import Path
# from regcomments import config
# from regcomments.commenters.comment_classifier import CommentClassifier
# from torch.utils.data import DataLoader

# gpt_dir = Path(config.commenters_dir)/'gpt4_commenter_orgs'
# gold_df = (pd.concat([pd.read_csv(gpt_dir/f,na_filter=False) for f in os.listdir(gpt_dir)])
#             [['comment_id','comment_type']]
#             .rename(columns={'comment_type':'label'})
#             .drop_duplicates())

# gold_df = gold_df[gold_df['label'].isin(['organization','individual'])]

# classifier = CommentClassifier(**config.comment_classifier_args)

# loader = DataLoader(
#             GoldLabelData(classifier,gold_df,tensors_only=True),
#             batch_size=4,
#             num_workers=4,
#             drop_last=False,
#             shuffle=True
#             )

# for batch in loader:
#     print(batch)
#     break
# #
# manual_df = pd.read_csv(args.manual_orgs)
# train_df,validate_df,test_df = org_extractor.build_training_data(manual_df,seed=args.seed)
