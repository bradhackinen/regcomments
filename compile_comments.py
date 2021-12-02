'''
This script pulls data from all downloaded comment details to identify comments,
and put basic descriptive data in a single table.

output: comments.csv, with fields:
    - comment_id
    - document_id
    - docket_id
    - posted_date
    - title
    - count
'''

import argparse
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from msgpack import loads
from inflection import underscore

# from regDotGov.config import dataDir as regdotgov_data_dir
import regcomments.config as config
import regcomments.data.docket_archives as archives


dir = Path(config.data_dir)/'regulations_gov'/'comments'/'details'

fields = [
            'commentOnDocumentId',
            'docketId',
            'agencyId',
            'title',
            'firstName',
            'LastName',
            'organization',
            'govAgency',
            'govAgencyType',
            'country',
            'stateProvinceRegion',
            'city',
            'zip',
            'receiveDate',
            'postedDate',
            'duplicateComments',
            'pageCount',
            ]

comment_data = []
for docket_id in tqdm(archives.list_dockets(dir),desc='Loading regulations.gov comment data'):
    for _,f,bytes in archives.iter_docket_files(dir,docket_id):
        comment_id = f.rsplit('.',1)[0]
        details = loads(bytes)
        attributes = details['data']['attributes']

        d = {underscore(k):attributes[k] for k in fields if k in attributes}
        d['comment_id'] = comment_id

        comment_data.append(d)

comments_df = pd.DataFrame(comment_data) \
                    .rename(columns={
                        'comment_on_document_id':'document_id',
                        'state_province_region':'region',
                        'duplicate_comments':'count'})

print(f'Compiled info for {len(comments_df)} comments')

comments_df['count'] = comments_df['count'] + 1

comments_df.to_csv(Path(config.data_dir)/'comments.csv',index=False)

# comments_df['gov_agency_type'].value_counts()
#
# comments_df.notnull().mean().T
#
# # Compile regulations.gov comment data
# regdotgov_comments_df = pd.read_csv(Path(regdotgov_data_dir)/'PS'/'info.csv',
#         usecols=['documentId','docketId','agencyAcronym','postedDate','numberOfCommentsReceived'])
#
# regdotgov_comments_df = regdotgov_comments_df \
#     .rename(columns={
#         'documentId':'comment_id',
#         'docketId':'docket_id',
#         'agencyAcronym':'agency_id',
#         'postedDate':'posted_date',
#         'numberOfCommentsReceived':'count'})
#
#
# regdotgov_comments_df['count'] = regdotgov_comments_df['count'] \
#     .fillna(1) \
#     .astype(int)
#
# regdotgov_comments_df = regdotgov_comments_df..drop_duplicates('comment_id')
#
# comments_df = regdotgov_comments_df
#
# comments_df.to_csv(Path(data_dir)/'comments.csv')
