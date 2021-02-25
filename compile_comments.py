'''
This script pulls data from all downloaded comment metadata to identify comments,
and put basic descriptive data in a single table.

output: comments.csv, with fields:
    - comment_id
    - docket_id
    - posted_date
    - frdoc
    - count

'''
from pathlib import Path
import pandas as pd
from regDotGov.config import dataDir as regdotgov_data_dir
from regcomments.config import data_dir

# Compile regulations.gov comment data
regdotgov_comments_df = pd.read_csv(Path(regdotgov_data_dir)/'PS'/'info.csv',
        usecols=['documentId','docketId','agencyAcronym','postedDate','numberOfCommentsReceived'])

regdotgov_comments_df = regdotgov_comments_df \
    .rename(columns={
        'documentId':'comment_id',
        'docketId':'docket_id',
        'agencyAcronym':'agency_id',
        'postedDate':'posted_date',
        'numberOfCommentsReceived':'count'})


regdotgov_comments_df['count'] = regdotgov_comments_df['count'] \
    .fillna(1) \
    .astype(int)

regdotgov_comments_df = regdotgov_comments_df..drop_duplicates('comment_id')

comments_df = regdotgov_comments_df

comments_df.to_csv(Path(data_dir)/'comments.csv')
