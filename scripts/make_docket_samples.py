import os
from pathlib import Path
import argparse
import pandas as pd

import regDotGov.config as config

dir = Path(config.data_dir)/'regulations_gov'


dockets_df = pd.read_csv(dir/'docket_index.csv',usecols=['docket_id'])
documents_df = pd.read_csv(dir/'document_index.csv',usecols=['document_id','docket_id'])
comments_df = pd.read_csv(dir/'comment_index.csv',usecols=['comment_id','docket_id'])

# Make 10% sample
dockets_sample_df = dockets_df.sample(frac=0.1)
documents_sample_df = documents_df[documents_df['docket_id'].isin(dockets_sample_df['docket_id'])]
comments_sample_df = comments_df[comments_df['docket_id'].isin(dockets_sample_df['docket_id'])]

dockets_sample_df.to_csv(dir/'docket_index_10pct_sample.csv',index=False)
documents_sample_df.to_csv(dir/'document_index_10pct_sample.csv',index=False)
comments_sample_df.to_csv(dir/'comment_index_10pct_sample.csv',index=False)


# Make 1% sample
dockets_sample_df = dockets_sample_df.sample(frac=0.1)
documents_sample_df = documents_sample_df[documents_sample_df['docket_id'].isin(dockets_sample_df['docket_id'])]
comments_sample_df = comments_sample_df[comments_sample_df['docket_id'].isin(dockets_sample_df['docket_id'])]

dockets_sample_df.to_csv(dir/'docket_index_1pct_sample.csv',index=False)
documents_sample_df.to_csv(dir/'document_index_1pct_sample.csv',index=False)
comments_sample_df.to_csv(dir/'comment_index_1pct_sample.csv',index=False)
